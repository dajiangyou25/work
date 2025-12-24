import os
import json
import math
import numpy as np
from scipy.optimize import differential_evolution, minimize
from scipy.integrate import solve_ivp
import logging
from django.conf import settings
from django.http import JsonResponse
from django.views.decorators.csrf import csrf_exempt
from typing import List, Dict, Tuple, Optional, Any
from dataclasses import dataclass, field
import datetime

# 配置日志
logger = logging.getLogger(__name__)

# 优化算法核心参数
DE_MAXITER = 30          # 差分进化最大迭代次数
DE_POPSIZE = 15          # 差分进化种群规模
DE_MUTATION = (0.5, 1.1) # 差分进化变异系数范围
DE_RECOMBINATION = 0.7   # 差分进化重组概率
DE_TOL = 0.1             # 差分进化收敛容差
DE_SEED = 42             # 随机种子

MINIMIZE_MAXITER = 200   # 局部优化最大迭代次数
LOCAL_OPT_STARTS = 2     # 多起点局部优化起始点数

# ODE求解器高精度参数
RTOL = 1e-9              # 相对容差
ATOL = 1e-12             # 绝对容差
GAS_CONSTANT = 8.314     # 气体常数 (J/(mol·K))

# 动力学参数默认优化范围
DEFAULT_PARAM_RANGES = [
    (7, 1E11),    # 指前因子 (1/s)
    (10000, 80000),  # 活化能 (J/mol)
    (-1e6, 0)        # 反应焓变 (J/mol)
]

# ===================== 核心数据结构 =====================
@dataclass
class UnitNumber:
    """单位数值类 - 核心单位转换功能"""
    value: float
    unit: str = 'unknown'
    
    @classmethod
    def create_number(cls, value: Any, default_unit: str = 'unknown') -> 'UnitNumber':
        """创建UnitNumber实例"""
        if value is None:
            return cls(0.0, default_unit)
        if isinstance(value, cls):
            return value
        if isinstance(value, dict):
            return cls(value.get('value', 0.0), value.get('unit', default_unit))
        try:
            return cls(float(value), default_unit)
        except (ValueError, TypeError):
            return cls(0.0, default_unit)
    
    def to_dict(self) -> dict:
        """转换为字典"""
        return {'value': self.value, 'unit': self.unit}
    
    def convert_unit(self, target_unit: str) -> 'UnitNumber':
        """核心单位转换逻辑"""
        unit_converters = {
            'm': {'cm': 100, 'mm': 1000},
            'cm': {'m': 0.01, 'mm': 10},
            'mm': {'m': 0.001, 'cm': 0.1},
            'mL/min': {'m^3/s': 1e-6/60, 'L/h': 0.06},
            'm^3/s': {'mL/min': 6e7, 'L/h': 3600},
            'degC': {'K': 273.15},
            'K': {'degC': -273.15}
        }
        
        if self.unit == target_unit:
            return self
        
        if self.unit in unit_converters and target_unit in unit_converters[self.unit]:
            factor = unit_converters[self.unit][target_unit]
            return UnitNumber(self.value * factor, target_unit)
        
        logger.warning(f"不支持的单位转换: {self.unit} -> {target_unit}")
        return self

@dataclass
class DataColumn:
    """数据列类 - 存储沿程分布数据"""
    name: str
    label: str
    unit: str
    data: List[Any] = field(default_factory=list)
    
    def to_dict(self) -> dict:
        return {
            'name': self.name,
            'label': self.label,
            'unit': self.unit,
            'data': self.data
        }
    
    @classmethod
    def create_column(cls, name: str, label: str, unit: str, data: List[Any] = None) -> 'DataColumn':
        return cls(name, label, unit, data or [])

class ToDictMixin:
    """基础序列化混合类"""
    def to_dict(self) -> dict:
        result = {}
        for attr in dir(self):
            if not attr.startswith('_') and not callable(getattr(self, attr)):
                value = getattr(self, attr)
                if isinstance(value, (UnitNumber, DataColumn)):
                    result[attr] = value.to_dict()
                elif isinstance(value, list) and value and isinstance(value[0], (UnitNumber, DataColumn, ToDictMixin)):
                    result[attr] = [item.to_dict() for item in value]
                elif isinstance(value, ToDictMixin):
                    result[attr] = value.to_dict()
                elif isinstance(value, (int, float, str, bool, list, dict, tuple)):
                    result[attr] = value
        return result

@dataclass
class ReactionComponent(ToDictMixin):
    """反应组分类 - 存储组分基本信息"""
    name: str
    conc: UnitNumber
    is_reactant: bool = False
    stoichiometric_ratio: float = 1.0
    reaction_order: float = 1.0
    
    @classmethod
    def from_dict(cls, data: dict) -> 'ReactionComponent':
        return cls(
            name=data.get('name', ''),
            conc=UnitNumber.create_number(data.get('conc', 0.0), 'mol/L'),
            is_reactant=data.get('is_reactant', False),
            stoichiometric_ratio=data.get('stoichiometric_ratio', 1.0),
            reaction_order=data.get('reaction_order', 1.0)
        )

@dataclass
class KineticParams(ToDictMixin):
    """动力学参数类"""
    pre_exponential_factor: UnitNumber = field(default_factory=lambda: UnitNumber(0.0, '1/s'))
    activation_energy: UnitNumber = field(default_factory=lambda: UnitNumber(0.0, 'J/mol'))
    enthalpy_change: UnitNumber = field(default_factory=lambda: UnitNumber(0.0, 'J/mol'))
    
    @classmethod
    def from_array(cls, array: List[float]) -> 'KineticParams':
        """从优化结果数组创建实例"""
        return cls(
            pre_exponential_factor=UnitNumber(array[0], '1/s'),
            activation_energy=UnitNumber(array[1], 'J/mol'),
            enthalpy_change=UnitNumber(array[2], 'J/mol')
        )

@dataclass
class ReactorConfig(ToDictMixin):
    """反应器配置类"""
    diameter: UnitNumber = field(default_factory=lambda: UnitNumber(0.01, 'm'))
    length: UnitNumber = field(default_factory=lambda: UnitNumber(1.0, 'm'))
    heat_transfer_coef: UnitNumber = field(default_factory=lambda: UnitNumber(50.0, 'W/(m²·K)'))
    cooling_temp: UnitNumber = field(default_factory=lambda: UnitNumber(25.0, 'degC'))
    density: UnitNumber = field(default_factory=lambda: UnitNumber(1000.0, 'kg/m³'))
    specific_heat: UnitNumber = field(default_factory=lambda: UnitNumber(4186.0, 'J/(kg·K)'))
    inlet_temp: UnitNumber = field(default_factory=lambda: UnitNumber(30.0, 'degC'))
    volume_flow_rate: UnitNumber = field(default_factory=lambda: UnitNumber(10.0, 'mL/min'))
    components: List[ReactionComponent] = field(default_factory=list)

@dataclass
class ReactorSimulationResult(ToDictMixin):
    """反应器模拟结果类"""
    config: ReactorConfig
    kinetic_params: KineticParams
    position_data: DataColumn
    temp_data: DataColumn
    conc_data: List[DataColumn]
    conversion_data: List[DataColumn]
    exit_concentrations: List[UnitNumber]
    conversion_rates: List[Tuple[str, float]]
    timestamp: datetime.datetime = field(default_factory=datetime.datetime.now)

# ===================== 反应器核心计算类 =====================
class FlowReactor:
    """流动反应器核心计算类"""
    def __init__(self, config: ReactorConfig):
        self.config = config
        self.kinetic_params: Optional[KineticParams] = None
        
        # 单位标准化
        self._convert_to_si_units()
        # 衍生参数计算
        self._calculate_derived_parameters()
        # 反应体系初始化
        self._initialize_reaction_system()
    
    def _convert_to_si_units(self) -> None:
        """转换为国际单位制"""
        self.config.diameter = self.config.diameter.convert_unit('m')
        self.config.length = self.config.length.convert_unit('m')
        self.cooling_temp_k = self.config.cooling_temp.convert_unit('K').value
        self.inlet_temp_k = self.config.inlet_temp.convert_unit('K').value
        self.volume_flow_rate_si = self.config.volume_flow_rate.convert_unit('m^3/s').value
    
    def _calculate_derived_parameters(self) -> None:
        """计算衍生物理参数"""
        # 几何参数
        self.cross_section_area = math.pi * (self.config.diameter.value / 2) ** 2
        self.reactor_volume = self.cross_section_area * self.config.length.value
        
        # 流体力学参数
        self.inlet_velocity = self.volume_flow_rate_si / self.cross_section_area
        
        # 传热参数
        self.heat_transfer_const = 4 * self.config.heat_transfer_coef.value / self.config.diameter.value
        self.temp_change_const = 1 / (self.config.density.value * self.config.specific_heat.value * self.inlet_velocity)
    
    def _initialize_reaction_system(self) -> None:
        """初始化反应体系参数"""
        self.reactants = [comp for comp in self.config.components if comp.is_reactant]
        self.products = [comp for comp in self.config.components if not comp.is_reactant]
        
        # 参考组分（第一个反应物）
        self.ref_component = self.reactants[0] if self.reactants else self.config.components[0]
        
        # 数组化参数（便于计算）
        self.stoichiometry = np.array([comp.stoichiometric_ratio for comp in self.config.components], dtype=np.float64)
        self.reaction_orders = np.array([comp.reaction_order for comp in self.config.components], dtype=np.float64)
        self.initial_concentrations = np.array([comp.conc.value for comp in self.config.components], dtype=np.float64)
        
        # 反应物计量比取负
        for i, comp in enumerate(self.config.components):
            if comp.is_reactant and self.stoichiometry[i] > 0:
                self.stoichiometry[i] = -abs(self.stoichiometry[i])
    
    def _reaction_ode(self, x: float, y: List[float]) -> List[float]:
        """反应器核心ODE方程"""
        if not self.kinetic_params:
            raise ValueError("动力学参数未设置")
        
        T = y[0]      # 温度 (K)
        C = y[1:]     # 浓度数组 (mol/L)
        
        # 阿伦尼乌斯反应速率常数
        k = self.kinetic_params.pre_exponential_factor.value * np.exp(
            -self.kinetic_params.activation_energy.value / (GAS_CONSTANT * T)
        )
        
        # 反应速率计算
        reaction_rate = k * np.prod(C ** self.reaction_orders)
        reaction_rate = max(reaction_rate, 0.0)  # 非负约束
        
        # 热平衡计算
        enthalpy = abs(self.kinetic_params.enthalpy_change.value)
        q_reaction = enthalpy * reaction_rate * 1000  # 反应放热
        q_wall = self.heat_transfer_const * (self.cooling_temp_k - T)  # 壁面传热
        q_total = q_reaction + q_wall
        
        # 温度变化率
        dT_dx = q_total * self.temp_change_const

        # 浓度变化率
        dC_dx = np.zeros_like(C, dtype=np.float64)
        for i in range(len(C)):
            dC_dx[i] = self.stoichiometry[i] * reaction_rate / self.inlet_velocity

        return [dT_dx] + dC_dx.tolist()
    
    def solve_reactor_profile(self, num_points: int = 200) -> ReactorSimulationResult:
        """求解反应器沿程分布"""
        if not self.kinetic_params:
            raise ValueError("必须先设置动力学参数")
        
        # 计算位置点
        x_output = np.linspace(0, self.config.length.value, num_points)
        
        # 初始条件
        y0 = [self.inlet_temp_k] + self.initial_concentrations.tolist()
        
        # ODE求解
        sol = solve_ivp(
            self._reaction_ode,
            [0, self.config.length.value],
            y0,
            method='LSODA',
            t_eval=x_output,
            dense_output=False,
            rtol=RTOL,
            atol=ATOL
        )
        
        if not sol.success:
            raise RuntimeError(f"ODE求解失败: {sol.message}")
        
        # 结果提取
        x_output = sol.t
        T_sim_k = sol.y[0]
        C_sim = sol.y[1:].T
        T_sim_c = T_sim_k - 273.15  # 转换为°C
        
        # 结果处理
        conversion_rates = []
        conc_data_columns = []
        conversion_columns = []
        
        for i, comp in enumerate(self.config.components):
            # 浓度数据列
            conc_col = DataColumn.create_column(
                name=f"CONC_{comp.name}",
                label=f"{comp.name} Concentration",
                unit="mol/L",
                data=C_sim[:, i].tolist()
            )
            conc_data_columns.append(conc_col)
            
            # 转化率计算（仅反应物）
            if comp.is_reactant:
                initial_conc = self.initial_concentrations[i]
                if initial_conc == 0:
                    conversion = [0.0] * len(x_output)
                else:
                    conversion = [(initial_conc - c) / initial_conc * 100 for c in C_sim[:, i]]
                
                conv_col = DataColumn.create_column(
                    name=f"CONV_{comp.name}",
                    label=f"{comp.name} Conversion",
                    unit="%",
                    data=conversion
                )
                conversion_columns.append(conv_col)
                conversion_rates.append((comp.name, conversion[-1]))
        
        # 位置和温度数据列
        position_col = DataColumn.create_column('POS', "Position", "m", x_output.tolist())
        temp_col = DataColumn.create_column('TEMP', "Temperature", "degC", T_sim_c.tolist())
        
        # 出口浓度
        exit_concentrations = [
            UnitNumber(C_sim[-1, i], "mol/L") for i in range(len(self.config.components))
        ]
        
        return ReactorSimulationResult(
            config=self.config,
            kinetic_params=self.kinetic_params,
            position_data=position_col,
            temp_data=temp_col,
            conc_data=conc_data_columns,
            conversion_data=conversion_columns,
            exit_concentrations=exit_concentrations,
            conversion_rates=conversion_rates
        )

# ===================== 优化算法核心 =====================
def objective_function(theta: List[float], x_data: np.ndarray, temp_data: np.ndarray,
                      exit_conc_data: Optional[np.ndarray], reactor: FlowReactor) -> float:
    """目标函数：计算拟合误差"""
    try:
        # 设置动力学参数
        reactor.kinetic_params = KineticParams.from_array(theta)
        
        # 模拟计算
        result = reactor.solve_reactor_profile(num_points=len(x_data))
        
        # 温度误差（归一化）
        T_sim_raw = result.temp_data.data
        temp_errors = (temp_data - T_sim_raw) ** 2
        temp_error_sum = np.sum(temp_errors)
        
        epsilon = 1e-12
        temp_range = np.max(temp_data) - np.min(temp_data) + epsilon
        normalized_temp_error = temp_error_sum / (temp_range ** 2)
        
        # 浓度误差（仅反应物）
        conc_error = 0.0
        if exit_conc_data is not None and len(exit_conc_data) > 0:
            exit_conc_sim = [conc.value for conc in result.exit_concentrations]
            reactant_indices = [i for i, comp in enumerate(reactor.config.components) if comp.is_reactant]
            
            if reactant_indices:
                sim_concs = np.array([exit_conc_sim[i] for i in reactant_indices])
                actual_concs = np.array([exit_conc_data[i] for i in reactant_indices])
                rel_errors = np.abs((sim_concs - actual_concs) / (actual_concs + epsilon))
                conc_error = np.mean(rel_errors)
        
        # 加权总误差
        weight_temp = 0.7 if exit_conc_data is None else 0.5
        weight_conc = 0.3 if exit_conc_data is None else 0.5
        
        return weight_temp * normalized_temp_error + weight_conc * conc_error
    
    except Exception as e:
        logger.warning(f"目标函数计算异常: {str(e)}")
        return np.inf

def local_optimization_task(x0, bounds, x_data, temp_data, exit_conc_data, reactor):
    """单起点局部优化"""
    try:
        result = minimize(
            fun=objective_function,
            x0=x0,
            args=(x_data, temp_data, exit_conc_data, reactor),
            method='L-BFGS-B',
            bounds=bounds,
            options={'maxiter': MINIMIZE_MAXITER, 'ftol': 1e-6, 'gtol': 1e-6}
        )
        return result if result.success else None
    except Exception as e:
        logger.warning(f"局部优化失败: {str(e)}")
        return None

def multi_start_optimization(objective_func, bounds, x_data, temp_data,
                            exit_conc_data, reactor, num_starts=LOCAL_OPT_STARTS) -> Optional[Any]:
    """多起点局部优化"""
    best_result = None
    best_score = np.inf
    
    # 生成初始点
    initial_points = []
    for i in range(num_starts):
        if i == 0:
            x0 = np.array([b[0] + (b[1] - b[0]) * 0.3 for b in bounds])
        elif i == 1:
            x0 = np.array([b[0] + (b[1] - b[0]) * 0.7 for b in bounds])
        else:
            x0 = np.random.uniform([b[0] for b in bounds], [b[1] for b in bounds], size=len(bounds))
        initial_points.append(x0)
    
    # 串行执行优化
    for x0 in initial_points:
        result = local_optimization_task(x0, bounds, x_data, temp_data, exit_conc_data, reactor)
        if result is not None and result.fun < best_score:
            best_score = result.fun
            best_result = result
    
    return best_result

# ===================== 输入验证 =====================
def validate_input_data(data: dict) -> Tuple[bool, str]:
    """输入数据验证"""
    required_fields = [
        'diameter', 'length', 'heat_trans_coef', 'cooling_temp', 'density', 'scp',
        'reaction_temp', 'vol_rate', 'components', 'x_data', 'temp_data'
    ]
    
    # 检查必填字段
    missing_fields = [field for field in required_fields if field not in data]
    if missing_fields:
        return False, f"缺少必填参数: {', '.join(missing_fields)}"
    
    try:
        # 数值验证
        numeric_fields = ['diameter', 'length', 'heat_trans_coef', 'cooling_temp',
                         'density', 'scp', 'reaction_temp', 'vol_rate']
        for field in numeric_fields:
            val = float(data[field])
            if val <= 0 and field not in ['cooling_temp', 'reaction_temp']:
                return False, f"{field}必须大于0，当前值: {val}"
        
        # 组分验证
        components = data.get('components', [])
        if not components:
            return False, "必须至少指定一个反应组分"
        
        for i, comp in enumerate(components):
            if not isinstance(comp, dict) or 'name' not in comp:
                return False, f"第{i+1}个组分数据格式错误，必须包含'name'字段"
            if 'conc' not in comp:
                return False, f"组分'{comp.get('name')}'缺少浓度数据"
            float(comp['conc'])
        
        # 数据长度验证
        x_data = list(map(float, filter(None, data['x_data'].split())))
        temp_data = list(map(float, filter(None, data['temp_data'].split())))
        if len(x_data) != len(temp_data):
            return False, f"位置数据点数({len(x_data)})与温度数据点数({len(temp_data)})不匹配"
        if len(x_data) < 2:
            return False, "数据点数过少，至少需要2个数据点"
        
        # 出口浓度验证
        if 'conc_out' in data and data['conc_out']:
            conc_out = list(map(float, filter(None, data['conc_out'].split())))
            if len(conc_out) != len(components):
                return False, f"出口浓度数据点数({len(conc_out)})与组分数({len(components)})不匹配"
        
        return True, ""
    except (ValueError, TypeError) as e:
        return False, f"参数格式错误: {str(e)}"

# ===================== 核心API视图 =====================
# ===================== 核心API视图 =====================
@csrf_exempt
def analyze_reactor(request):
    """反应器分析核心接口 - 12.0版本保留核心计算功能"""
    if request.method == 'POST':
        # 1. 解析输入
        try:
            input_json = json.loads(request.body)
        except json.JSONDecodeError as e:
            logger.error(f"JSON解析错误: {str(e)}")
            return JsonResponse({'success': False, 'error': f"JSON格式错误: {str(e)}"}, status=400)
        
        # 2. 数据验证
        is_valid, err_msg = validate_input_data(input_json)
        if not is_valid:
            logger.warning(f"输入验证失败: {err_msg}")
            return JsonResponse({'success': False, 'error': err_msg}, status=400)
        
        # 3. 构建反应器配置
        try:
            components = []
            for comp_data in input_json['components']:
                is_reactant = comp_data.get('is_reactant', False)
                stoich_ratio = float(comp_data.get('stoichiometric_ratio', 1.0))
                
                if 'is_reactant' not in comp_data:
                    is_reactant = stoich_ratio < 0
                
                components.append(ReactionComponent(
                    name=comp_data['name'],
                    conc=UnitNumber.create_number(comp_data['conc'], 'mol/L'),
                    is_reactant=is_reactant,
                    stoichiometric_ratio=abs(stoich_ratio),
                    reaction_order=float(comp_data.get('reaction_order', 1.0))
                ))
            
            reactor_config = ReactorConfig(
                diameter=UnitNumber.create_number(input_json.get('diameter'), 'm'),
                length=UnitNumber.create_number(input_json.get('length'), 'm'),
                heat_transfer_coef=UnitNumber.create_number(input_json.get('heat_trans_coef'), 'W/(m²·K)'),
                cooling_temp=UnitNumber.create_number(input_json.get('cooling_temp'), 'degC'),
                density=UnitNumber.create_number(input_json.get('density'), 'kg/m³'),
                specific_heat=UnitNumber.create_number(input_json.get('scp'), 'J/(kg·K)'),
                inlet_temp=UnitNumber.create_number(input_json.get('reaction_temp'), 'degC'),
                volume_flow_rate=UnitNumber.create_number(input_json.get('vol_rate'), 'mL/min'),
                components=components
            )
            
            reactor = FlowReactor(reactor_config)
        except Exception as e:
            logger.error(f"反应器初始化失败: {str(e)}", exc_info=True)
            return JsonResponse({'success': False, 'error': f"参数处理错误: {str(e)}"}, status=400)
        
        # 4. 数据预处理
        try:
            x_data_raw = np.array(list(map(float, filter(None, input_json['x_data'].split())))) / 100  # cm转m
            temp_data = np.array(list(map(float, filter(None, input_json['temp_data'].split()))))
            
            exit_conc_data = None
            if 'conc_out' in input_json and input_json['conc_out']:
                exit_conc_data = np.array(list(map(float, filter(None, input_json['conc_out'].split()))))
        except Exception as e:
            logger.error(f"数据预处理失败: {str(e)}", exc_info=True)
            return JsonResponse({'success': False, 'error': f"数据格式错误: {str(e)}"}, status=400)
        
        # 5. 参数拟合
        try:
            # 差分进化全局搜索
            de_result = differential_evolution(
                func=objective_function,
                bounds=DEFAULT_PARAM_RANGES,
                args=(x_data_raw, temp_data, exit_conc_data, reactor),
                strategy='best1bin',
                maxiter=DE_MAXITER,
                popsize=DE_POPSIZE,
                mutation=DE_MUTATION,
                recombination=DE_RECOMBINATION,
                tol=DE_TOL,
                seed=DE_SEED,
                updating='immediate',
                workers=1,
                polish=False
            )
            
            # 多起点局部优化
            local_result = multi_start_optimization(
                objective_function,
                DEFAULT_PARAM_RANGES,
                x_data_raw,
                temp_data,
                exit_conc_data,
                reactor
            )
            
            # 选择最优结果
            if local_result and local_result.success:
                optimal_params = local_result.x
                final_score = local_result.fun
            else:
                if de_result.success:
                    optimal_params = de_result.x
                    final_score = de_result.fun
                else:
                    return JsonResponse({'success': False, 'error': "优化算法未收敛，请检查数据质量"}, status=500)
            
            if np.isinf(final_score) or np.isnan(final_score):
                return JsonResponse({'success': False, 'error': "拟合失败，建议调整参数范围"}, status=500)
            
        except Exception as e:
            logger.error(f"参数拟合失败: {str(e)}", exc_info=True)
            return JsonResponse({'success': False, 'error': f"拟合过程出错: {str(e)}"}, status=500)
        
        # 6. 生成结果
        try:
            reactor.kinetic_params = KineticParams.from_array(optimal_params)
            simulation_result = reactor.solve_reactor_profile(num_points=200)
            
            response_data = {
                'success': True,
                'result': {
                    'kinetic_params': simulation_result.kinetic_params.to_dict(),
                    'conversion_rates': [
                        {'component': name, 'conversion': f"{conv:.2f}%"}
                        for name, conv in simulation_result.conversion_rates
                    ],
                    'exit_concentrations': [
                        {'component': comp.name, 'concentration': conc.to_dict()}
                        for comp, conc in zip(simulation_result.config.components, simulation_result.exit_concentrations)
                    ],
                    'profile_data': {
                        'position': simulation_result.position_data.to_dict(),
                        'temperature': simulation_result.temp_data.to_dict(),
                        'concentrations': [col.to_dict() for col in simulation_result.conc_data],
                        'conversions': [col.to_dict() for col in simulation_result.conversion_data]
                    }
                }
            }
            
            return JsonResponse(response_data, status=200)
        except Exception as e:
            logger.error(f"结果生成失败: {str(e)}", exc_info=True)
            return JsonResponse({'success': False, 'error': f"结果处理出错: {str(e)}"}, status=500)
    
    else:
        return JsonResponse({'success': False, 'error': "仅支持POST方法"}, status=405)

@csrf_exempt
def inverse_kinetics(request):
    """反推动力学参数API - 12.0版本保留核心计算功能"""
    if request.method == 'POST':
        try:
            input_json = json.loads(request.body)
            
            # 验证必需字段
            required_fields = ['reactor', 'solution', 'reaction', 'chemicals']
            for field in required_fields:
                if field not in input_json:
                    return JsonResponse({'success': False, 'error': f"缺少必需字段: {field}"}, status=400)
            
            solution = input_json['solution']
            if 'exp_position' not in solution or 'exp_temp' not in solution:
                return JsonResponse({'success': False, 'error': "缺少实验数据"}, status=400)
            
            # 转换实验数据
            exp_position = np.array(solution['exp_position'])
            exp_temp = np.array(solution['exp_temp'])
            
            if len(exp_position) != len(exp_temp) or len(exp_position) < 3:
                return JsonResponse({'success': False, 'error': "实验数据不匹配或过少"}, status=400)
            
            # 构建反应器配置
            components = []
            for chem in input_json['chemicals']:
                reaction_comp = None
                for kin in input_json['reaction']['kinetics']:
                    for comp in kin['components']:
                        if comp['chemical']['uid'] == chem['uid']:
                            reaction_comp = comp
                            break
                    if reaction_comp:
                        break
                
                if reaction_comp:
                    conc = next((x['concentration']['value'] for x in solution['inlet_components']
                                if x['chemical']['uid'] == chem['uid']), 0.0)
                    components.append({
                        'name': chem['label'],
                        'conc': conc,
                        'is_reactant': reaction_comp['type'] == 'Reactant',
                        'stoichiometric_ratio': float(reaction_comp.get('stoichiometric_ratio', 1.0)),
                        'reaction_order': float(reaction_comp.get('reaction_order', 1.0))
                    })
            
            # 创建反应器
            stoichiometry = [c['stoichiometric_ratio'] * (-1 if c['is_reactant'] else 1) for c in components]
            reaction_orders = [c['reaction_order'] for c in components]
            
            reactor_config = ReactorConfig(
                diameter=UnitNumber.create_number(input_json['reactor']['diameter']['value'], 'm'),
                length=UnitNumber.create_number(input_json['reactor']['length']['value'], 'm'),
                heat_transfer_coef=UnitNumber.create_number(input_json['reactor']['heat_transfer_coeff']['value'], 'W/(m²·K)'),
                cooling_temp=UnitNumber.create_number(solution['wall_temp']['value'], 'degC'),
                density=UnitNumber.create_number(input_json['reactor'].get('density', {'value': 1000})['value'], 'kg/m³'),
                specific_heat=UnitNumber.create_number(input_json['reactor'].get('specific_heat', {'value': 4186})['value'], 'J/(kg·K)'),
                inlet_temp=UnitNumber.create_number(solution['inlet_temp']['value'], 'degC'),
                volume_flow_rate=UnitNumber.create_number(solution['inlet_flow_rate']['value'], 'm^3/s'),
                components=[ReactionComponent(
                    name=comp['name'],
                    conc=UnitNumber.create_number(comp['conc'], 'mol/L'),
                    is_reactant=comp['is_reactant'],
                    stoichiometric_ratio=comp['stoichiometric_ratio'],
                    reaction_order=comp['reaction_order']
                ) for comp in components]
            )
            
            reactor = FlowReactor(reactor_config)
            
            # 出口浓度数据
            exit_conc_data = None
            if 'exp_concentrations' in solution and solution['exp_concentrations']:
                conc_list = []
                for chem_uid, conc_array in solution['exp_concentrations'].items():
                    if isinstance(conc_array, list) and len(conc_array) > 0:
                        conc_list.append(conc_array[-1])
                if conc_list:
                    exit_conc_data = np.array(conc_list)
            
            # 参数拟合
            de_result = differential_evolution(
                func=objective_function,
                bounds=DEFAULT_PARAM_RANGES,
                args=(exp_position, exp_temp, exit_conc_data, reactor),
                strategy='best1bin',
                maxiter=DE_MAXITER,
                popsize=DE_POPSIZE,
                mutation=DE_MUTATION,
                recombination=DE_RECOMBINATION,
                tol=DE_TOL,
                seed=DE_SEED,
                updating='immediate',
                workers=1,
                polish=False
            )
            
            local_result = multi_start_optimization(
                objective_function,
                DEFAULT_PARAM_RANGES,
                exp_position,
                exp_temp,
                exit_conc_data,
                reactor
            )
            
            if local_result and local_result.success:
                optimal_params = local_result.x
                residual = local_result.fun
            else:
                optimal_params = de_result.x
                residual = de_result.fun
            
            # 生成拟合曲线
            reactor.kinetic_params = KineticParams.from_array(optimal_params)
            fit_result = reactor.solve_reactor_profile(num_points=200)
            
            # 准备返回数据
            response_data = {
                'success': True,
                'optimized_params': [{
                    'A': optimal_params[0],
                    'E': optimal_params[1],
                    'H': optimal_params[2],
                    'n': {comp.name: comp.reaction_order for comp in reactor.config.components if comp.is_reactant}
                }],
                'residual': float(residual),
                'fit_curve': {
                    'position': fit_result.position_data.data,
                    'temperature': fit_result.temp_data.data,
                    'concentrations': {col.name.replace('CONC_', ''): col.data for col in fit_result.conc_data}
                },
                'experimental_data': {
                    'position': exp_position.tolist(),
                    'temperature': exp_temp.tolist(),
                    'concentrations': solution.get('exp_concentrations', {})
                }
            }
            
            return JsonResponse(response_data, status=200)
            
        except Exception as e:
            logger.error(f"反推参数失败: {str(e)}", exc_info=True)
            return JsonResponse({'success': False, 'error': f"反推过程出错: {str(e)}"}, status=500)
    
    return JsonResponse({'success': False, 'error': "仅支持POST方法"}, status=405)

def index(request):
    """主页视图 - 简化版本，只提供核心功能"""
    from django.shortcuts import render
    
    # 默认配置数据
    default_config = {
        'diameter': '0.01',
        'length': '1.0',
        'heat_trans_coef': '50',
        'cooling_temp': '25',
        'density': '1000',
        'scp': '4186',
        'reaction_temp': '30',
        'vol_rate': '10',
        'x_data': '0 20 40 60 80 100',
        'temp_data': '30 38 45 49 51 52',
        'components': [
            {
                'name': 'A',
                'conc': '1.0',
                'is_reactant': True,
                'stoichiometric_ratio': '1.0',
                'reaction_order': '1.0'
            },
            {
                'name': 'B',
                'conc': '0.0',
                'is_reactant': False,
                'stoichiometric_ratio': '1.0',
                'reaction_order': '0.0'
            }
        ]
    }
    
    return render(request, 'index.html', {'default_config': default_config})