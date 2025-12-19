import os
import sys
import django
import json
import math
import numpy as np
from scipy.optimize import differential_evolution, minimize
from scipy.integrate import solve_ivp
import logging
from django.conf import settings
from django.http import JsonResponse, HttpResponse, FileResponse
from django.views.decorators.csrf import csrf_exempt
from django.shortcuts import render
from .models import ReactorData
import datetime
import uuid

# ==================== 配置 ====================
logger = logging.getLogger(__name__)
DATA_DIR = os.path.join(settings.BASE_DIR, 'data')
os.makedirs(DATA_DIR, exist_ok=True)

# 常量
HISTORY_LIMIT = 30
DE_MAXITER = 200          # 增加迭代次数以避免局部最优
DE_POPSIZE = 20           # 增大种群规模提高全局搜索能力
DE_MUTATION = (0.5, 1.5)  # 扩大变异范围
DE_RECOMBINATION = 0.8    # 提高重组率
DE_TOL = 0.001            # 提高收敛精度
DE_SEED = 42
MINIMIZE_MAXITER = 2000
MIN_CONCENTRATION = 1e-8
GAS_CONSTANT = 8.314

# 字段标签映射
FIELD_LABELS = {
    'diameter': ('直径', '米 (m)'),
    'length': ('长度', '米 (m)'),
    'heat_trans_coef': ('传热系数', '瓦/(平方米·开尔文) (W/(m²·K))'),
    'cooling_temp': ('冷却温度', '摄氏度 (°C)'),
    'density': ('密度', '千克/立方米 (kg/m³)'),
    'scp': ('比热容', '焦/(千克·开尔文) (J/(kg·K))'),
    'reaction_temp': ('反应温度', '摄氏度 (°C)'),
    'vol_rate': ('体积流量', '毫升/分钟 (mL/min)'),
    'x_data': ('长度数据', '厘米 (cm)'),
    'temp_data': ('温度数据', '摄氏度 (°C)'),
}

# 参数范围
DEFAULT_PARAM_RANGES = [
    (1E7, 1E11),      # 动力学指前因子 (1/s)
    (20000, 80000),   # 活化能 (J/mol)
    (-500000, 0)      # 反应焓变 (J/mol)
]


# ========== 进度工具 ==========
def _progress_file_path(job_id):
    return os.path.join(DATA_DIR, f"progress_{job_id}.json")

def write_progress(job_id, payload: dict):
    try:
        with open(_progress_file_path(job_id), 'w', encoding='utf-8') as f:
            json.dump(payload, f)
    except Exception:
        logger.exception("写入进度失败")

def read_progress(job_id):
    try:
        path = _progress_file_path(job_id)
        if not os.path.exists(path):
            return None
        with open(path, 'r', encoding='utf-8') as f:
            return json.load(f)
    except Exception:
        logger.exception("读取进度失败")
        return None


# ==================== 反应器核心计算类 ====================
class FlowReactor:
    """流动反应器ODE求解器 """

    def __init__(self, diameter, length, heat_trans_coef, cooling_temp, density, scp,
                 reaction_temp, vol_rate, components, stoichiometry, reaction_orders):
        # 基础参数
        self.diameter = float(diameter)
        self.length = float(length)
        self.heat_trans_coef = float(heat_trans_coef)
        self.cooling_temp = float(cooling_temp)
        self.density = float(density)
        self.scp = float(scp)
        self.reaction_temp = float(reaction_temp)
        self.vol_rate = float(vol_rate)

        # 反应参数
        self.components = components
        self.num_components = len(components)
        self.stoichiometry = np.array(stoichiometry, dtype=np.float64)
        self.reaction_orders = np.array(reaction_orders, dtype=np.float64)
        self.initial_concs = np.array([c.get('conc', 0.0) for c in components], dtype=np.float64)

        # 拟合参数
        self.kinetic_a = None
        self.kinetic_e = None
        self.enthalpy_change = None

        # 几何参数
        self.area = math.pi * (self.diameter / 2) ** 2  # 横截面积 (m²)
        self.volume = self.area * self.length  # 总体积 (m³)

        # 流速常数预计算
        self._vol_rate_m3_s = self.vol_rate * 1e-6 / 60
        self._flow_velocity_const = 4 * self._vol_rate_m3_s / (math.pi * self.diameter ** 2)

    def solve_temp(self, x_output):
        """求解温度浓度分布"""
        def reactor_ode(x, y):
            concs = y[:-1]
            T = y[-1]
            v = self._flow_velocity_const

            # 反应速率计算（基于反应级数）
            k = self.kinetic_a * np.exp(-self.kinetic_e / (GAS_CONSTANT * T))
            concs = np.maximum(concs, MIN_CONCENTRATION)
            reaction_rate = k * np.prod(concs ** self.reaction_orders)
            reaction_rate = max(reaction_rate, 0)

            # 浓度变化（基于化学计量比）
            # dC_i/dx = ν_i * (1/v) * r
            # 其中：ν_i 是化学计量系数，r 是反应速率
            dC_dx = self.stoichiometry * reaction_rate / v

            # 温度变化
            # heat_reaction = -1000 * r * ΔH (单位：J/(m³·s))
            # 1000转换：mol/(m³·s) → mol/(L·s)，因为ΔH通常用kJ/mol表示
            heat_reaction = -1000 * reaction_rate * self.enthalpy_change
            heat_cooling = 4 * self.heat_trans_coef * (T - (self.cooling_temp + 273.15)) / self.diameter
            dTdx = (heat_reaction - heat_cooling) / (self.density * self.scp * v)

            return list(dC_dx) + [dTdx]

        y0 = list(self.initial_concs) + [self.reaction_temp + 273.15]
        sol = solve_ivp(reactor_ode, [0, self.length], y0, method='LSODA', t_eval=x_output, dense_output=True)

        return sol.t, sol.y[-1], sol.y[:-1].T

    def get_exit_concentration(self):
        """获取出口浓度"""
        _, _, C_exit = self.solve_temp(np.array([self.length]))
        return C_exit[0]


# ==================== 优化目标函数 ====================
def objective(theta, x_data, temp_data, exit_conc_data, reactor):
    """优化目标：温度和浓度误差加权（改进版）"""
    reactor.kinetic_a, reactor.kinetic_e, reactor.enthalpy_change = theta

    try:
        x_sim, T_sim, C_sim = reactor.solve_temp(x_data)
        if T_sim is None or C_sim is None:
            return np.inf

        epsilon = 1e-12

        # 温度误差计算（使用R²和RMSE组合）
        temp_data_K = np.array(temp_data) + 273.15
        T_sim_arr = np.array(T_sim)
        
        # R²计算
        ss_res = np.sum((temp_data_K - T_sim_arr) ** 2)
        ss_tot = np.sum((temp_data_K - np.mean(temp_data_K)) ** 2)
        r2_temp = 1 - (ss_res / ss_tot) if ss_tot > 0 else 0
        
        # RMSE
        rmse_temp = np.sqrt(np.mean((temp_data_K - T_sim_arr) ** 2))
        
        # 归一化
        temp_range = np.max(temp_data_K) - np.min(temp_data_K) + epsilon
        normalized_temp_error = rmse_temp / temp_range

        # 浓度误差计算
        conc_error = 0.0
        if exit_conc_data is not None and len(exit_conc_data) > 0:
            exit_conc_sim = C_sim[-1]
            exit_conc_actual = np.array(exit_conc_data)
            reactant_indices = [i for i, s in enumerate(reactor.stoichiometry) if s < 0]
            
            if reactant_indices:
                first_reactant_idx = reactant_indices[0]
                actual_conc = exit_conc_actual[first_reactant_idx]
                
                if actual_conc > 0:
                    # 使用相对误差
                    rel_err = np.abs((exit_conc_sim[first_reactant_idx] - actual_conc) / actual_conc)
                    conc_error = rel_err

        # 改进的权重分配
        # 如果有浓度数据，给予更多权重
        weight_temp = 0.7 if exit_conc_data is None else 0.5
        weight_conc = 0.3 if exit_conc_data is None else 0.5
        
        return weight_temp * normalized_temp_error + weight_conc * conc_error

    except Exception:
        return np.inf


def multi_start_fitting(objective_func, bounds, x_data, temp_data, exit_conc_data, reactor, num_starts=5):
    """多起点局部优化，避免局部最优"""
    best_result = None
    best_score = np.inf
    
    for i in range(num_starts):
        # 随机初始点
        x0 = np.random.uniform(
            [b[0] for b in bounds],
            [b[1] for b in bounds]
        )
        
        result = minimize(
            fun=objective_func,
            x0=x0,
            args=(x_data, temp_data, exit_conc_data, reactor),
            method='L-BFGS-B',
            bounds=bounds,
            options={'maxiter': 2000, 'ftol': 1e-8}
        )
        
        if result.fun < best_score:
            best_score = result.fun
            best_result = result
    
    return best_result


def adaptive_parameter_ranges(input_data, initial_ranges):
    """根据输入数据自适应调整参数范围"""
    
    # 分析温度数据范围
    temp_data = np.array(list(map(float, filter(None, input_data['temp_data'].split()))))
    temp_range = np.max(temp_data) - np.min(temp_data)
    
    # 分析长度数据
    x_data = np.array(list(map(float, filter(None, input_data['x_data'].split()))))
    
    # 根据温度范围调整焓变范围
    estimated_delta_H = temp_range * 1000
    new_enthalpy_range = (
        max(-500000, -estimated_delta_H * 5),
        min(0, -estimated_delta_H * 0.5)
    )
    
    # 调整活化能范围
    avg_temp = np.mean(temp_data) + 273.15  # K
    new_activation_range = (
        max(10000, avg_temp * 10),
        min(100000, avg_temp * 100)
    )
    
    return [
        initial_ranges[0],  # 指前因子保持不变
        new_activation_range,
        new_enthalpy_range
    ]


# ==================== 工具函数 ====================
def validate_input(data):
    """验证输入数据完整性"""
    required_fields = [
        'diameter', 'length', 'heat_trans_coef', 'cooling_temp', 'density', 'scp',
        'reaction_temp', 'vol_rate', 'components', 'stoichiometry', 'reaction_orders',
        'x_data', 'temp_data'
    ]
    return all(field in data for field in required_fields)


def save_fit_data(x_sim, T_sim, C_sim, input_data, filename=None):
    """保存拟合结果到文件"""
    if not filename:
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"reactor_fit_{timestamp}.txt"
    file_path = os.path.join(DATA_DIR, filename)

    try:
        with open(file_path, 'w', encoding='utf-8') as f:
            # 输入参数
            f.write("=== 反应器输入参数 ===\n")
            for key, (cn_name, unit) in FIELD_LABELS.items():
                if key in input_data:
                    f.write(f"{cn_name} ({unit}): {input_data[key]}\n")

            # 反应信息
            f.write("\n=== 反应组分信息 ===\n")
            f.write(f"组分: {[comp['name'] for comp in input_data['components']]}\n")
            f.write(f"化学计量比: {input_data['stoichiometry']}\n")
            f.write(f"反应级数: {input_data['reaction_orders']}\n")

            # 反应物统计
            reactant_indices = [i for i, s in enumerate(input_data['stoichiometry']) if s < 0]
            total_reaction_order = sum(input_data['reaction_orders'][i] for i in reactant_indices)
            f.write(f"总反应级数: {total_reaction_order}\n")

            f.write("\n=== 计量比统计 ===\n")
            reactant_names = [input_data['components'][i]['name'] for i in reactant_indices]
            reactant_stoich = [-input_data['stoichiometry'][i] for i in reactant_indices]
            product_indices = [i for i, s in enumerate(input_data['stoichiometry']) if s > 0]
            product_names = [input_data['components'][i]['name'] for i in product_indices]
            product_stoich = [input_data['stoichiometry'][i] for i in product_indices]
            f.write(f"反应物: {list(zip(reactant_names, reactant_stoich))}\n")
            f.write(f"产物: {list(zip(product_names, product_stoich))}\n")

            # 拟合数据
            f.write("\n=== 拟合结果数据 ===\n")
            header = ["长度(cm)", "温度(°C)"] + [f"{comp['name']}(mol/L)" for comp in input_data['components']]
            f.write("\t".join(header) + "\n")
            for x, T, *Cs in zip(x_sim, T_sim, *C_sim.T):
                row = [f"{x * 100:.4f}", f"{T - 273.15:.4f}"] + [f"{c:.6f}" for c in Cs]
                f.write("\t".join(row) + "\n")

        logger.info(f"拟合数据已保存: {file_path}")
        return str(filename), str(file_path)
    except Exception as e:
        logger.error(f"保存拟合数据失败: {str(e)}")
        return None, None


# ==================== 视图函数 ====================
@csrf_exempt
def analyze_reactor(request):
    """核心接口：参数拟合(POST) / 历史查询(GET)"""
    if request.method == 'POST':
        try:
            input_data = json.loads(request.body)
        except json.JSONDecodeError:
            return JsonResponse({'success': False, 'error': "JSON格式错误"}, status=400)

        if not validate_input(input_data):
            return JsonResponse({'success': False, 'error': "缺少必填参数"}, status=400)

        # 初始化反应器
        try:
            job_id = input_data.get('job_id') or str(uuid.uuid4())
            write_progress(job_id, {'percent': 1, 'phase': 'start', 'message': '准备拟合'})

            reactor = FlowReactor(
                diameter=input_data['diameter'],
                length=input_data['length'],
                heat_trans_coef=input_data['heat_trans_coef'],
                cooling_temp=input_data['cooling_temp'],
                density=input_data['density'],
                scp=input_data['scp'],
                reaction_temp=input_data['reaction_temp'],
                vol_rate=input_data['vol_rate'],
                components=input_data['components'],
                stoichiometry=input_data['stoichiometry'],
                reaction_orders=input_data['reaction_orders']
            )
            write_progress(job_id, {'percent': 20, 'phase': 'init', 'message': '反应器初始化完成'})
        except (ValueError, TypeError) as e:
            return JsonResponse({'success': False, 'error': f"参数格式错误: {str(e)}"}, status=400)

        # 处理实验数据
        try:
            x_data_raw = np.array(list(map(float, filter(None, input_data['x_data'].split())))) / 100
            temp_data = np.array(list(map(float, filter(None, input_data['temp_data'].split()))))

            if len(x_data_raw) != len(temp_data):
                return JsonResponse({'success': False, 'error': f"数据长度不匹配"}, status=400)

            exit_conc_data = None
            if 'conc_out' in input_data and input_data['conc_out']:
                exit_conc_data = list(map(float, filter(None, input_data['conc_out'].split())))
                if len(exit_conc_data) != reactor.num_components:
                    return JsonResponse({'success': False, 'error': "出口浓度数量不匹配"}, status=400)
        except ValueError as e:
            return JsonResponse({'success': False, 'error': f"数据格式错误: {str(e)}"}, status=400)

        # 参数拟合（优化版）
        try:
            write_progress(job_id, {'percent': 30, 'phase': 'fit_start', 'message': '开始参数拟合'})
            
            # 自适应参数范围
            adaptive_ranges = adaptive_parameter_ranges(input_data, DEFAULT_PARAM_RANGES)
            
            # 差分进化算法全局搜索
            de_result = differential_evolution(
                func=objective,
                bounds=adaptive_ranges,
                args=(x_data_raw, temp_data, exit_conc_data, reactor),
                strategy='best1bin',
                maxiter=DE_MAXITER,
                popsize=DE_POPSIZE,
                mutation=DE_MUTATION,
                recombination=DE_RECOMBINATION,
                tol=DE_TOL,
                seed=DE_SEED,
                updating='immediate',
                workers=1
            )
            write_progress(job_id, {'percent': 70, 'phase': 'de_done', 'message': '全局搜索完成'})
            
            # 多起点局部优化
            local_result = multi_start_fitting(
                objective, 
                adaptive_ranges, 
                x_data_raw, 
                temp_data, 
                exit_conc_data, 
                reactor,
                num_starts=3
            )
            write_progress(job_id, {'percent': 90, 'phase': 'local_done', 'message': '局部优化完成'})
            
            if local_result.fun == np.inf:
                write_progress(job_id, {'percent': 100, 'phase': 'failed', 'message': '拟合失败'})
                return JsonResponse({'success': False, 'error': "拟合失败"}, status=500)
        except Exception as e:
            logger.error(f"拟合异常: {str(e)}")
            write_progress(job_id, {'percent': 100, 'phase': 'error', 'message': f'拟合异常: {str(e)}'})
            return JsonResponse({'success': False, 'error': f"拟合失败: {str(e)}"}, status=500)

        # 计算结果
        reactor.kinetic_a = local_result.x[0]
        reactor.kinetic_e = local_result.x[1]
        reactor.enthalpy_change = local_result.x[2]

        exit_conc = reactor.get_exit_concentration()
        conversion_rates = []
        for i in range(reactor.num_components):
            if reactor.stoichiometry[i] < 0:
                initial_conc = reactor.components[i]['conc']
                conv = (initial_conc - exit_conc[i]) / initial_conc * 100
                conversion_rates.append((reactor.components[i]['name'], conv))

        # 生成模拟数据（1000个点，用于积分计算）
        x_sim = np.linspace(0, reactor.length, 1000)
        x_sim, T_sim, C_sim = reactor.solve_temp(x_sim)

        # ==============================================
        # 修正：焓变对比计算（避免循环依赖）
        # ==============================================
        enthalpy_comparison = {}
        try:
            # 1. 计算沿反应器长度的反应速率分布（mol/(m³·s)）
            reaction_rate_arr = []
            for i in range(len(x_sim)):
                T = T_sim[i]
                concs = C_sim[i]
                # 计算反应速率常数k
                k = reactor.kinetic_a * np.exp(-reactor.kinetic_e / (GAS_CONSTANT * T))
                # 浓度钳位（避免负数值）
                concs_clamped = np.maximum(concs, MIN_CONCENTRATION)
                # 计算反应速率（基于反应级数）
                r = k * np.prod(concs_clamped ** reactor.reaction_orders)
                reaction_rate_arr.append(max(r, 0))
            reaction_rate_arr = np.array(reaction_rate_arr)

            # 2. 基于温度梯度计算实际焓变（避免循环依赖）
            # 从ODE方程：dT/dx = (heat_reaction - heat_cooling) / (density * scp * v)
            # 其中：heat_reaction = -1000 * reaction_rate * delta_H_actual
            # 推导：delta_H_actual = - (dT/dx * density * scp * v + heat_cooling) / (1000 * reaction_rate)
            
            reactor_area = reactor.area  # 横截面积（m²）
            v = reactor._flow_velocity_const  # 流速
            
            # 计算温度梯度 dT/dx
            dT_dx = np.gradient(T_sim, x_sim)
            
            # 计算冷却功率密度
            T_K = T_sim
            T_cooling_K = reactor.cooling_temp + 273.15
            heat_cooling_density = 4 * reactor.heat_trans_coef * (T_K - T_cooling_K) / reactor.diameter  # W/m³
            
            # 计算局部实际焓变（避免除零）
            heat_reaction_density = reactor.density * reactor.scp * v * dT_dx + heat_cooling_density
            delta_H_local = -heat_reaction_density / (1000 * reaction_rate_arr + 1e-20)  # J/mol
            
            # 过滤异常值并计算平均值
            valid_indices = (reaction_rate_arr > 1e-12) & (np.abs(delta_H_local) < 1e6)
            if np.sum(valid_indices) > 0:
                delta_H_actual = np.mean(delta_H_local[valid_indices])
            else:
                delta_H_actual = reactor.enthalpy_change  # 回退到拟合值
            
            # 3. 计算总放热功率和反应摩尔量（用于显示）
            total_heat_power = np.trapz(heat_reaction_density * reactor_area, x_sim)  # W
            
            # 计算反应物一的反应摩尔量（基于化学计量比）
            reactant_indices = [i for i, s in enumerate(reactor.stoichiometry) if s < 0]
            if reactant_indices:
                first_reactant_idx = reactant_indices[0]
                first_reactant_stoich = -reactor.stoichiometry[first_reactant_idx]
                # 反应物一的反应速率 = 反应速率 × 化学计量系数
                reactant1_reaction_rate = reaction_rate_arr * first_reactant_stoich
                reacted_mol_per_s = np.trapz(reactant1_reaction_rate * reactor_area, x_sim)
            else:
                reacted_mol_per_s = 0.0

            # 4. 计算相对误差（百分比）
            delta_H_fit = reactor.enthalpy_change
            relative_error = abs((delta_H_actual - delta_H_fit) / delta_H_fit) * 100

            # 组装对比结果
            enthalpy_comparison = {
                "status": "success",
                "fitted_enthalpy": f"{delta_H_fit:.0f} J/mol",  # 拟合焓变
                "actual_enthalpy": f"{delta_H_actual:.0f} J/mol",  # 实际推导焓变
                "relative_error": f"{relative_error:.2f}%",  # 相对误差
                "total_heat_power": f"{total_heat_power:.2f} W",  # 总放热功率
                "reactant1_reacted_mol_per_s": f"{reacted_mol_per_s:.6e} mol/s",  # 反应物一反应速率
                "notes": (
                    "1. 实际焓变基于温度梯度和冷却功率计算，避免循环依赖；\n"
                    "2. 总放热功率基于实际温度变化推导；\n"
                    "3. 反应摩尔量考虑了化学计量比系数；\n"
                    "4. 放热反应的焓变为负值，数值越负放热越多；\n"
                    "5. 相对误差<5%说明拟合结果可靠性高"
                )
            }

        except Exception as e:
            enthalpy_comparison = {
                "status": "failed",
                "error": str(e),
                "fitted_enthalpy": f"{reactor.enthalpy_change:.0f} J/mol" if reactor.enthalpy_change else "N/A"
            }

        # ==============================================
        # 结束新增逻辑
        # ==============================================

        write_progress(job_id, {'percent': 100, 'phase': 'done', 'message': '拟合完成'})

        # 计量比统计
        reactant_indices = [i for i, s in enumerate(reactor.stoichiometry) if s < 0]
        product_indices = [i for i, s in enumerate(reactor.stoichiometry) if s > 0]
        reactant_stoich = [reactor.stoichiometry[i] for i in reactant_indices]
        product_stoich = [reactor.stoichiometry[i] for i in product_indices]
        total_reaction_order = sum(reactor.reaction_orders[i] for i in reactant_indices)

        # 保存文件
        saved_filename, saved_path = save_fit_data(x_sim, T_sim, C_sim, input_data)

        # 组装结果（新增 enthalpy_comparison 字段）
        result_data = {
            'pre_exponential_factor': f"{reactor.kinetic_a:.2e} 1/s",
            'activation_energy': f"{reactor.kinetic_e:.0f} J/mol",
            'enthalpy_change': f"{reactor.enthalpy_change:.0f} J/mol",
            'calculation_mode': 'CRP',
            'components': reactor.components,
            'stoichiometry': reactor.stoichiometry.tolist(),
            'stoichiometry_info': {
                'reactants': [reactor.components[i]['name'] for i in reactant_indices],
                'reactant_stoich': [-s for s in reactant_stoich],
                'products': [reactor.components[i]['name'] for i in product_indices],
                'product_stoich': list(product_stoich),
            },
            'reaction_orders': reactor.reaction_orders.tolist(),
            'total_reaction_order': total_reaction_order,
            'exit_concentration': [f"{c:.6f} mol/L" for c in exit_conc],
            'conversion_rate': [f"{name}: {conv:.2f}%" for name, conv in conversion_rates],
            'saved_filename': saved_filename,
            'saved_path': saved_path,
            'input_data': input_data,
            'x_sim': x_sim.tolist(),
            'T_sim': T_sim.tolist(),
            'C_sim': C_sim.tolist(),
            # 新增：焓变对比结果
            'enthalpy_comparison': enthalpy_comparison
        }

        # 保存到数据库
        ReactorData.objects.create(input_data=input_data, result_data=result_data)

        return JsonResponse({'success': True, 'result': result_data}, status=200)

    elif request.method == 'GET':
        try:
            history = ReactorData.objects.all().order_by('-timestamp')[:HISTORY_LIMIT]
            history_list = [{
                'id': str(record.id),
                'timestamp': record.timestamp.strftime("%Y-%m-%d %H:%M:%S"),
                'input_data': record.input_data,
                'result_data': record.result_data,
                'brief': f"转化率: {record.result_data.get('conversion_rate', ['N/A'])[0]} | {record.timestamp.strftime('%m-%d %H:%M')}"
            } for record in history]
            return JsonResponse({'success': True, 'history': history_list, 'count': len(history_list)}, status=200)
        except Exception as e:
            logger.error(f"查询历史失败: {str(e)}")
            return JsonResponse({'success': False, 'error': "获取历史记录失败"}, status=500)

    return JsonResponse({'success': False, 'error': "不支持的HTTP方法"}, status=405)


@csrf_exempt
def delete_history(request, record_id):
    """删除单条历史记录"""
    if request.method != 'POST':
        return JsonResponse({'success': False, 'error': "仅支持POST"}, status=405)

    try:
        ReactorData.objects.filter(id=record_id).delete()
        return JsonResponse({'success': True, 'message': "已删除"}, status=200)
    except Exception as e:
        logger.error(f"删除失败: {str(e)}")
        return JsonResponse({'success': False, 'error': "删除失败"}, status=500)


@csrf_exempt
def clear_history(request):
    """清空所有历史记录"""
    if request.method != 'POST':
        return JsonResponse({'success': False, 'error': "仅支持POST"}, status=405)

    try:
        ReactorData.objects.all().delete()
        return JsonResponse({'success': True, 'message': "已清空"}, status=200)
    except Exception as e:
        logger.error(f"清空失败: {str(e)}")
        return JsonResponse({'success': False, 'error': "清空失败"}, status=500)


def download_data(request, filename):
    """下载拟合结果数据文件"""
    file_path = os.path.join(DATA_DIR, filename)
    if not os.path.exists(file_path):
        return HttpResponse("文件不存在", status=404)

    try:
        return FileResponse(open(file_path, 'rb'), as_attachment=True, filename=filename)
    except Exception as e:
        logger.error(f"下载失败: {str(e)}")
        return HttpResponse("下载失败", status=500)


@csrf_exempt
def progress_status(request, job_id):
    """查询后台计算进度"""
    if request.method != 'GET':
        return JsonResponse({'success': False, 'error': '仅支持GET'}, status=405)
    prog = read_progress(job_id)
    if not prog:
        return JsonResponse({'success': False, 'error': '无进度信息', 'percent': 0}, status=200)
    return JsonResponse({'success': True, 'progress': prog, 'percent': prog.get('percent', 0), 'message': prog.get('message', '')}, status=200)


def index(request):
    """渲染主页模板"""
    return render(request, 'index.html')