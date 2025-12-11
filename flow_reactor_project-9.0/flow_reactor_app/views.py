import json
import math
import numpy as np
from scipy.optimize import differential_evolution, minimize
from scipy.integrate import solve_ivp
import logging
import os
from pathlib import Path
from django.conf import settings
from django.http import JsonResponse, HttpResponse, FileResponse
from django.views.decorators.csrf import csrf_exempt
from django.shortcuts import render
from .models import ReactorData
import datetime

# ==================== 配置 ====================
logger = logging.getLogger(__name__)
DATA_DIR = Path(settings.BASE_DIR) / 'data'
DATA_DIR.mkdir(parents=True, exist_ok=True)

# 算法配置常量
HISTORY_LIMIT = 30
DE_MAXITER = 50
DE_POPSIZE = 10
DE_MUTATION = (0.5, 1)
DE_RECOMBINATION = 0.7
DE_TOL = 0.05
DE_SEED = 42
MINIMIZE_MAXITER = 1000
MIN_CONCENTRATION = 1e-8
GAS_CONSTANT = 8.314  # J/(mol·K)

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

# 拟合参数范围
DEFAULT_PARAM_RANGES = [
    (15331784, 100000000000),  # kinetic_a (1/s)
    (20000, 80000),  # kinetic_e (J/mol)
    (-500000, -20000)  # enthalpy_change (J/mol)
]


# ==================== 反应器核心类 ====================
class FlowReactor:
    """流动反应器ODE求解器 - 支持多组分、自定义计量比和反应级数"""

    def __init__(self, diameter, length, heat_trans_coef, cooling_temp, density, scp, 
                 reaction_temp, vol_rate, components, stoichiometry, reaction_orders):
        """初始化反应器参数"""
        # 基础参数转换为float
        self.diameter = float(diameter)
        self.length = float(length)
        self.heat_trans_coef = float(heat_trans_coef)
        self.cooling_temp = float(cooling_temp)
        self.density = float(density)
        self.scp = float(scp)
        self.reaction_temp = float(reaction_temp)
        self.vol_rate = float(vol_rate)

        # 反应参数（转为numpy数组提升计算效率）
        self.components = components
        self.num_components = len(components)
        self.stoichiometry = np.array(stoichiometry, dtype=np.float64)
        self.reaction_orders = np.array(reaction_orders, dtype=np.float64)

        # 拟合参数
        self.kinetic_a = None
        self.kinetic_e = None
        self.enthalpy_change = None

        # 几何衍生参数
        self.area = math.pi * (self.diameter / 2) ** 2
        self.volume = self.area * self.length
        
        # 预计算流速常数（避免重复计算）
        self._vol_rate_m3_s = self.vol_rate * 1e-6 / 60
        self._flow_velocity_const = 4 * self._vol_rate_m3_s / (math.pi * self.diameter ** 2)

    def solve_temp(self, x_output):
        """求解ODE：温度和浓度分布沿反应器长度的变化"""
        
        def reactor_ode(x, y):
            """微分方程组定义"""
            concs = y[:-1]
            T = y[-1]

            # 流速 (m/s)
            v = self._flow_velocity_const

            # 验证拟合参数
            if not all([self.kinetic_a, self.kinetic_e]):
                raise ValueError("拟合参数未初始化")

            # 反应速率常数（Arrhenius）
            k = self.kinetic_a * np.exp(-self.kinetic_e / (GAS_CONSTANT * T))

            # 反应速率 = k * ∏(Ci^ni)
            reaction_rate = k * np.prod(np.maximum(concs, 0) ** self.reaction_orders)
            reaction_rate = max(reaction_rate, 0)

            # dC/dx = -stoichiometry * r / v
            dCdx = -self.stoichiometry * reaction_rate / v

            # dT/dx = (heat_reaction - heat_cooling) / (ρ·cp·v)
            if self.enthalpy_change is None:
                raise ValueError("反应焓变未初始化")
            
            heat_reaction = -1000 * reaction_rate * self.enthalpy_change
            heat_cooling = 4 * self.heat_trans_coef * (T - (self.cooling_temp + 273.15)) / self.diameter
            dTdx = (heat_reaction - heat_cooling) / (self.density * self.scp * v)

            return np.append(dCdx, dTdx)

        # 初始条件
        y0 = np.array([comp["conc"] for comp in self.components] + [self.reaction_temp + 273.15])
        
        # 求解ODE (使用LSODA自适应步长)
        sol = solve_ivp(reactor_ode, [0, self.length], y0, method='LSODA', t_eval=x_output, dense_output=True)

        C_output = np.maximum(sol.y[:-1].T, MIN_CONCENTRATION)
        T_output = sol.y[-1]

        return sol.t, T_output, C_output

    def get_exit_concentration(self):
        """获取出口浓度"""
        if not all([self.kinetic_a, self.kinetic_e, self.enthalpy_change]):
            raise ValueError("拟合参数未初始化")
        _, _, C_exit = self.solve_temp(np.array([self.length]))
        return C_exit[0]


# ==================== 拟合目标函数 ====================
def objective(theta, x_data, temp_data, exit_conc_data, reactor):
    """优化目标函数：加权温度和浓度误差"""
    reactor.kinetic_a, reactor.kinetic_e, reactor.enthalpy_change = theta

    try:
        x_sim, T_sim, C_sim = reactor.solve_temp(x_data)
        if T_sim is None or C_sim is None:
            return np.inf

        epsilon = 1e-12

        # ========== 温度误差 ==========
        temp_data_K = np.array(temp_data) + 273.15
        T_sim_arr = np.array(T_sim)
        temp_relative_errors = np.abs((T_sim_arr - temp_data_K) / (temp_data_K + epsilon))
        temp_range = np.max(temp_data_K) - np.min(temp_data_K) + epsilon
        normalized_temp_error = np.mean(temp_relative_errors) / (temp_range / np.mean(temp_data_K) + epsilon)

        # ========== 浓度误差 ==========
        conc_error = 0.0
        if exit_conc_data is not None and len(exit_conc_data) > 0:
            exit_conc_sim = C_sim[-1]
            exit_conc_actual = np.array(exit_conc_data)
            reactant_indices = [i for i, s in enumerate(reactor.stoichiometry) if s < 0]
            conc_relative_errors = []
            for i in reactant_indices:
                if exit_conc_actual[i] > 0:
                    err = np.abs((exit_conc_sim[i] - exit_conc_actual[i]) / (exit_conc_actual[i] + epsilon))
                    conc_relative_errors.append(err)
            if conc_relative_errors:
                normalized_conc_error = np.mean(conc_relative_errors) / (np.mean(exit_conc_actual) + epsilon)
                conc_error = normalized_conc_error

        # ========== 总误差（加权组合） ==========
        total_error = 0.5 * normalized_temp_error + 0.5 * conc_error
        return total_error

    except Exception as e:
        logger.warning(f"目标函数计算异常: {str(e)}")
        return np.inf


# ==================== 工具函数 ====================
def validate_input(data):
    """验证必填字段完整性"""
    required_fields = [
        'diameter', 'length', 'heat_trans_coef', 'cooling_temp', 'density', 'scp',
        'reaction_temp', 'vol_rate', 'components', 'stoichiometry', 'reaction_orders',
        'x_data', 'temp_data'
    ]
    return all(field in data for field in required_fields)


def save_fit_data(x_sim, T_sim, C_sim, input_data, filename=None):
    """保存拟合结果到文本文件"""
    if not filename:
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"reactor_fit_{timestamp}.txt"
    file_path = DATA_DIR / filename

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

        # 参数拟合
        try:
            # 全局搜索
            de_result = differential_evolution(
                func=objective,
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
                workers=1
            )
            
            # 局部优化
            local_result = minimize(
                fun=objective,
                x0=de_result.x,
                args=(x_data_raw, temp_data, exit_conc_data, reactor),
                method='powell',
                options={'maxiter': MINIMIZE_MAXITER, 'ftol': 1e-6}
            )
            
            if local_result.fun == np.inf:
                return JsonResponse({'success': False, 'error': "拟合失败"}, status=500)
        except Exception as e:
            logger.error(f"拟合异常: {str(e)}")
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

        # 生成模拟数据
        x_sim = np.linspace(0, reactor.length, 1000)
        x_sim, T_sim, C_sim = reactor.solve_temp(x_sim)

        # 保存文件
        saved_filename, saved_path = save_fit_data(x_sim, T_sim, C_sim, input_data)

        # 组装结果
        result_data = {
            'pre_exponential_factor': f"{reactor.kinetic_a:.2e} 1/s",
            'activation_energy': f"{reactor.kinetic_e:.0f} J/mol",
            'enthalpy_change': f"{reactor.enthalpy_change:.0f} J/mol",
            'components': reactor.components,
            'stoichiometry': reactor.stoichiometry.tolist(),
            'reaction_orders': reactor.reaction_orders.tolist(),
            'exit_concentration': [f"{c:.6f} mol/L" for c in exit_conc],
            'conversion_rate': [f"{name}: {conv:.2f}%" for name, conv in conversion_rates],
            'saved_filename': saved_filename,
            'saved_path': saved_path,
            'input_data': input_data,
            'x_sim': x_sim.tolist(),
            'T_sim': T_sim.tolist(),
            'C_sim': C_sim.tolist(),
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
    """下载拟合结果文件"""
    file_path = DATA_DIR / filename
    if not file_path.exists():
        return HttpResponse("文件不存在", status=404)
    
    try:
        return FileResponse(open(file_path, 'rb'), as_attachment=True, filename=filename)
    except Exception as e:
        logger.error(f"下载失败: {str(e)}")
        return HttpResponse("下载失败", status=500)


def index(request):
    """渲染主页 - 加载 Vue SPA"""
    return render(request, 'spa.html')
