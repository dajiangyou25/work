import json
import math
import numpy as np
from scipy.optimize import differential_evolution, minimize
from scipy.integrate import solve_ivp
import logging
import os
from django.conf import settings
import datetime
from django.http import JsonResponse, HttpResponse
from django.views.decorators.csrf import csrf_exempt
from django.shortcuts import render
from .models import ReactorData

# 配置日志
logger = logging.getLogger(__name__)
# 确保数据目录存在
DATA_DIR = os.path.join(settings.BASE_DIR, 'data')
os.makedirs(DATA_DIR, exist_ok=True)


# 配置常量
HISTORY_LIMIT = 30
DE_MAXITER = 50
DE_POPSIZE = 10
DE_MUTATION = (0.5, 1)
DE_RECOMBINATION = 0.7
DE_TOL = 0.05
DE_SEED = 42
MINIMIZE_MAXITER = 1000
# 字段名-中文-单位映射

FIELD_LABELS = {
    'diameter': ('直径', '米 (m)'),
    'length': ('长度', '米 (m)'),
    'heat_trans_coef': ('传热系数', '瓦/(平方米·开尔文) (W/(m²·K))'),
    'cooling_temp': ('冷却温度', '摄氏度 (°C)'),
    'density': ('密度', '千克/立方米 (kg/m³)'),
    'scp': ('比热容', '焦/(千克·开尔文) (J/(kg·K))'),
    'conc1': ('入口浓度', '摩尔/升 (mol/L)'),
    'conc2': ('反应物2浓度', '摩尔/升 (mol/L)'),
    'conc_out': ('出口浓度', '摩尔/升 (mol/L)'),
    'reaction_temp': ('反应温度', '摄氏度 (°C)'),
    'vol_rate': ('体积流量', '毫升/分钟 (mL/min)'),
    'reaction_order': ('反应级数', '无单位'),
    'x_data': ('长度数据', '厘米 (cm)'),
    'temp_data': ('温度数据', '摄氏度 (°C)'),
}


class FlowReactor:
    """流动反应器核心计算类"""

    def __init__(self, diameter, length, heat_trans_coef, cooling_temp, density, scp, conc1, conc2, reaction_temp,
                 vol_rate, reaction_order):
        # 基础参数
        self.diameter = diameter  # 反应器直径 (m)
        self.length = length  # 反应器长度 (m)
        self.heat_trans_coef = heat_trans_coef  # 传热系数 (W/(m²·K))
        self.cooling_temp = cooling_temp  # 冷却温度 (°C)
        self.density = density  # 流体密度 (kg/m³)
        self.scp = scp  # 比热容 (J/(kg·K))
        self.conc1 = conc1  # 入口浓度 (mol/L)
        self.conc2 = conc2  # 反应物2浓度 (mol/L)
        self.reaction_temp = reaction_temp  # 初始反应温度 (°C)
        self.vol_rate = vol_rate  # 体积流量 (mL/min)
        self.reaction_order = reaction_order  # 总反应级数

        # 拟合参数（后续通过拟合赋值）
        self.kinetic_a = None  # 指前因子 (1/s)
        self.kinetic_e = None  # 活化能 (J/mol)
        self.enthalpy_change = None  # 反应焓变 (J/mol)
        self.order_distribution = None  # 组分反应级数分配 [n1, n2]

        # 反应器衍生参数
        self.area = math.pi * (diameter / 2) ** 2  # 横截面积 (m²)
        self.volume = self.area * length  # 体积 (m³)

        self.min_concentration = 0  # 仅保留浓度非负约束

    def solve_temp(self, x_output):
        """求解反应器温度和浓度分布 - 使用V1逻辑，强制按指定点输出"""

        def reactor_ode(x, y):
            C1, T = y  # C1: 浓度 (mol/L), T: 温度 (K)

            # 单位转换：体积流量 (mL/min) → (m³/s)
            vol_rate_m3_per_s = self.vol_rate * 1e-6 / 60
            # 流速计算 (m/s)
            v = 4 * vol_rate_m3_per_s / (math.pi * self.diameter ** 2)

            # 检查拟合参数是否已赋值
            if not all([self.kinetic_a, self.kinetic_e, self.order_distribution]):
                raise ValueError("拟合参数未初始化，请先执行拟合")

            # 1. 反应速率常数（阿伦尼乌斯方程）
            k = self.kinetic_a * math.exp(-self.kinetic_e / (8.314 * T))

            # 2. 反应物2浓度计算（假设1:1计量比）
            C2 = self.conc2 - (self.conc1 - C1)
            C2 = max(C2, self.min_concentration)  # 确保浓度非负

            # 3. 反应速率（基于组分级数分配）
            n1, n2 = self.order_distribution
            reaction_rate = k * (C1 ** n1) * (C2 ** n2)

            # 4. 浓度变化率 (dC1/dx)
            dC1dx = -reaction_rate / v

            # 5. 温度变化率 (dT/dx)
            if self.enthalpy_change is None:
                raise ValueError("反应焓变未初始化，请先执行拟合")
            # 反应热（J/(m³·s)）：-1000是L→m³的转换系数
            heat_reaction = -1000 * reaction_rate * self.enthalpy_change
            # 冷却热（J/(m³·s)）
            heat_cooling = 4 * self.heat_trans_coef * (T - (self.cooling_temp + 273.15)) / self.diameter

            dTdx = (heat_reaction - heat_cooling) / (self.density * self.scp * v)

            return [dC1dx, dTdx]

        # 初始条件：入口浓度 + 初始温度（转换为K）
        y0 = [self.conc1, self.reaction_temp + 273.15]
        # 改回V1逻辑：强制按指定的x_output点输出结果
        sol = solve_ivp(reactor_ode, [0, self.length], y0, method='LSODA', t_eval=x_output)

        # 确保浓度非负
        C_output = sol.y[0]
        C_output = np.maximum(C_output, self.min_concentration)

        return sol.t, sol.y[1], C_output  # 返回：位置(m)、温度(K)、浓度(mol/L)

    def get_exit_concentration(self):
        """计算出口浓度（反应器末端）"""
        if not all([self.kinetic_a, self.kinetic_e, self.enthalpy_change, self.order_distribution]):
            raise ValueError("请先完成参数拟合")
        x_exit = np.array([self.length])  # 仅计算末端点
        _, _, C1_exit = self.solve_temp(x_exit)
        return C1_exit[0]


def validate_input(data):
    """验证输入数据是否包含必填字段"""
    required_fields = [
        'diameter', 'length', 'heat_trans_coef', 'cooling_temp', 'density', 'scp',
        'conc1', 'conc2', 'reaction_temp', 'vol_rate', 'reaction_order',
        'x_data', 'temp_data'
    ]
    return all(field in data for field in required_fields)


def generate_order_distributions(total_order, num_components=2, num_points=10):
    """生成组分反应级数分配组合（总级数固定）"""
    distributions = []
    if num_components == 2:
        # 线性生成n1，n2 = 总级数 - n1（确保非负）
        n1_values = np.linspace(0, total_order, num_points)
        distributions = [[n1, total_order - n1] for n1 in n1_values if (total_order - n1) >= 0]
    return distributions


def objective(theta, x_data, temp_data, exit_conc_data, reactor):
    """拟合目标函数：平衡温度和浓度的拟合精度，采用归一化相对误差"""
    # 赋值拟合参数：theta = [kinetic_a, kinetic_e, enthalpy_change]
    reactor.kinetic_a, reactor.kinetic_e, reactor.enthalpy_change = theta

    try:
        # 求解温度和浓度分布
        x_sim, T_sim, C_sim = reactor.solve_temp(x_data)
        if T_sim is None or C_sim is None:
            return np.inf  # 计算失败则返回无穷大误差

        # 避免除以零的微小值
        epsilon = 1e-12

        # -------------------------- 温度误差计算 --------------------------
        temp_data_K = np.array(temp_data) + 273.15  # 实际温度（K）
        T_sim_arr = np.array(T_sim)  # 模拟温度（K）

        # 1. 计算每个点的相对误差
        temp_relative_errors = np.abs((T_sim_arr - temp_data_K) / (temp_data_K + epsilon))

        # 2. 温度误差归一化（除以温度范围，避免量级差异）
        temp_range = np.max(temp_data_K) - np.min(temp_data_K) + epsilon
        normalized_temp_error = np.mean(temp_relative_errors) / (temp_range / np.mean(temp_data_K) + epsilon)

        # -------------------------- 浓度误差计算 --------------------------
        conc_error = 0.0
        if exit_conc_data is not None and len(exit_conc_data) > 0:
            exit_conc_sim = C_sim[-1]  # 模拟出口浓度
            exit_conc_actual = exit_conc_data[0]  # 实际出口浓度

            # 1. 计算相对误差
            conc_relative_error = np.abs((exit_conc_sim - exit_conc_actual) / (exit_conc_actual + epsilon))

            # 2. 浓度误差归一化（除以入口浓度，标准化量级）
            normalized_conc_error = conc_relative_error / (reactor.conc1 + epsilon)

        # -------------------------- 总误差（平衡权重） --------------------------
        # 赋予温度和浓度相同权重（各占50%），确保两者拟合精度平衡
        total_error = 0.5 * normalized_temp_error + 0.5 * (normalized_conc_error if exit_conc_data else 0)
        return total_error

    except Exception as e:
        logger.warning(f"目标函数计算异常: {str(e)}")
        return np.inf


# 拟合参数范围（经验值，可根据实际场景调整）
DEFAULT_PARAM_RANGES = [
    (15331784, 100000000000),  # kinetic_a (1/s)
    (20000, 80000),  # kinetic_e (J/mol)
    (-500000, -20000)  # enthalpy_change (J/mol，放热为负)
]


def save_fit_data(x_sim, T_sim, C_sim, input_data, filename=None):
    """保存拟合结果到本地文件"""
    if not filename:
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"reactor_fit_{timestamp}.txt"
    file_path = os.path.join(DATA_DIR, filename)

    try:
        with open(file_path, 'w', encoding='utf-8') as f:
            # 写入输入参数
            f.write("=== 反应器输入参数 ===\n")
            for key, (cn_name, unit) in FIELD_LABELS.items():
                if key in input_data:
                    f.write(f"{cn_name} ({unit}): {input_data[key]}\n")
            # 写入拟合数据（温度转°C，长度转cm）
            f.write("\n=== 拟合结果数据 ===\n")
            f.write("长度(cm)\t温度(°C)\t浓度(mol/L)\n")
            for x, T, C in zip(x_sim, T_sim, C_sim):
                f.write(f"{x * 100:.4f}\t{T - 273.15:.4f}\t{C:.6f}\n")
        logger.info(f"拟合数据已保存至: {file_path}")
        return filename, file_path
    except Exception as e:
        logger.error(f"保存拟合数据失败: {str(e)}")
        return None, None


# -------------------------- 接口视图 --------------------------
@csrf_exempt
def analyze_reactor(request):
    """核心接口：参数拟合（POST）、历史记录查询（GET）"""
    if request.method == 'POST':
        # 1. 解析输入数据
        try:
            input_data = json.loads(request.body)
        except json.JSONDecodeError:
            return JsonResponse({'success': False, 'error': "无效的JSON格式，请检查输入"})

        # 2. 验证输入完整性
        if not validate_input(input_data):
            return JsonResponse({'success': False, 'error': "缺少必填参数，请检查「反应器参数」和「实验数据」"})

        # 3. 初始化反应器实例
        try:
            reactor = FlowReactor(
                diameter=float(input_data['diameter']),
                length=float(input_data['length']),
                heat_trans_coef=float(input_data['heat_trans_coef']),
                cooling_temp=float(input_data['cooling_temp']),
                density=float(input_data['density']),
                scp=float(input_data['scp']),
                conc1=float(input_data['conc1']),
                conc2=float(input_data['conc2']),
                reaction_temp=float(input_data['reaction_temp']),
                vol_rate=float(input_data['vol_rate']),
                reaction_order=float(input_data['reaction_order'])
            )
        except ValueError as e:
            return JsonResponse({'success': False, 'error': f"参数格式错误: {str(e)}"})

        # 4. 处理实验数据（过滤空值、单位转换）
        try:
            # 长度数据：cm → m，过滤空字符串
            x_data_raw = list(map(float, filter(None, input_data['x_data'].split())))
            x_data = np.array(x_data_raw) / 100
            # 温度数据：直接转换为数组，过滤空字符串
            temp_data = np.array(list(map(float, filter(None, input_data['temp_data'].split()))))
            # 验证数据长度一致性
            if len(x_data) != len(temp_data):
                return JsonResponse({'success': False,
                                     'error': f"实验数据长度不匹配：长度点({len(x_data)}个) vs 温度点({len(temp_data)}个)"})
            # 处理出口浓度（兼容数字/字符串类型）
            exit_conc_data = None
            conc_out_val = input_data.get('conc_out')  # 先获取值，避免重复调用

            # 1. 判断值是否有效（非None、非空字符串、数字合理）
            if conc_out_val is not None:
                # 2. 如果是字符串：先去空格，再判断是否非空
                if isinstance(conc_out_val, str):
                    conc_out_stripped = conc_out_val.strip()
                    if not conc_out_stripped:  # 空字符串（用户输入后删除）
                        conc_out_val = None
                    else:
                        conc_out_val = float(conc_out_stripped)  # 转为数字
                # 3. 如果是数字（int/float）：直接判断是否合理（浓度非负）
                if isinstance(conc_out_val, (int, float)) and conc_out_val >= 0:
                    exit_conc_data = np.array([float(conc_out_val)])
        except ValueError as e:
            return JsonResponse({'success': False, 'error': f"实验数据格式错误: {str(e)}（仅允许数字和空格）"})

        # 5. 生成反应级数分配组合
        order_distributions = generate_order_distributions(reactor.reaction_order, num_points=8)
        if not order_distributions:
            return JsonResponse({'success': False, 'error': "无法生成反应级数分配，请检查总反应级数是否合理"})

        # 6. 多组分配组合拟合，选择最优结果
        best_error = np.inf
        best_params = None
        best_distribution = None
        for dist in order_distributions:
            reactor.order_distribution = dist  # 设置当前级数分配
            try:
                # 6.1 差分进化全局搜索
                de_result = differential_evolution(
                    func=objective,
                    bounds=DEFAULT_PARAM_RANGES,
                    args=(x_data, temp_data, exit_conc_data, reactor),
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
                # 6.2 局部优化（细化结果）
                local_result = minimize(
                    fun=objective,
                    x0=de_result.x,
                    args=(x_data, temp_data, exit_conc_data, reactor),
                    method='powell',
                    bounds=DEFAULT_PARAM_RANGES,
                    options={'maxiter': MINIMIZE_MAXITER, 'ftol': 1e-6}
                )
                # 6.3 更新最优结果
                if local_result.fun < best_error:
                    best_error = local_result.fun
                    best_params = local_result.x
                    best_distribution = dist
            except Exception as e:
                logger.warning(f"级数分配 {dist} 拟合失败: {str(e)}，跳过该组合")
                continue

        # 7. 检查拟合是否成功
        if best_params is None:
            return JsonResponse({'success': False, 'error': "所有级数分配组合拟合失败，请调整输入参数（如传热系数、流量）"})

        # 8. 计算最终结果 - 使用V1逻辑生成1000个点的模拟数据
        reactor.kinetic_a = best_params[0]
        reactor.kinetic_e = best_params[1]
        reactor.enthalpy_change = best_params[2]
        reactor.order_distribution = best_distribution
        # 出口浓度和转化率
        exit_conc = reactor.get_exit_concentration()
        conversion_rate = (reactor.conc1 - exit_conc) / reactor.conc1 * 100
        # 改回V1逻辑：生成1000个均匀分布的长度点用于绘图
        x_sim = np.linspace(0, reactor.length, 1000)
        x_sim, T_sim, C_sim = reactor.solve_temp(x_sim)
        # 保存本地文件
        saved_filename, saved_path = save_fit_data(x_sim, T_sim, C_sim, input_data)

        # 9. 组装返回结果
        result_data = {
            'pre_exponential_factor': f"{reactor.kinetic_a:.2e} 1/s",
            'activation_energy': f"{reactor.kinetic_e:.0f} J/mol",
            'enthalpy_change': f"{reactor.enthalpy_change:.0f} J/mol",
            'reaction_order': f"{reactor.reaction_order:.2f}",
            'component_orders': f"组分1: {best_distribution[0]:.2f}, 组分2: {best_distribution[1]:.2f}",
            'exit_concentration': f"{exit_conc:.6f} mol/L",
            'conversion_rate': f"{conversion_rate:.2f}%",
            'saved_filename': saved_filename,
            'saved_path': saved_path,
            'input_data': input_data,
            'x_sim': x_sim.tolist(),  # 长度 (m)
            'T_sim': T_sim.tolist(),  # 温度 (K)
            'C_sim': C_sim.tolist(),  # 浓度 (mol/L)
            'best_distribution': best_distribution
        }

        # 10. 保存到数据库（历史记录）
        ReactorData.objects.create(input_data=input_data, result_data=result_data)

        # 11. 返回成功响应
        return JsonResponse({
            'success': True,
            'result': result_data,
            'message': "参数拟合成功",
            'final_progress': 100
        })

    elif request.method == 'GET':
        # 查询历史记录（最多HISTORY_LIMIT条）
        try:
            history_records = ReactorData.objects.all().order_by('-timestamp')[:HISTORY_LIMIT]
            history_list = []
            for record in history_records:
                history_list.append({
                    'id': str(record.id),  # UUID转字符串，避免JSON序列化错误
                    'timestamp': record.timestamp.strftime("%Y-%m-%d %H:%M:%S"),
                    'input_data': record.input_data,
                    'result_data': record.result_data,
                    # 简化显示：只保留关键信息
                    'brief': f"转化率: {record.result_data.get('conversion_rate', 'N/A')} | {record.timestamp.strftime('%m-%d %H:%M')}"
                })
            return JsonResponse({
                'success': True,
                'history': history_list,
                'count': len(history_list)
            })
        except Exception as e:
            logger.error(f"查询历史记录失败: {str(e)}")
            return JsonResponse({'success': False, 'error': "获取历史记录失败，请刷新页面重试"})

    else:
        return JsonResponse({'success': False, 'error': "仅支持POST（拟合）和GET（历史记录）请求"})


@csrf_exempt
def delete_history(request, record_id):
    """删除单条历史记录"""
    if request.method == 'POST':
        try:
            ReactorData.objects.filter(id=record_id).delete()
            return JsonResponse({'success': True, 'message': "历史记录已删除"})
        except Exception as e:
            logger.error(f"删除记录 {record_id} 失败: {str(e)}")
            return JsonResponse({'success': False, 'error': "删除失败，请重试"})
    return JsonResponse({'success': False, 'error': "仅支持POST请求"})


@csrf_exempt
def clear_history(request):
    """清空所有历史记录"""
    if request.method == 'POST':
        try:
            ReactorData.objects.all().delete()
            return JsonResponse({'success': True, 'message': "所有历史记录已清空"})
        except Exception as e:
            logger.error(f"清空历史记录失败: {str(e)}")
            return JsonResponse({'success': False, 'error': "清空失败，请重试"})
    return JsonResponse({'success': False, 'error': "仅支持POST请求"})


@csrf_exempt
def download_data(request, filename):
    """下载拟合结果文件"""
    file_path = os.path.join(DATA_DIR, filename)
    if not os.path.exists(file_path):
        return HttpResponse("文件不存在", status=404)
    # 读取文件并返回下载响应
    with open(file_path, 'rb') as f:
        response = HttpResponse(f.read(), content_type='text/plain')
        response['Content-Disposition'] = f'attachment; filename="{filename}"'
        return response


def index(request):
    """渲染前端主页"""
    # 准备表单默认数据
    default_data = {
        'diameter': '0.0019',
        'length': '3.28',
        'heat_trans_coef': '100',
        'cooling_temp': '-15',
        'density': '1000',
        'scp': '4200',
        'conc1': '0.6',
        'conc2': '1.0',
        'reaction_temp': '-15',
        'vol_rate': '10',
        'reaction_order': '2',
        'x_data': '0 7 14 21 28 40 52 76 98 120 142 164 246 328',
        'temp_data': '-14.5 -12.8 -14.4 -14.7 -14.9 -14.9 -14.9 -15 -14.8 -14.9 -14.8 -14.8 -14.9 -14.9',
    }
    # 组装表单字段（含中文标签和单位）
    form_fields = []
    for field_name, (cn_label, unit) in FIELD_LABELS.items():
        form_fields.append({
            'name': field_name,
            'label': cn_label,
            'unit': unit,
            'default': default_data.get(field_name, '')
        })
    return render(request, 'index.html', {'form_fields': form_fields})
