import json
import math
import numpy as np
from scipy.optimize import differential_evolution, minimize
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt
import logging
import os
from django.conf import settings
import datetime
from django.http import JsonResponse, HttpResponse
from django.views.decorators.csrf import csrf_exempt
from django.db import models
import uuid
from .models import ReactorData
from django.shortcuts import render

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

# 定义字段名到中文描述及单位的映射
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

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei']  # 使用黑体字体
plt.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题


class FlowReactor:
    def __init__(self, diameter, length, heat_trans_coef, cooling_temp, density, scp, conc1, conc2, reaction_temp,
                 vol_rate, reaction_order):
        self.diameter = diameter
        self.length = length
        self.heat_trans_coef = heat_trans_coef
        self.cooling_temp = cooling_temp  # 存储为°C，计算时转换为K
        self.density = density
        self.scp = scp
        self.conc1 = conc1  # 入口浓度 (mol/L)
        self.conc2 = conc2
        self.reaction_temp = reaction_temp  # 存储为°C，计算时转换为K
        self.vol_rate = vol_rate  # 存储为mL/min
        self.reaction_order = reaction_order  # 总反应级数
        # 初始化拟合参数（包含反应焓）
        self.kinetic_a = None
        self.kinetic_e = None
        self.enthalpy_change = None  # 反应焓（拟合值）
        # 组分反应级数分配
        self.order_distribution = None  # 组分反应级数分配列表 [n1, n2]
        # 反应器参数
        self.area = math.pi * (diameter / 2) ** 2  # 横截面积 (m²)
        self.volume = self.area * length  # 体积 (m³)

        # 添加约束参数
        self.max_dT_dx = 1000  # 最大允许温度梯度 (K/m)
        self.min_concentration = 0  # 最小允许浓度 (mol/L)

    def solve_temp(self, x_output):
        def reactor_ode(x, y):
            C1, T = y  # T的单位为K

            # 流量单位转换：mL/min -> m³/s
            vol_rate_m3_per_s = self.vol_rate * 1e-6 / 60
            # 流速计算 (m/s)
            v = 4 * vol_rate_m3_per_s / (math.pi * self.diameter ** 2)

            if self.kinetic_a is None or self.kinetic_e is None or self.order_distribution is None:
                raise ValueError("拟合参数未设置")

            # 反应速率常数
            k = self.kinetic_a * math.exp(-self.kinetic_e / (8.314 * T))

            # 计算反应物2浓度（假设化学计量比为1:1）
            C2 = self.conc2 - (self.conc1 - C1)
            C2 = max(C2, self.min_concentration)  # 确保浓度非负

            # 反应速率计算 - 多个组分浓度的次方乘积
            n1, n2 = self.order_distribution
            reaction_rate = k * (C1 ** n1) * (C2 ** n2)  # mol/(m³·s)

            # 浓度变化率
            dC1dx = -reaction_rate / v

            # 热量计算
            if self.enthalpy_change is None:
                raise ValueError("拟合参数未设置")
            heat_reaction = -1000 * reaction_rate * self.enthalpy_change  # 反应热 (J/(m³·s))
            heat_cooling = 4 * self.heat_trans_coef * (T - (self.cooling_temp + 273.15)) / self.diameter  # 冷却热

            # 温度变化率 (K/m) - 添加温度梯度约束
            dTdx = (heat_reaction - heat_cooling) / (self.density * self.scp * v)

            return [dC1dx, dTdx]

        # 初始条件：入口浓度 (mol/L) 和初始温度 (K)
        y0 = [self.conc1, self.reaction_temp + 273.15]
        sol = solve_ivp(reactor_ode, [0, self.length], y0, t_eval=x_output, method='LSODA')

        # 确保最终结果浓度非负
        C_output = sol.y[0]
        C_output = np.maximum(C_output, self.min_concentration)

        # 返回：位置、温度(K)、浓度(mol/L)
        return sol.t, sol.y[1], C_output

    def get_exit_concentration(self):
        """计算出口浓度（用于展示）"""
        if self.kinetic_a is None or self.kinetic_e is None or self.enthalpy_change is None or self.order_distribution is None:
            raise ValueError("需先完成拟合")
        # 仅计算出口处的浓度
        x_exit = np.array([self.length])
        _, _, C1_exit = self.solve_temp(x_exit)
        return C1_exit[0]  # 返回出口浓度 (mol/L)


def validate_input(data):
    """
    仅检查必填字段是否存在，不做任何数值/格式限制
    """
    required_fields = [
        'diameter', 'length', 'heat_trans_coef', 'cooling_temp', 'density', 'scp',
        'conc1', 'conc2', 'reaction_temp', 'vol_rate', 'reaction_order',
        'x_data', 'temp_data'
    ]
    for field in required_fields:
        if field not in data:
            return False
    return True


def generate_order_distributions(total_order, num_components=2, num_points=10):
    """
    生成总反应级数为total_order的所有可能分配组合
    返回一个列表，包含所有可能的分配组合 [n1, n2, ...]
    """
    distributions = []

    # 对于两种组分的情况，我们可以使用线性分配
    if num_components == 2:
        # 生成n1的值，n2 = total_order - n1
        n1_values = np.linspace(0, total_order, num_points)
        for n1 in n1_values:
            n2 = total_order - n1
            if n2 >= 0:  # 确保n2非负
                distributions.append([n1, n2])
    else:
        # 对于更多组分的情况，使用更复杂的分配方法
        # 这里简化处理，仅考虑两种组分
        pass

    return distributions


def objective(theta, x_data, temp_data, exit_conc_data, reactor):
    """目标函数：拟合三个参数（包含反应焓），同时考虑温度和浓度（自适应权重）"""
    reactor.kinetic_a = theta[0]
    reactor.kinetic_e = theta[1]
    reactor.enthalpy_change = theta[2]  # 反应焓为拟合值

    try:
        _, T_sim, C_sim = reactor.solve_temp(x_data)
        if T_sim is None or C_sim is None:
            return np.inf

        # -------------------------- 1. 基础误差计算 --------------------------
        # 温度误差：实验温度转K，计算平方和（原始误差）
        temp_data_K = np.array(temp_data) + 273.15  # 实验温度：°C → K
        temp_error_raw = np.sum((T_sim - temp_data_K) ** 2)  # 温度误差（单位：K²）

        # 浓度误差：仅用出口浓度（原始误差）
        exit_conc_sim = C_sim[-1]  # 模拟出口浓度
        conc_error_raw = 0
        if exit_conc_data is not None and len(exit_conc_data) > 0:
            conc_error_raw = np.sum((exit_conc_sim - exit_conc_data[0]) ** 2)  # 浓度误差（单位：(mol/L)²）

        # -------------------------- 2. 自适应权重计算 --------------------------
        # 2.1 计算误差的“参考量级”（避免除以0，加微小值1e-12）
        # 温度参考量级：用实验温度数据的方差（反映温度数据的波动范围）
        temp_ref_scale = np.var(temp_data_K) + 1e-12
        # 浓度参考量级：用入口浓度的平方（反映浓度数据的量级范围）
        conc_ref_scale = (reactor.conc1) ** 2 + 1e-12

        # 2.2 计算平衡权重：让两类误差的“单位贡献”一致
        # 权重逻辑：参考量级的比值 → 量级大的误差对应小权重，量级小的误差对应大权重
        if conc_error_raw > 0:  # 仅当有浓度数据时才计算权重（无浓度数据则只拟合温度）
            weight_temp = 1.0  # 温度误差权重基准（设为1）
            weight_conc = temp_ref_scale / conc_ref_scale  # 浓度误差权重（自适应调整）
        else:
            weight_temp = 1.0
            weight_conc = 0.0  # 无浓度数据时，浓度权重为0

        # -------------------------- 3. 加权总误差 --------------------------
        # 加权后两类误差的量级趋于平衡，确保拟合同时兼顾温度和浓度
        total_error = (weight_temp * temp_error_raw) + (weight_conc * conc_error_raw)

        return total_error

    except Exception as e:
        logger.warning(f"目标函数计算错误: {str(e)}")
        return np.inf

# 参数范围：三个参数（包含反应焓）
DEFAULT_PARAM_RANGES = [
    # (3.42e+14),  # kinetic_a
    # (81072),  # kinetic_e (J/mol)
    # (-216749)  # enthalpy_change (J/mol，拟合值)

    (1e+10, 1e+15),  # kinetic_a
    (10000, 100000),  # kinetic_e (J/mol)
    (-500000, -20000)  # enthalpy_change (J/mol，拟合值)
]


def save_fit_data(x_sim, T_sim, C_sim, input_data, filename=None):
    if not filename:
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"fit_data_{timestamp}.txt"
    file_path = os.path.join(DATA_DIR, filename)
    try:
        with open(file_path, 'w', encoding='utf-8') as f:
            f.write("反应器参数:\n")
            for key, value in input_data.items():
                f.write(f"{key}: {value}\n")
            f.write("\n长度(m),温度(°C),浓度(mol/L)\n")
            for x, T, C in zip(x_sim, T_sim, C_sim):
                f.write(f"{x:.6f},{T - 273.15:.6f},{C:.6f}\n")  # 温度转换为°C
        logger.info(f"拟合数据已保存到: {file_path}")
        return filename, file_path
    except Exception as e:
        logger.error(f"保存数据失败: {str(e)}")
        return None, None


# 数据库模型 - 存储历史记录（已在models.py中定义，此处仅引用）


@csrf_exempt
def analyze_reactor(request):
    """分析反应器数据并进行参数拟合"""
    if request.method == 'POST':
        try:
            input_data = json.loads(request.body)

            # 验证输入格式
            if not validate_input(input_data):
                return JsonResponse({
                    'success': False,
                    'error': "输入数据格式错误，请检查长度和温度数据"
                })

            # 解析参数
            reactor = FlowReactor(
                diameter=float(input_data.get('diameter')),
                length=float(input_data.get('length')),
                heat_trans_coef=float(input_data.get('heat_trans_coef')),
                cooling_temp=float(input_data.get('cooling_temp')),
                density=float(input_data.get('density')),
                scp=float(input_data.get('scp')),
                conc1=float(input_data.get('conc1')),
                conc2=float(input_data.get('conc2')),
                reaction_temp=float(input_data.get('reaction_temp')),
                vol_rate=float(input_data.get('vol_rate')),
                reaction_order=float(input_data.get('reaction_order'))
            )

            # 处理实验数据（后端过滤空值，避免空字符串转0）
            x_data_raw = list(map(float, filter(None, input_data['x_data'].split())))
            temp_data_raw = list(map(float, filter(None, input_data['temp_data'].split())))
            x_data = np.array(x_data_raw) / 100  # cm转m
            temp_data = np.array(temp_data_raw)

            # 验证数据长度一致性（过滤后）
            if len(x_data) != len(temp_data):
                return JsonResponse({
                    'success': False,
                    'error': "长度数据和温度数据点数不一致（已过滤空值）"
                })

            # 出口浓度（可选）
            exit_conc_data = None
            if input_data.get('conc_out'):
                try:
                    exit_conc_data = np.array([float(input_data['conc_out'])])
                except ValueError:
                    exit_conc_data = None

            # 生成反应级数分配
            order_distributions = generate_order_distributions(
                reactor.reaction_order, num_points=8
            )
            if not order_distributions:
                return JsonResponse({'success': False, 'error': "无法生成反应级数分配"})

            # 拟合参数
            best_error = np.inf
            best_params = None
            best_distribution = None

            # 对每一种分配进行拟合
            for distribution in order_distributions:
                reactor.order_distribution = distribution  # 设置反应级数分配

                try:
                    # 差分进化拟合
                    de_result = differential_evolution(
                        objective,
                        DEFAULT_PARAM_RANGES,  # [kinetic_a, kinetic_e, enthalpy_change]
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

                    # 局部优化
                    local_result = minimize(
                        objective,
                        de_result.x,
                        args=(x_data, temp_data, exit_conc_data, reactor),
                        method='L-BFGS-B',
                        bounds=DEFAULT_PARAM_RANGES,
                        options={'maxiter': MINIMIZE_MAXITER, 'ftol': 1e-6}
                    )

                    if local_result.fun < best_error:
                        best_error = local_result.fun
                        best_params = local_result.x
                        best_distribution = distribution

                except Exception as e:
                    logger.warning(f"拟合分配 {distribution} 失败: {e}")
                    continue

            if best_params is None:
                return JsonResponse({
                    'success': False,
                    'error': "所有参数组合拟合失败，尝试调整输入参数"
                })

            # 生成结果
            reactor.kinetic_a = best_params[0]
            reactor.kinetic_e = best_params[1]
            reactor.enthalpy_change = best_params[2]
            reactor.order_distribution = best_distribution

            # 计算关键结果
            exit_concentration = reactor.get_exit_concentration()
            conversion_rate = (reactor.conc1 - exit_concentration) / reactor.conc1 * 100

            # 生成模拟数据（用于绘图）
            x_sim = np.linspace(0, reactor.length, 1000)
            _, T_sim, C_sim = reactor.solve_temp(x_sim)

            # 保存数据
            saved_filename, file_path = save_fit_data(x_sim, T_sim, C_sim, input_data)

            # 准备返回结果
            result = {
                'pre_exponential_factor': f"{reactor.kinetic_a:.2e} 1/s",
                'activation_energy': f"{reactor.kinetic_e:.0f} J/mol",
                'enthalpy_change': f"{reactor.enthalpy_change:.0f} J/mol",
                'reaction_order': f"{reactor.reaction_order:.2f}",
                'component_orders': f"组分1: {best_distribution[0]:.2f}, 组分2: {best_distribution[1]:.2f}",
                'exit_concentration': f"{exit_concentration:.6f} mol/L",
                'conversion_rate': f"{conversion_rate:.2f}%",
                'saved_filename': saved_filename,
                'file_path': file_path,
                'input_data': input_data,
                'x_sim': x_sim.tolist(),
                'T_sim': T_sim.tolist(),  # 返回K单位，前端转换为°C
                'C_sim': C_sim.tolist(),
                'best_distribution': best_distribution,
            }

            # 保存历史记录到数据库
            ReactorData.objects.create(
                input_data=input_data,
                result_data=result
            )

            return JsonResponse({
                'success': True,
                'result': result,
                'message': "参数拟合成功",
                'final_progress': 100  # 添加最终进度
            })

        except json.JSONDecodeError:
            return JsonResponse({'success': False, 'error': "无效的JSON格式"})
        except Exception as e:
            logger.error(f"分析错误: {e}", exc_info=True)
            return JsonResponse({'success': False, 'error': f"计算错误: {str(e)}"})

    elif request.method == 'GET':
        # 获取历史记录
        history_entries = []
        try:
            history_records = ReactorData.objects.order_by('-timestamp')[:HISTORY_LIMIT]
            for record in history_records:
                history_entries.append({
                    'id': str(record.id),
                    'input_data': record.input_data,
                    'result_data': record.result_data,
                    'timestamp': record.timestamp.strftime("%Y-%m-%d %H:%M:%S")
                })
        except Exception as e:
            logger.error(f"获取历史记录失败: {e}")

        return JsonResponse({
            'success': True,
            'history': history_entries
        })

    else:
        return JsonResponse({'success': False, 'error': "仅支持GET和POST请求"})


@csrf_exempt
def delete_history(request, record_id):
    """删除指定历史记录"""
    if request.method == 'POST':
        try:
            ReactorData.objects.filter(id=record_id).delete()
            return JsonResponse({'success': True})
        except Exception as e:
            logger.error(f"删除历史记录失败: {e}")
    return JsonResponse({'success': False})


@csrf_exempt
def clear_history(request):
    """清空所有历史记录"""
    if request.method == 'POST':
        try:
            ReactorData.objects.all().delete()
            return JsonResponse({'success': True})
        except Exception as e:
            logger.error(f"清空历史记录失败: {e}")
    return JsonResponse({'success': False})


def get_history_record(request, record_id):
    """获取指定历史记录详情"""
    if request.method == 'GET':
        try:
            record = ReactorData.objects.get(id=record_id)
            return JsonResponse({
                'success': True,
                'result': record.result_data
            })
        except ReactorData.DoesNotExist:
            return JsonResponse({'success': False, 'error': "记录不存在"})
        except Exception as e:
            logger.error(f"获取历史记录失败: {e}")
            return JsonResponse({'success': False, 'error': "获取记录失败"})
    return JsonResponse({'success': False, 'error': "仅支持GET请求"})


@csrf_exempt
def download_data(request, filename):
    """下载拟合数据文件"""
    file_path = os.path.join(DATA_DIR, filename)
    if os.path.exists(file_path):
        with open(file_path, 'rb') as f:
            response = HttpResponse(f.read(), content_type='text/plain')
            response['Content-Disposition'] = f'attachment; filename={filename}'
            return response
    return HttpResponse("文件不存在", status=404)


def index(request):
    """渲染主页面"""
    # 准备表单字段
    form_fields = []
    default_data = {
        'diameter': '0.0019',
        'length': '3.28',
        'heat_trans_coef': '445',
        'cooling_temp': '0',
        'density': '998',
        'scp': '1670',
        'conc1': '0.59',
        'conc2': '0.36',
        'reaction_temp': '0',
        'vol_rate': '5',
        'reaction_order': '2',
        'x_data': '0	7	14	21	28	40	52	64	76	98	120	142	164	246	328',
        'temp_data': '6.719	15.26360002	18.51780003	6.5754	3.4266	0.9002	0.0768	0.2506	0.0724	0.2284	0.1464	0.2772	0.1996	0.2	0.0256',
    }

    for field_name, (label, unit) in FIELD_LABELS.items():
        form_fields.append({
            'name': field_name,
            'label': label,
            'unit': unit,
            'value': default_data.get(field_name, '')
        })

    return render(request, 'index.html', {
        'form_fields': form_fields,
    })