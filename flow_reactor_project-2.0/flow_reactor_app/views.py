# -*- coding: utf-8 -*-
import math
import numpy as np
from scipy.optimize import differential_evolution, minimize
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt
from matplotlib.backends.backend_agg import FigureCanvasAgg as FigureCanvas
from matplotlib.figure import Figure
import io
import base64
from django.shortcuts import render
from django.http import HttpResponseServerError, HttpResponse
import multiprocessing
import pickle  # 增加序列化支持

# 配置常量
HISTORY_LIMIT = 30
DE_MAXITER = 50  # 降低迭代次数，减少计算量
DE_POPSIZE = 5
DE_MUTATION = (0.5, 1)
DE_RECOMBINATION = 0.7
DE_TOL = 0.1
DE_SEED = 42
MINIMIZE_MAXITER = 1000
NUM_SPLITS = 10 # 降低子范围数量，避免进程池过载


# 定义字段名到中文描述及单位的映射
FIELD_LABELS = {
    'diameter': ('直径', '米 (m)'),
    'length': ('长度', '米 (m)'),
    'heat_trans_coef': ('传热系数', '瓦/(平方米·开尔文) (W/(m²·K))'),
    'cooling_temp': ('冷却温度', '摄氏度 (°C)'),
    'density': ('密度', '千克/立方米 (kg/m³)'),
    'scp': ('比热容', '焦/(千克·开尔文) (J/(kg·K))'),
    'conc1': ('浓度 1', '摩尔/升 (mol/L)'),
    'conc2': ('浓度 2', '摩尔/升 (mol/L)'),
    'reaction_temp': ('反应温度', '摄氏度 (°C)'),
    'vol_rate': ('体积流量', '毫升/分钟 (mL/min)'),
    'reaction_order': ('反应级数', '无单位'),
    'x_data': ('长度数据', '厘米 (cm)'),
    'temp_data': ('温度数据', '摄氏度 (°C)')
}

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']  # 增加备用字体
plt.rcParams['axes.unicode_minus'] = False


class FlowReactor:
    def __init__(self, diameter, length, heat_trans_coef, cooling_temp, density, scp, conc1, conc2, reaction_temp,
                 vol_rate, reaction_order):
        self.diameter = diameter
        self.length = length
        self.heat_trans_coef = heat_trans_coef
        self.cooling_temp = cooling_temp
        self.density = density
        self.scp = scp
        self.conc1 = conc1
        self.conc2 = conc2
        self.reaction_temp = reaction_temp
        self.vol_rate = vol_rate
        self.reaction_order = reaction_order
        # 初始化拟合参数
        self.kinetic_a = None
        self.kinetic_e = None
        self.enthalpy_change = None

    def solve_temp(self, x_output):
        def reactor_ode(x, y):
            C1, T = y
            vol_rate_m3_per_s = self.vol_rate * 1e-6 / 60
            v = 4 * vol_rate_m3_per_s / (math.pi * self.diameter ** 2)
            if self.kinetic_a is None or self.kinetic_e is None:
                raise ValueError("拟合参数未设置")
            k = self.kinetic_a * math.exp(-self.kinetic_e / (8.314 * T))

            if self.reaction_order == 0:
                reaction_rate = k
            elif self.reaction_order == 1:
                reaction_rate = k * C1
            elif self.reaction_order == 2:
                reaction_rate = k * C1 * (self.conc2 - (self.conc1 - C1))
            else:
                raise ValueError("不支持的反应级数")

            dC1dx = -reaction_rate / v
            if self.enthalpy_change is None:
                raise ValueError("拟合参数未设置")
            heat_reaction = -1000 * reaction_rate * self.enthalpy_change
            heat_cooling = 4 * self.heat_trans_coef * (T - self.cooling_temp) / self.diameter
            dTdx = (heat_reaction - heat_cooling) / (self.density * self.scp * v)
            return [dC1dx, dTdx]

        y0 = [self.conc1, self.reaction_temp]
        try:
            sol = solve_ivp(reactor_ode, [0, self.length], y0, t_eval=x_output, method='LSODA')
            return sol.t, sol.y[1]
        except Exception as e:
            print(f"ODE求解失败: {e}")
            return None, None


# 独立的目标函数（避免进程池序列化问题）
def objective_func(theta, reactor_params, x_data, temp_data):
    """
    独立的目标函数，参数全部通过传值传递（避免依赖类实例）
    """
    # 重建反应器实例
    reactor = FlowReactor(
        diameter=reactor_params['diameter'],
        length=reactor_params['length'],
        heat_trans_coef=reactor_params['heat_trans_coef'],
        cooling_temp=reactor_params['cooling_temp'],
        density=reactor_params['density'],
        scp=reactor_params['scp'],
        conc1=reactor_params['conc1'],
        conc2=reactor_params['conc2'],
        reaction_temp=reactor_params['reaction_temp'],
        vol_rate=reactor_params['vol_rate'],
        reaction_order=reactor_params['reaction_order']
    )
    reactor.kinetic_a = theta[0]
    reactor.kinetic_e = theta[1]
    reactor.enthalpy_change = theta[2]
    _, T_sim = reactor.solve_temp(x_data)
    if T_sim is None or len(T_sim) != len(temp_data):
        return np.inf
    return np.sum((T_sim - temp_data) ** 2)


def validate_input(data):
    """验证输入数据"""
    required_fields = [
        'diameter', 'length', 'heat_trans_coef', 'cooling_temp', 'density', 'scp',
        'conc1', 'conc2', 'reaction_temp', 'vol_rate', 'reaction_order',
        'x_data', 'temp_data'
    ]
    for field in required_fields:
        if field not in data or not data[field].strip():
            return False
    return True


# 重设默认参数范围
DEFAULT_PARAM_RANGES = {
    'kinetic_a': (1000000, 100000000000000),
    'kinetic_e': (1000, 200000),
    'enthalpy_change': (-500000, -10000)
}


# 划分参数范围（减少数量）
def split_ranges(param_ranges, num_splits=NUM_SPLITS):
    sub_ranges = []
    # 只对活化能划分子范围（减少组合数）
    kinetic_e_min, kinetic_e_max = param_ranges['kinetic_e']
    kinetic_e_steps = np.linspace(kinetic_e_min, kinetic_e_max, num_splits + 1)

    for i in range(num_splits):
        ke_range = (kinetic_e_steps[i], kinetic_e_steps[i + 1])
        sub_ranges.append([
            param_ranges['kinetic_a'],
            ke_range,
            param_ranges['enthalpy_change']
        ])
    return sub_ranges


# 单进程拟合函数（替代并行，避免进程池问题）
def fit_in_sub_ranges(sub_ranges, x_data, temp_data, reactor_params):
    best_result = None
    best_score = np.inf
    best_range = None

    for sub_range in sub_ranges:
        try:
            de_result = differential_evolution(
                objective_func,
                sub_range,
                args=(reactor_params, x_data, temp_data),
                strategy='best1bin',
                maxiter=DE_MAXITER,
                popsize=DE_POPSIZE,
                mutation=DE_MUTATION,
                recombination=DE_RECOMBINATION,
                tol=DE_TOL,
                seed=DE_SEED,
                updating='immediate',
                workers=1  # 禁用内置并行
            )
            if de_result.fun < best_score:
                best_score = de_result.fun
                best_result = de_result
                best_range = sub_range
        except Exception as e:
            print(f"子范围拟合失败: {e}")
            continue

    return best_result, best_range


def index(request):
    default_data = {
        'diameter': '0.0016',
        'length': '4.66',
        'heat_trans_coef': '400',
        'cooling_temp': '21',
        'density': '909',
        'scp': '3500',
        'conc1': '2',
        'conc2': '2',
        'reaction_temp': '20',
        'vol_rate': '20',
        'reaction_order': '2',
        'x_data': '1 14 28 42 56 70 84 106 128 150 172 194 216 258 300 342 404 466',
        'temp_data': '27.1 38.099998 36.200001 32.100002 29.4 27.300001 25.599998 23.699999 23 22.300001 21.9 21.700001 21.5 21.200001 21.1 21.1 21 21.299999',
    }

    input_history = request.session.get('input_history', [])
    result = None
    plot_url = None
    input_data = default_data.copy()
    error_message = None
    x_sim = None
    T_sim = None
    integral_value = None
    specific_heat_release = None
    selected_sub_range = None

    if request.method == 'POST':
        current_input = {
            key: request.POST.get(key, '').strip()
            for key in default_data.keys()
        }
        if not validate_input(current_input):
            error_message = "输入数据无效，请检查所有字段是否填写。"
        else:
            try:
                # 转换输入数据类型
                diameter = float(current_input['diameter'])
                length = float(current_input['length'])
                heat_trans_coef = float(current_input['heat_trans_coef'])
                cooling_temp = float(current_input['cooling_temp']) + 273.15
                density = float(current_input['density'])
                scp = float(current_input['scp'])
                conc1 = float(current_input['conc1'])
                conc2 = float(current_input['conc2'])
                reaction_temp = float(current_input['reaction_temp']) + 273.15
                vol_rate = float(current_input['vol_rate'])
                reaction_order = int(current_input['reaction_order'])

                x_data_raw = list(map(float, current_input['x_data'].split()))
                temp_data_raw = list(map(float, current_input['temp_data'].split()))

                if len(x_data_raw) != len(temp_data_raw):
                    error_message = "长度数据和温度数据数量不匹配！"
                    return render(request, 'index.html', locals())

                x_data = np.array(x_data_raw) / 100  # 转换为米
                temp_data = np.array(temp_data_raw) + 273.15  # 转换为开尔文

                # 构建反应器参数字典（用于传递给目标函数）
                reactor_params = {
                    'diameter': diameter,
                    'length': length,
                    'heat_trans_coef': heat_trans_coef,
                    'cooling_temp': cooling_temp,
                    'density': density,
                    'scp': scp,
                    'conc1': conc1,
                    'conc2': conc2,
                    'reaction_temp': reaction_temp,
                    'vol_rate': vol_rate,
                    'reaction_order': reaction_order
                }

                # 划分参数范围
                sub_ranges = split_ranges(DEFAULT_PARAM_RANGES)

                # 拟合参数
                best_result, best_range = fit_in_sub_ranges(sub_ranges, x_data, temp_data, reactor_params)

                if best_result is None:
                    error_message = "参数拟合失败，请检查输入数据！"
                    return render(request, 'index.html', locals())

                # 局部优化
                local_result = minimize(
                    objective_func,
                    best_result.x,
                    args=(reactor_params, x_data, temp_data),
                    method='powell',
                    bounds=best_range,
                    options={'maxiter': MINIMIZE_MAXITER}
                )

                # 构建反应器实例
                reactor = FlowReactor(**reactor_params)
                reactor.kinetic_a = local_result.x[0]
                reactor.kinetic_e = local_result.x[1]
                reactor.enthalpy_change = local_result.x[2]

                # 整理结果
                pre_exponential_factor = "{:.0f}".format(reactor.kinetic_a)
                activation_energy = "{:.0f}".format(reactor.kinetic_e)
                enthalpy_change = "{:.0f}".format(reactor.enthalpy_change)

                result = {
                    'pre_exponential_factor': f"{pre_exponential_factor} 1/s",
                    'activation_energy': f"{activation_energy} J/mol",
                    'enthalpy_change': f"{enthalpy_change} J/mol"
                }

                # 生成模拟曲线
                x_sim = np.linspace(0, reactor.length, 1000)
                _, T_sim = reactor.solve_temp(x_sim)

                if T_sim is None:
                    error_message = "求解温度分布时出现问题！"
                    return render(request, 'index.html', locals())

                # 绘制图像
                fig = Figure(figsize=(8, 6))
                ax = fig.add_subplot(111)
                ax.scatter(x_data, temp_data, s=80, label='实验数据', zorder=3)
                ax.plot(x_sim, T_sim, 'r--', label='优化模型', lw=2)
                ax.set_xlabel("反应器长度 (m)")
                ax.set_ylabel("温度 (K)")
                ax.legend()
                ax.grid(alpha=0.3)

                # 保存图像为base64
                img = io.BytesIO()
                FigureCanvas(fig).print_png(img)
                img.seek(0)
                plot_url = base64.b64encode(img.getvalue()).decode()

                # 计算比放热量
                integral_value = np.trapz((T_sim - cooling_temp), x_sim)
                specific_heat_release = integral_value * diameter * math.pi * heat_trans_coef * 60 / (
                        vol_rate * density) * 1000
                specific_heat_release = round(specific_heat_release, 2)

                # 保存历史记录（包含拟合参数）
                history_entry = {
                    'input_data': current_input.copy(),
                    'specific_heat_release': specific_heat_release,
                    'kinetic_a': reactor.kinetic_a,
                    'kinetic_e': reactor.kinetic_e,
                    'enthalpy_change': reactor.enthalpy_change
                }

                if len(input_history) >= HISTORY_LIMIT:
                    input_history.pop(0)
                input_history.append(history_entry)
                request.session['input_history'] = input_history

                input_data = current_input

                # 记录参数范围
                if best_range:
                    selected_sub_range = {
                        'kinetic_a': f"{int(best_range[0][0])} - {int(best_range[0][1])}",
                        'kinetic_e': f"{int(best_range[1][0])} - {int(best_range[1][1])}",
                        'enthalpy_change': f"{int(best_range[2][0])} - {int(best_range[2][1])}"
                    }

            except Exception as e:
                error_message = f"计算过程出错: {str(e)}"
                print(f"详细错误: {e}")

    elif 'history_index' in request.GET:
        # 历史记录回显
        try:
            history_index = int(request.GET.get('history_index', -1))
            if 0 <= history_index < len(input_history):
                history_entry = input_history[history_index]
                input_data = history_entry['input_data']
                specific_heat_release = history_entry['specific_heat_release']

                # 解析输入数据
                diameter = float(input_data['diameter'])
                length = float(input_data['length'])
                heat_trans_coef = float(input_data['heat_trans_coef'])
                cooling_temp = float(input_data['cooling_temp']) + 273.15
                density = float(input_data['density'])
                scp = float(input_data['scp'])
                conc1 = float(input_data['conc1'])
                conc2 = float(input_data['conc2'])
                reaction_temp = float(input_data['reaction_temp']) + 273.15
                vol_rate = float(input_data['vol_rate'])
                reaction_order = int(input_data['reaction_order'])

                # 构建反应器实例
                reactor = FlowReactor(
                    diameter=diameter,
                    length=length,
                    heat_trans_coef=heat_trans_coef,
                    cooling_temp=cooling_temp,
                    density=density,
                    scp=scp,
                    conc1=conc1,
                    conc2=conc2,
                    reaction_temp=reaction_temp,
                    vol_rate=vol_rate,
                    reaction_order=reaction_order
                )
                reactor.kinetic_a = history_entry['kinetic_a']
                reactor.kinetic_e = history_entry['kinetic_e']
                reactor.enthalpy_change = history_entry['enthalpy_change']

                # 生成模拟曲线
                x_sim = np.linspace(0, reactor.length, 1000)
                _, T_sim = reactor.solve_temp(x_sim)

                if T_sim is None:
                    error_message = "恢复历史数据时出错！"
                else:
                    # 绘制图像
                    fig = Figure(figsize=(8, 6))
                    ax = fig.add_subplot(111)
                    ax.plot(x_sim, T_sim, 'r--', label='优化模型', lw=2)
                    ax.set_xlabel("反应器长度 (m)")
                    ax.set_ylabel("温度 (K)")
                    ax.legend()
                    ax.grid(alpha=0.3)

                    img = io.BytesIO()
                    FigureCanvas(fig).print_png(img)
                    img.seek(0)
                    plot_url = base64.b64encode(img.getvalue()).decode()

                    # 整理结果
                    pre_exponential_factor = "{:.0f}".format(reactor.kinetic_a)
                    activation_energy = "{:.0f}".format(reactor.kinetic_e)
                    enthalpy_change = "{:.0f}".format(reactor.enthalpy_change)

                    result = {
                        'pre_exponential_factor': f"{pre_exponential_factor} 1/s",
                        'activation_energy': f"{activation_energy} J/mol",
                        'enthalpy_change': f"{enthalpy_change} J/mol"
                    }

        except Exception as e:
            error_message = f"加载历史记录出错: {str(e)}"

    elif 'download' in request.GET:
        # 下载拟合数据
        if x_sim is not None and T_sim is not None:
            response = HttpResponse(content_type='text/csv')
            response['Content-Disposition'] = 'attachment; filename="拟合数据.csv"'
            response.write('反应器长度 (m),温度 (K)\n')
            for x, T in zip(x_sim, T_sim):
                response.write(f'{x:.4f},{T:.4f}\n')
            return response
        else:
            error_message = "暂无拟合数据可下载！"

    # 保存最后输入
    request.session['last_input'] = input_data

    return render(request, 'index.html', {
        'input_data': input_data,
        'input_history': input_history,
        'result': result,
        'plot_url': plot_url,
        'error_message': error_message,
        'specific_heat_release': specific_heat_release,
        'field_labels': FIELD_LABELS,
        'selected_sub_range': selected_sub_range
    })