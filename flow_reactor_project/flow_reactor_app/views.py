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

# 配置常量
HISTORY_LIMIT = 30
DE_MAXITER = 50
DE_POPSIZE = 10
DE_MUTATION = (0.5, 1)
DE_RECOMBINATION = 0.7
DE_TOL = 0.1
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
    'conc1': ('浓度 1', '摩尔/升 (mol/L)'),
    'conc2': ('浓度 2', '摩尔/升 (mol/L)'),
    'reaction_temp': ('反应温度', '摄氏度 (°C)'),
    'vol_rate': ('体积流量', '毫升/分钟 (mL/min)'),
    'reaction_order': ('反应级数', '无单位'),
    'x_data': ('长度数据', '厘米 (cm)'),
    'temp_data': ('温度数据', '摄氏度 (°C)')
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
        sol = solve_ivp(reactor_ode, [0, self.length], y0, t_eval=x_output, method='LSODA')
        return sol.t, sol.y[1]


def objective(theta, x_data, temp_data, reactor):
    reactor.kinetic_a = theta[0]
    reactor.kinetic_e = theta[1]
    reactor.enthalpy_change = theta[2]
    _, T_sim = reactor.solve_temp(x_data)
    if T_sim is None:
        return np.inf
    return np.sum((T_sim - temp_data) ** 2)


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


# 重设默认参数范围
DEFAULT_PARAM_RANGES = {
    'kinetic_a': (1000000, 100000000),
    'kinetic_e': (1000, 100000),
    'enthalpy_change': (-300000, -10000)
}


# 划分参数范围
def split_ranges(param_ranges, num_splits=8):
    sub_ranges = []
    kinetic_a_ranges = []
    kinetic_e_ranges = []
    enthalpy_change_ranges = []

    for i in range(num_splits):
        kinetic_a_range = (
            DEFAULT_PARAM_RANGES['kinetic_a'][0] + i * (
                    DEFAULT_PARAM_RANGES['kinetic_a'][1] - DEFAULT_PARAM_RANGES['kinetic_a'][0]) / num_splits,
            DEFAULT_PARAM_RANGES['kinetic_a'][0] + (i + 1) * (
                    DEFAULT_PARAM_RANGES['kinetic_a'][1] - DEFAULT_PARAM_RANGES['kinetic_a'][0]) / num_splits
        )
        kinetic_a_ranges.append(DEFAULT_PARAM_RANGES['kinetic_a'])

        kinetic_e_range = (
            DEFAULT_PARAM_RANGES['kinetic_e'][0] + i * (
                    DEFAULT_PARAM_RANGES['kinetic_e'][1] - DEFAULT_PARAM_RANGES['kinetic_e'][0]) / num_splits,
            DEFAULT_PARAM_RANGES['kinetic_e'][0] + (i + 1) * (
                    DEFAULT_PARAM_RANGES['kinetic_e'][1] - DEFAULT_PARAM_RANGES['kinetic_e'][0]) / num_splits
        )
        kinetic_e_ranges.append(kinetic_e_range)

        enthalpy_change_range = (
            DEFAULT_PARAM_RANGES['enthalpy_change'][0] + i * (
                    DEFAULT_PARAM_RANGES['enthalpy_change'][1] - DEFAULT_PARAM_RANGES['enthalpy_change'][
                0]) / num_splits,
            DEFAULT_PARAM_RANGES['enthalpy_change'][0] + (i + 1) * (
                    DEFAULT_PARAM_RANGES['enthalpy_change'][1] - DEFAULT_PARAM_RANGES['enthalpy_change'][
                0]) / num_splits
        )
        enthalpy_change_ranges.append(DEFAULT_PARAM_RANGES['enthalpy_change'])

    # 交叉子范围
    for ka_range in kinetic_a_ranges:
        for ke_range in kinetic_e_ranges:
            for h_range in enthalpy_change_ranges:
                sub_ranges.append([ka_range, ke_range, h_range])

    return sub_ranges


# 并行计算每个子范围的拟合结果
def parallel_fit(sub_range, x_data, temp_data, reactor):
    de_result = differential_evolution(
        objective,
        sub_range,
        args=(x_data, temp_data, reactor),
        strategy='best1bin',
        maxiter=DE_MAXITER,
        popsize=DE_POPSIZE,
        mutation=DE_MUTATION,
        recombination=DE_RECOMBINATION,
        tol=DE_TOL,
        seed=DE_SEED,
        updating='immediate'
    )
    return de_result


# 在子范围内进行拟合
def fit_in_sub_ranges(sub_ranges, x_data, temp_data, reactor):
    best_result = None
    best_score = np.inf
    best_range = None

    pool = multiprocessing.Pool(processes=multiprocessing.cpu_count())
    results = []
    for sub_range in sub_ranges:
        result = pool.apply_async(parallel_fit, args=(sub_range, x_data, temp_data, reactor))
        results.append(result)
    pool.close()
    pool.join()

    for i, result in enumerate(results):
        de_result = result.get()
        score = de_result.fun
        if score < best_score:
            best_score = score
            best_result = de_result
            best_range = sub_ranges[i]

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
            key: request.POST.get(key)
            for key in default_data.keys()
        }
        if not validate_input(current_input):
            error_message = "输入数据无效，请检查输入。"
        else:
            if len(input_history) >= HISTORY_LIMIT:
                input_history.pop(0)
            # 保存历史记录时包含比放热量
            history_entry = {
                'input_data': current_input.copy(),
                'specific_heat_release': None  # 计算完成后填充
            }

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

            x_data = np.array(x_data_raw) / 100
            temp_data = np.array(temp_data_raw) + 273.15

            reactor = FlowReactor(diameter, length, heat_trans_coef, cooling_temp, density, scp, conc1, conc2,
                                  reaction_temp, vol_rate, reaction_order)

            # 划分参数范围
            sub_ranges = split_ranges(DEFAULT_PARAM_RANGES)

            # 在子范围内进行拟合
            best_result, best_range = fit_in_sub_ranges(sub_ranges, x_data, temp_data, reactor)
            # 修改参数范围为完整数字
            selected_sub_range = {
                'kinetic_a': f"{int(best_range[0][0])} - {int(best_range[0][1])}",
                'kinetic_e': f"{int(best_range[1][0])} - {int(best_range[1][1])}",
                'enthalpy_change': f"{int(best_range[2][0])} - {int(best_range[2][1])}"
            }

            local_result = minimize(
                objective,
                best_result.x,
                args=(x_data, temp_data, reactor),
                method='powell',
                bounds=best_range,
                options={'maxiter': MINIMIZE_MAXITER}
            )

            reactor.kinetic_a = local_result.x[0]
            reactor.kinetic_e = local_result.x[1]
            reactor.enthalpy_change = local_result.x[2]

            # 转换为完整数字
            pre_exponential_factor = "{:.0f}".format(reactor.kinetic_a)
            activation_energy = "{:.0f}".format(reactor.kinetic_e)
            enthalpy_change = "{:.0f}".format(reactor.enthalpy_change)

            result = {
                'pre_exponential_factor': f"{pre_exponential_factor} 1/s",
                'activation_energy': f"{activation_energy} J/mol",
                'enthalpy_change': f"{enthalpy_change} J/mol"
            }

            x_sim = np.linspace(0, reactor.length, 10000)
            _, T_sim = reactor.solve_temp(x_sim)

            if T_sim is None:
                error_message = "求解温度分布时出现问题，请检查输入数据。"
            else:
                fig = Figure()
                ax = fig.add_subplot(111)
                ax.scatter(x_data, temp_data, s=80, label='实验数据', zorder=3)
                ax.plot(x_sim, T_sim, 'r--', label='优化模型', lw=2)
                ax.set_xlabel("反应器长度 (m)")
                ax.set_ylabel("温度 (K)")
                ax.legend()
                ax.grid(alpha=0.3)

                img = io.BytesIO()
                FigureCanvas(fig).print_png(img)
                img.seek(0)
                plot_url = base64.b64encode(img.getvalue()).decode()

                # 计算温度对距离的积分
                integral_value = np.trapz((T_sim - cooling_temp), x_sim)

                # 计算比放热量，单位 J/g
                specific_heat_release = integral_value * diameter * math.pi * heat_trans_coef * 60 / (
                        vol_rate * density) * 1000
                specific_heat_release = round(specific_heat_release, 2)

                # 填充历史记录的比放热量
                history_entry['specific_heat_release'] = specific_heat_release

                input_history.append(history_entry)
                request.session['input_history'] = input_history

                input_data = current_input
    elif 'history_index' in request.GET:
        history_index = int(request.GET.get('history_index'))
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

            # 创建 Reactor 对象
            reactor = FlowReactor(diameter, length, heat_trans_coef, cooling_temp, density, scp, conc1, conc2,
                                  reaction_temp, vol_rate, reaction_order)
            reactor.kinetic_a = float(input_data.get('kinetic_a', 0))
            reactor.kinetic_e = float(input_data.get('kinetic_e', 0))
            reactor.enthalpy_change = float(input_data.get('enthalpy_change', 0))

            # 生成模拟的位置数据
            x_sim = np.linspace(0, reactor.length, 10000)
            _, T_sim = reactor.solve_temp(x_sim)

            if T_sim is None:
                error_message = "求解温度分布时出现问题，请检查输入数据。"
            else:
                fig = Figure()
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

                # 转换为完整数字
                pre_exponential_factor = "{:.0f}".format(reactor.kinetic_a)
                activation_energy = "{:.0f}".format(reactor.kinetic_e)
                enthalpy_change = "{:.0f}".format(reactor.enthalpy_change)

                result = {
                    'pre_exponential_factor': f"{pre_exponential_factor} 1/s",
                    'activation_energy': f"{activation_energy} J/mol",
                    'enthalpy_change': f"{enthalpy_change} J/mol"
                }

                integral_value = np.trapz((T_sim - cooling_temp), x_sim)

    elif 'download' in request.GET:
        if x_sim is not None and T_sim is not None:
            response = HttpResponse(content_type='text/csv')
            response['Content-Disposition'] = 'attachment; filename="拟合数据.csv"'
            response.write('反应器长度 (m),温度 (K)\n')
            for x, T in zip(x_sim, T_sim):
                response.write(f'{x:.2f},{T:.2f}\n')
            return response
    else:
        input_data = request.session.get('last_input', default_data)

    request.session['last_input'] = input_data

    return render(request, 'index.html', {
        'input_data': input_data,
        'input_history': input_history,
        'result': result,
        'plot_url': plot_url,
        'error_message': error_message,
        'x_sim': x_sim,
        'T_sim': T_sim,
        'integral_value': integral_value,
        'specific_heat_release': specific_heat_release,
        'field_labels': FIELD_LABELS,
        'selected_sub_range': selected_sub_range
    })
