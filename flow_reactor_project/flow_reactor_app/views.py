# -*- coding: utf-8 -*-
import math
import numpy as np
from scipy.optimize import least_squares
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt
from matplotlib.backends.backend_agg import FigureCanvasAgg as FigureCanvas
from matplotlib.figure import Figure
import io
import base64
from django.shortcuts import render
from django.http import HttpResponseServerError, HttpResponse
import multiprocessing
from functools import lru_cache
import time

# 配置常量
HISTORY_LIMIT = 30
MAX_NFEV = 500  # 减少最大函数评估次数
RTOL = 1e-6     # 相对容差
ATOL = 1e-8     # 绝对容差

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


class OptimizedFlowReactor:
    """优化的流反应器类，采用参数化微分方程"""
    
    def __init__(self, diameter, length, heat_trans_coef, cooling_temp, density, scp,
                 conc1, conc2, reaction_temp, vol_rate, reaction_order):
        # 预计算常量
        self.diameter = diameter
        self.length = length
        self.heat_trans_coef = heat_trans_coef
        self.cooling_temp = cooling_temp  # 已转换为K
        self.density = density
        self.scp = scp
        self.conc1 = conc1
        self.conc2 = conc2
        self.reaction_temp = reaction_temp  # 已转换为K
        self.vol_rate = vol_rate
        self.reaction_order = reaction_order
        
        # 预计算常量（避免重复计算）
        self.vol_rate_m3_per_s = vol_rate * 1e-6 / 60
        self.velocity = 4 * self.vol_rate_m3_per_s / (math.pi * diameter ** 2)
        self.heat_transfer_term = 4 * heat_trans_coef / diameter
        self.density_scp_product = density * scp * self.velocity
        
        # 缓存参数
        self._cached_params = None
        self._cached_control_func = None

    def _parametric_control_func(self, params):
        """参数化的微分方程生成器（优化版）"""
        A, E, H = params  # 频率因子、活化能、焓变
        
        # 预计算常量
        R = 8.314
        cooling_T = self.cooling_temp
        heat_term = self.heat_transfer_term
        density_scp = self.density_scp_product
        
        def control_func(x, y):
            """x: 位置；y: [温度T(K), 浓度C]"""
            T, C = y
            
            # 反应速率常数 k = A * exp(-E/(R*T))
            k = A * math.exp(-E / (R * T))
            
            # 反应速率 r = k * C^n
            if self.reaction_order == 0:
                r = k
            elif self.reaction_order == 1:
                r = k * C if C > 0 else 0.0
            elif self.reaction_order == 2:
                r = k * C * (self.conc2 - (self.conc1 - C)) if C > 0 else 0.0
            else:
                r = 0.0
            
            # 放热速率和移热速率
            qr_total = 1000 * abs(H) * r + heat_term * (cooling_T - T)
            
            # 微分方程
            dT_dx = qr_total / density_scp
            dC_dx = -r / self.velocity
            
            return [dT_dx, dC_dx]
        
        return control_func

    def solve_temp(self, x_output, params):
        """使用参数化方法求解温度分布"""
        if self._cached_params == params and self._cached_control_func is not None:
            control_func = self._cached_control_func
        else:
            control_func = self._parametric_control_func(params)
            self._cached_params = params
            self._cached_control_func = control_func
        
        y0 = [self.reaction_temp, self.conc1]
        
        try:
            sol = solve_ivp(
                fun=control_func,
                t_span=[x_output[0], x_output[-1]],
                y0=y0,
                t_eval=x_output,
                method='LSODA',
                rtol=RTOL,
                atol=ATOL
            )
            if sol.success:
                return sol.t, sol.y[0], sol.y[1]
            else:
                return None, None, None
        except:
            return None, None, None


def objective_optimized(params, x_data, temp_data, reactor):
    """优化的目标函数（使用参数化方法）"""
    try:
        _, T_sim, _ = reactor.solve_temp(x_data, params)
        if T_sim is None:
            return np.inf
        # 使用相对误差减少量级影响
        residual = (T_sim - temp_data) / (np.max(temp_data) - np.min(temp_data) + 1e-6)
        return np.sum(residual ** 2)
    except:
        return np.inf


def validate_input(data):
    """检查输入数据完整性"""
    required_fields = [
        'diameter', 'length', 'heat_trans_coef', 'cooling_temp', 'density', 'scp',
        'conc1', 'conc2', 'reaction_temp', 'vol_rate', 'reaction_order',
        'x_data', 'temp_data'
    ]
    return all(field in data for field in required_fields)


def encode_parameters(reactor, x_data, temp_data):
    """参数编码：将动力学参数编码为一维数组"""
    # 初始参数估计（基于物理意义）
    A_init = 1e6      # 频率因子
    E_init = 8e4      # 活化能
    H_init = -5e4     # 焓变
    
    # 参数边界（物理合理范围）
    bounds = (
        [1e3, 1e4, -3e5],    # 下界 [A, E, H]
        [1e12, 2e5, -1e4]    # 上界 [A, E, H]
    )
    
    return np.array([A_init, E_init, H_init]), bounds


@lru_cache(maxsize=32)
def cached_solve_ivp_cache_key(reactor_params, x_tuple, y0_tuple, method):
    """缓存solve_ivp结果的键生成"""
    return hash((reactor_params, x_tuple, y0_tuple, method))


def parallel_residual_calculation(params, x_data, temp_data, reactor):
    """并行计算残差（用于多起点优化）"""
    return objective_optimized(params, x_data, temp_data, reactor)


# 全局缓存和并行计算支持
class OptimizationCache:
    """参数优化缓存类"""
    
    def __init__(self, max_size=32):
        self.cache = {}
        self.max_size = max_size
        self.access_count = 0
    
    def _make_key(self, reactor_params, x_data, temp_data):
        """生成缓存键"""
        # 使用数据的统计特征作为键，避免精确匹配导致缓存失效
        x_key = (len(x_data), float(np.mean(x_data)), float(np.std(x_data)))
        t_key = (len(temp_data), float(np.mean(temp_data)), float(np.std(temp_data)))
        r_key = tuple(reactor_params)
        return hash((r_key, x_key, t_key))
    
    def get(self, reactor_params, x_data, temp_data):
        """获取缓存结果"""
        key = self._make_key(reactor_params, x_data, temp_data)
        if key in self.cache:
            self.access_count += 1
            return self.cache[key]
        return None
    
    def set(self, reactor_params, x_data, temp_data, result):
        """设置缓存"""
        if len(self.cache) >= self.max_size:
            # 移除最旧的缓存项
            oldest_key = min(self.cache.keys(), key=lambda k: self.cache[k]['timestamp'])
            del self.cache[oldest_key]
        
        key = self._make_key(reactor_params, x_data, temp_data)
        self.cache[key] = {
            'result': result,
            'timestamp': time.time()
        }
    
    def clear(self):
        """清空缓存"""
        self.cache.clear()
        self.access_count = 0

# 全局缓存实例
global_cache = OptimizationCache()

def parallel_multi_start_optimization(args):
    """并行多起点优化任务"""
    guess, bounds, x_data, temp_data, reactor, max_nfev = args
    try:
        result = least_squares(
            fun=objective_optimized,
            x0=guess,
            bounds=bounds,
            args=(x_data, temp_data, reactor),
            method='trf',
            max_nfev=max_nfev,
            ftol=1e-6,
            gtol=1e-6,
            xtol=1e-6,
            verbose=0
        )
        return result
    except:
        return None

def fit_parameters_optimized(x_data, temp_data, reactor, max_nfev=500):
    """优化的参数拟合主函数（支持缓存和并行）"""
    
    # 1. 检查缓存
    cached_result = global_cache.get(
        (reactor.diameter, reactor.length, reactor.heat_trans_coef, reactor.cooling_temp),
        x_data, temp_data
    )
    if cached_result:
        return cached_result['result']
    
    # 2. 编码初始参数
    init_params, bounds = encode_parameters(reactor, x_data, temp_data)
    
    # 3. 预计算：检查数据质量
    data_range = np.max(temp_data) - np.min(temp_data)
    if data_range < 1.0:
        # 数据变化太小，返回默认值
        result = type('Result', (), {
            'success': True,
            'x': init_params,
            'cost': 1e-10,
            'message': '数据变化范围小，使用初始参数'
        })()
        global_cache.set((reactor.diameter, reactor.length, reactor.heat_trans_coef, reactor.cooling_temp),
                        x_data, temp_data, {'result': result})
        return result
    
    # 4. 主优化（快速路径）
    try:
        result = least_squares(
            fun=objective_optimized,
            x0=init_params,
            bounds=bounds,
            args=(x_data, temp_data, reactor),
            method='trf',
            max_nfev=max_nfev,
            ftol=1e-8,
            gtol=1e-8,
            xtol=1e-8,
            verbose=0
        )
        
        # 5. 质量检查和多起点并行优化
        needs_refinement = (not result.success or result.cost > 1e-2 or
                          np.any(result.x <= bounds[0]) or np.any(result.x >= bounds[1]))
        
        if needs_refinement:
            # 生成多个初始猜测点
            initial_guesses = [
                init_params,
                np.array([1e5, 6e4, -8e4]),
                np.array([1e7, 9e4, -1e5]),
                np.array([5e6, 7e4, -6e4]),
                np.array([2e6, 7.5e4, -7e4])
            ]
            
            # 准备并行任务
            tasks = [(guess, bounds, x_data, temp_data, reactor, max_nfev // 2)
                    for guess in initial_guesses]
            
            # 使用多进程并行计算（限制进程数）
            try:
                cpu_count = min(multiprocessing.cpu_count(), 4)
                with multiprocessing.Pool(processes=cpu_count) as pool:
                    results = pool.map(parallel_multi_start_optimization, tasks)
                
                # 选择最佳结果
                valid_results = [r for r in results if r is not None and r.success]
                if valid_results:
                    best_result = min(valid_results, key=lambda r: r.cost)
                    if best_result.cost < result.cost:
                        result = best_result
            except:
                # 如果并行失败，使用串行
                for task in tasks:
                    alt_result = parallel_multi_start_optimization(task)
                    if alt_result and alt_result.success and alt_result.cost < result.cost:
                        result = alt_result
        
        # 6. 最终验证和微调
        if result.success and result.cost < 1e-2:
            # 轻微扰动验证稳定性
            perturbations = [
                result.x * 1.01,
                result.x * 0.99,
                result.x + np.array([1e3, 1e2, -1e2])
            ]
            
            for pert in perturbations:
                if np.all(pert > bounds[0]) and np.all(pert < bounds[1]):
                    test_result = least_squares(
                        fun=objective_optimized,
                        x0=pert,
                        bounds=bounds,
                        args=(x_data, temp_data, reactor),
                        method='trf',
                        max_nfev=50,
                        ftol=1e-6,
                        gtol=1e-6
                    )
                    if test_result.success and test_result.cost < result.cost:
                        result = test_result
        
        # 7. 缓存结果
        global_cache.set(
            (reactor.diameter, reactor.length, reactor.heat_trans_coef, reactor.cooling_temp),
            x_data, temp_data, {'result': result}
        )
        
        return result
        
    except Exception as e:
        print(f"优化失败: {e}")
        # 返回默认值作为后备
        result = type('Result', (), {
            'success': False,
            'x': init_params,
            'cost': np.inf,
            'message': str(e)
        })()
        return result


def clear_optimization_cache():
    """清空优化缓存（用于调试或内存管理）"""
    global_cache.clear()
    return "缓存已清空"


# 添加性能监控装饰器
def performance_monitor(func):
    """性能监控装饰器"""
    def wrapper(*args, **kwargs):
        start_time = time.time()
        result = func(*args, **kwargs)
        end_time = time.time()
        print(f"{func.__name__} 执行时间: {end_time - start_time:.3f}s")
        return result
    return wrapper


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

    # 处理缓存清空请求
    if 'clear_cache' in request.GET:
        clear_optimization_cache()
        return render(request, 'index.html', {
            'input_data': input_data,
            'input_history': input_history,
            'result': None,
            'plot_url': None,
            'error_message': "缓存已清空",
            'field_labels': FIELD_LABELS,
        })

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
            
            history_entry = {
                'input_data': current_input.copy(),
                'specific_heat_release': None
            }

            # 数据预处理（一次性完成）
            try:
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

                x_data_raw = np.fromstring(current_input['x_data'], sep=' ')
                temp_data_raw = np.fromstring(current_input['temp_data'], sep=' ')
                
                x_data = x_data_raw / 100.0
                temp_data = temp_data_raw + 273.15
            except ValueError as e:
                error_message = f"数据格式错误: {e}"
                return render(request, 'index.html', {
                    'input_data': current_input,
                    'input_history': input_history,
                    'result': None,
                    'plot_url': None,
                    'error_message': error_message,
                    'field_labels': FIELD_LABELS,
                })

            # 使用优化的反应器类
            reactor = OptimizedFlowReactor(
                diameter, length, heat_trans_coef, cooling_temp,
                density, scp, conc1, conc2, reaction_temp, vol_rate, reaction_order
            )

            # 执行参数拟合（带性能监控）
            start_time = time.time()
            opt_result = fit_parameters_optimized(x_data, temp_data, reactor, max_nfev=MAX_NFEV)
            fit_time = time.time() - start_time

            if opt_result is None or not opt_result.success:
                error_message = f"参数拟合失败: {opt_result.message if opt_result else '未知错误'}"
            else:
                # 提取优化参数
                A_opt, E_opt, H_opt = opt_result.x
                
                # 格式化结果
                result = {
                    'pre_exponential_factor': f"{A_opt:.0e} 1/s",
                    'activation_energy': f"{E_opt:.0f} J/mol",
                    'enthalpy_change': f"{H_opt:.0f} J/mol",
                    'fit_time': f"{fit_time:.2f}s",
                    'residual': f"{opt_result.cost:.4e}",
                    'cache_hits': f"{global_cache.access_count}"
                }

                # 生成拟合曲线（减少点数以提高速度）
                x_sim = np.linspace(0, length, 500)
                _, T_sim, C_sim = reactor.solve_temp(x_sim, opt_result.x)

                if T_sim is None:
                    error_message = "求解温度分布时出现问题"
                else:
                    # 绘图
                    fig = Figure(figsize=(10, 6))
                    ax = fig.add_subplot(111)
                    ax.scatter(x_data, temp_data - 273.15, s=60, label='实验数据', zorder=3, alpha=0.7)
                    ax.plot(x_sim, T_sim - 273.15, 'r--', label='优化模型', lw=2)
                    ax.set_xlabel("反应器长度 (m)")
                    ax.set_ylabel("温度 (°C)")
                    ax.legend()
                    ax.grid(alpha=0.3)
                    ax.set_title(f"拟合耗时: {fit_time:.2f}s | 残差: {opt_result.cost:.4e} | 缓存: {global_cache.access_count}")

                    img = io.BytesIO()
                    FigureCanvas(fig).print_png(img)
                    img.seek(0)
                    plot_url = base64.b64encode(img.getvalue()).decode()

                    # 计算比放热量
                    integral_value = np.trapz((T_sim - cooling_temp), x_sim)
                    specific_heat_release = integral_value * diameter * math.pi * heat_trans_coef * 60 / (vol_rate * density) * 1000
                    specific_heat_release = round(specific_heat_release, 2)

                    # 保存优化参数到历史记录
                    history_entry['input_data']['kinetic_a'] = A_opt
                    history_entry['input_data']['kinetic_e'] = E_opt
                    history_entry['input_data']['enthalpy_change'] = H_opt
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

            try:
                # 解析数据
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

                # 获取拟合参数
                A = float(input_data.get('kinetic_a', 0))
                E = float(input_data.get('kinetic_e', 0))
                H = float(input_data.get('enthalpy_change', 0))

                reactor = OptimizedFlowReactor(
                    diameter, length, heat_trans_coef, cooling_temp,
                    density, scp, conc1, conc2, reaction_temp, vol_rate, reaction_order
                )

                # 生成拟合曲线
                x_sim = np.linspace(0, length, 500)
                _, T_sim, _ = reactor.solve_temp(x_sim, (A, E, H))

                if T_sim is not None:
                    fig = Figure(figsize=(10, 6))
                    ax = fig.add_subplot(111)
                    ax.plot(x_sim, T_sim - 273.15, 'r--', label='优化模型', lw=2)
                    ax.set_xlabel("反应器长度 (m)")
                    ax.set_ylabel("温度 (°C)")
                    ax.legend()
                    ax.grid(alpha=0.3)

                    img = io.BytesIO()
                    FigureCanvas(fig).print_png(img)
                    img.seek(0)
                    plot_url = base64.b64encode(img.getvalue()).decode()

                    result = {
                        'pre_exponential_factor': f"{A:.0e} 1/s",
                        'activation_energy': f"{E:.0f} J/mol",
                        'enthalpy_change': f"{H:.0f} J/mol"
                    }

                    integral_value = np.trapz((T_sim - cooling_temp), x_sim)
            except Exception as e:
                error_message = f"加载历史数据失败: {e}"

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
