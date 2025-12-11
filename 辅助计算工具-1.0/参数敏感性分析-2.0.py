import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import time
from multiprocessing import Pool, cpu_count

# ----------------------------------------------------------
# 进度条支持
# ----------------------------------------------------------
from tqdm import tqdm   # 新增

# ----------------------------------------------------------
# Numba 支持探测
# ----------------------------------------------------------
try:
    from numba import jit
    numba_available = True
except ImportError:
    numba_available = False

    def jit(*args, **kwargs):
        def decorator(func):
            return func
        return decorator

# ----------------------------------------------------------
# 中文字体
# ----------------------------------------------------------
def setup_chinese_font():
    try:
        fm.findfont("SimHei")
        plt.rcParams['font.sans-serif'] = ['SimHei', 'Arial']
    except:
        try:
            fm.findfont("Microsoft YaHei")
            plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'Arial']
        except:
            plt.rcParams['font.sans-serif'] = ['WenQuanYi Zen Hei', 'Arial']
    plt.rcParams['axes.unicode_minus'] = False

setup_chinese_font()

# ----------------------------------------------------------
# 反应器微分方程
# ----------------------------------------------------------
@jit(nopython=True)
def reactor_equations(z, y, params):
    T, C_A = y
    rho, u, C_p, U, d, T_j, k0, Ea, delta_H, R = params

    k = k0 * np.exp(-Ea / (R * T))
    r = k * C_A

    dC_A_dz = -r / u
    numerator = (-delta_H) * r - (4 * U / d) * (T - T_j)
    denominator = rho * u * C_p * 1000
    dT_dz = numerator / denominator

    return np.array([dT_dz, dC_A_dz])

# ----------------------------------------------------------
# 基准参数
# ----------------------------------------------------------
def get_base_parameters():
    base = {
        'rho': 889.0,
        'u': 0.265,
        'C_p': 1.67,
        'U': 200.0,
        'd': 0.004,
        'T_j': 300.0,
        'C_A0': 500.0,
        'R': 8.314,
        'L': 100.0,
        'k0_base': 1e10,
        'Ea_base': 50000.0,
        'delta_H_base': -200000.0,
    }
    base['params_tuple'] = (
        base['rho'], base['u'], base['C_p'], base['U'], base['d'],
        base['T_j'], base['k0_base'], base['Ea_base'], base['delta_H_base'], base['R']
    )
    return base

# ----------------------------------------------------------
# 参数扫描范围
# ----------------------------------------------------------
def get_parameter_ranges(params):
    return {
        'Ea': np.linspace(30000, 80000, 10),      # 为了演示，点数可再加大
        'k0': np.logspace(8, 14, 10),
        'delta_H_abs': np.linspace(100000, 300000, 10)
    }

# ----------------------------------------------------------
# 单点求解
# ----------------------------------------------------------
def solve_single_point(args):
    param_name, param_value, base_params = args

    params_list = list(base_params['params_tuple'])
    if param_name == 'Ea':
        params_list[7] = param_value
    elif param_name == 'k0':
        params_list[6] = param_value
    elif param_name == 'delta_H':
        params_list[8] = -param_value
    params_tuple = tuple(params_list)

    y0 = [base_params['T_j'], base_params['C_A0']]
    z_span = (0, base_params['L'])

    sol = solve_ivp(
        lambda z, y: reactor_equations(z, y, params_tuple),
        z_span, y0, method='RK45', dense_output=True, rtol=1e-4, atol=1e-6
    )

    z_fine = np.linspace(0, base_params['L'], 100)
    T_fine = sol.sol(z_fine)[0]
    C_A_fine = sol.sol(z_fine)[1]

    k0, Ea, delta_H, R = params_tuple[6], params_tuple[7], params_tuple[8], params_tuple[9]
    k_fine = k0 * np.exp(-Ea / (R * T_fine))
    heat_rates = k_fine * C_A_fine * (-delta_H)
    max_heat_idx = np.argmax(heat_rates)
    z_max_heat = z_fine[max_heat_idx]
    tau_max = z_max_heat / base_params['u']

    return {
        'z': z_fine,
        'T': T_fine,
        'C_A': C_A_fine,
        'heat_rates': heat_rates,
        'z_max_heat': z_max_heat,
        'tau_max': tau_max,
        'param_name': param_name,
        'param_value': param_value,
    }

# ----------------------------------------------------------
# 并行扫描（带 tqdm 进度条）
# ----------------------------------------------------------
def scan_parameter(param_name, base_params, param_range):
    print(f"\n开始扫描参数: {param_name}")
    start_time = time.time()

    args_list = [(param_name, v, base_params) for v in param_range]
    num_cores = max(1, int(cpu_count() * 0.8))
    print(f"  使用 {num_cores} 核并行...")

    # 使用 tqdm 包装 imap，实现进度条
    with Pool(num_cores) as pool:
        results = list(
            tqdm(
                pool.imap(solve_single_point, args_list),
                total=len(args_list),
                desc=f"  {param_name} 进度",
                ncols=80
            )
        )

    scan_time = time.time() - start_time
    print(f"  完成，耗时 {scan_time:.2f} 秒")
    return {
        'param_name': param_name,
        'param_range': param_range,
        'results': results,
    }

# ----------------------------------------------------------
# 绘图：温度曲线
# ----------------------------------------------------------
def plot_parameter_results(scan_results, figsize=(12, 8)):
    param_name = scan_results['param_name']
    results = scan_results['results']

    param_info = {
        'Ea': {'name': '活化能', 'unit': 'J/mol', 'convert': 1e-3, 'new_unit': 'kJ/mol'},
        'k0': {'name': '指前因子', 'unit': 'm³/(mol·s)', 'scale': 'log', 'convert': 1, 'new_unit': 'm³/(mol·s)'},
        'delta_H': {'name': '反应焓变绝对值', 'unit': 'J/mol', 'convert': 1e-3, 'new_unit': 'kJ/mol'}
    }

    colors = plt.cm.viridis(np.linspace(0, 1, len(results)))
    fig, ax = plt.subplots(figsize=figsize)

    lines, labels = [], []
    for i, res in enumerate(results):
        T_c = res['T'] - 273.15
        ln, = ax.plot(res['z'], T_c, color=colors[i], linewidth=1.5, alpha=0.8)
        val = res['param_value'] * param_info[param_name]['convert']
        lines.append(ln)
        labels.append(f"{val:.2f} {param_info[param_name]['new_unit']}")

    ax.axhline(results[0]['T'][0] - 273.15, color='gray', linestyle='--', label='入口温度')

    ax.set_xlabel('反应器长度 (m)')
    ax.set_ylabel('温度 (°C)')
    ax.set_title(f'{param_info[param_name]["name"]}变化时的温度分布曲线')

    legend_idx = list(range(0, len(lines), 4))
    ax.legend([lines[i] for i in legend_idx],
              [labels[i] for i in legend_idx],
              bbox_to_anchor=(1.05, 1), loc='upper left', title='参数值')
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    return fig

# ----------------------------------------------------------
# 主程序
# ----------------------------------------------------------
def main():
    start_time = time.time()
    print("管式反应器温度分布计算（带进度条）")
    print(f"Numba加速: {'已启用' if numba_available else '未安装，已禁用'}")
    print("=" * 60)

    base_params = get_base_parameters()
    print("1. 已加载基准参数")

    param_ranges = get_parameter_ranges(base_params)
    print("\n2. 参数扫描范围:")
    for k, v in param_ranges.items():
        print(f"   {k}: {v[0]:.2e} ~ {v[-1]:.2e}，共 {len(v)} 点")

    scan_results_list = []
    for key in ['Ea', 'k0', 'delta_H_abs']:
        scan_results_list.append(scan_parameter(key, base_params, param_ranges[key]))

    for res in scan_results_list:
        fig = plot_parameter_results(res)
        plt.savefig(f"{res['param_name']}_temperature_curves.png", dpi=300, bbox_inches='tight')
        plt.show()

    total_time = time.time() - start_time
    print("\n" + "=" * 60)
    print(f"程序运行完成，总耗时: {total_time:.2f} 秒")

if __name__ == "__main__":
    main()