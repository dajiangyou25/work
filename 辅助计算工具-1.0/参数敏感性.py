import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import time
from multiprocessing import Pool, cpu_count
import json
import os
from tqdm import tqdm

# ----------------------------------------------------------
# Numba 加速支持（自动探测）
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
# 强制修复中文乱码（手动指定 SimHei 字体，适配所有环境）
# ----------------------------------------------------------
def setup_chinese_font():
    # 手动指定 SimHei 字体路径（Windows 示例，其他系统需替换）
    font_path = "C:/Windows/Fonts/simhei.ttf"  # Windows 字体路径
    # font_path = "/System/Library/Fonts/SimHei.ttf"  # macOS 示例（需存在）
    # font_path = "/usr/share/fonts/windows/SimHei.ttf"  # Linux 示例（需存在）

    if os.path.exists(font_path):
        font_prop = fm.FontProperties(fname=font_path)
        plt.rcParams['font.sans-serif'] = [font_prop.get_name()]
    else:
        #  fallback 方案（确保有中文字体）
        plt.rcParams['font.sans-serif'] = ['WenQuanYi Zen Hei', 'Arial']
    plt.rcParams['axes.unicode_minus'] = False


setup_chinese_font()


# ----------------------------------------------------------
# 反应器微分方程（Numba 加速）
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
# 参数配置类（支持保存/加载）
# ----------------------------------------------------------
class ReactorConfig:
    def __init__(self):
        self.base_params = {
            'rho': 889.0,  # 密度 (kg/m³)
            'u': 0.265,  # 流速 (m/s)
            'C_p': 1.67,  # 比热容 (kJ/kg·K)
            'U': 200.0,  # 总传热系数 (W/m²·K)
            'd': 0.004,  # 管径 (m)
            'T_j': 300.0,  # 夹套温度 (K)
            'C_A0': 500.0,  # 初始浓度 (mol/m³)
            'R': 8.314,  # 气体常数 (J/mol·K)
            'L': 100.0,  # 反应器长度 (m)
            'k0': 1e10,  # 指前因子 (m³/mol·s)
            'Ea': 50000.0,  # 活化能 (J/mol)
            'delta_H': -200000.0,  # 反应焓变 (J/mol)
            'method': 'BDF',  # 积分方法
            'rtol': 1e-4,  # 相对容差
            'atol': 1e-6  # 绝对容差
        }

    def get_params_tuple(self):
        """转为求解用的元组"""
        p = self.base_params
        return (
            p['rho'], p['u'], p['C_p'], p['U'], p['d'],
            p['T_j'], p['k0'], p['Ea'], p['delta_H'], p['R']
        )

    def update_param(self, name, value):
        """更新单个参数"""
        if name in self.base_params:
            self.base_params[name] = value
        else:
            raise ValueError(f"未知参数: {name}")

    def update_params(self, params_dict):
        """批量更新参数"""
        for name, value in params_dict.items():
            self.update_param(name, value)

    def save_config(self, filename):
        """保存配置到文件"""
        with open(filename, 'w') as f:
            json.dump(self.base_params, f, indent=4)

    def load_config(self, filename):
        """从文件加载配置"""
        if os.path.exists(filename):
            with open(filename, 'r') as f:
                self.base_params = json.load(f)
        else:
            print(f"配置文件 {filename} 不存在，使用默认配置")

    def get_parameter_ranges(self, num_points=10):
        """生成参数扫描范围"""
        p = self.base_params
        return {
            'Ea': np.linspace(0.6 * p['Ea'], 1.4 * p['Ea'], num_points),
            'k0': np.logspace(np.log10(0.1 * p['k0']), np.log10(10 * p['k0']), num_points),
            'delta_H': np.linspace(0.5 * abs(p['delta_H']), 1.5 * abs(p['delta_H']), num_points)
        }


# ----------------------------------------------------------
# 单点求解（供并行调用）
# ----------------------------------------------------------
def solve_single_point(args):
    param_name, param_value, config = args
    base_params = config.base_params

    # 复制参数并修改目标参数
    params_list = list(config.get_params_tuple())
    if param_name == 'Ea':
        params_list[7] = param_value
    elif param_name == 'k0':
        params_list[6] = param_value
    elif param_name == 'delta_H':
        params_list[8] = -param_value  # 焓变取负（放热反应）
    params_tuple = tuple(params_list)

    y0 = [base_params['T_j'], base_params['C_A0']]
    z_span = (0, base_params['L'])
    z_eval = np.linspace(0, base_params['L'], 100)  # 输出点

    # 调用求解器
    sol = solve_ivp(
        lambda z, y: reactor_equations(z, y, params_tuple),
        z_span, y0,
        method=base_params['method'],
        t_eval=z_eval,
        rtol=base_params['rtol'],
        atol=base_params['atol']
    )

    T_fine, C_A_fine = sol.y[0], sol.y[1]
    k0, Ea, delta_H, R = params_tuple[6], params_tuple[7], params_tuple[8], params_tuple[9]
    k_fine = k0 * np.exp(-Ea / (R * T_fine))
    heat_rates = k_fine * C_A_fine * (-delta_H)
    conversion = 1 - C_A_fine[-1] / base_params['C_A0']

    # 找热点位置
    if len(heat_rates) > 0:
        max_heat_idx = np.argmax(heat_rates)
        z_max_heat = z_eval[max_heat_idx]
        tau_max = z_max_heat / base_params['u']
        T_max = T_fine[max_heat_idx]
    else:
        z_max_heat, tau_max, T_max = 0, 0, base_params['T_j']

    return {
        'z': z_eval,
        'T': T_fine,
        'C_A': C_A_fine,
        'heat_rates': heat_rates,
        'z_max_heat': z_max_heat,
        'tau_max': tau_max,
        'T_max': T_max,
        'conversion': conversion,
        'param_name': param_name,
        'param_value': param_value,
    }


# ----------------------------------------------------------
# 并行参数扫描（带进度条）
# ----------------------------------------------------------
def scan_parameter(param_name, config, param_range):
    print(f"\n开始扫描参数: {param_name}")
    start_time = time.time()

    args_list = [(param_name, v, config) for v in param_range]
    num_cores = max(1, int(cpu_count() * 0.8))  # 限制CPU使用率
    print(f"  使用 {num_cores} 核并行...")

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

import matplotlib.pyplot as plt
import matplotlib.font_manager as fm

# 把下面路径换成第①步打印出的某个 .ttf/.ttc 路径
font_path = 'C:\Windows\Fonts\simhei.ttf'    # Windows 黑体
# font_path = "/System/Library/Fonts/Supplemental/Arial Unicode MS.ttf"  # macOS 示例
# font_path = "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc"   # Linux 示例

myfont = fm.FontProperties(fname=font_path, size=12)
plt.rcParams['font.family'] = myfont.get_name()
plt.rcParams['axes.unicode_minus'] = False      # 保证负号不乱
# ----------------------------------------------------------
# 优化版可视化（离散色 + 修复中文乱码）
# ----------------------------------------------------------
def plot_combined_temperature_curves(scan_results_list, figsize=(18, 6)):
    """离散色方案 + 中文清晰显示"""
    plt.style.use('seaborn-v0_8-ticks')  # 启用专业风格
    plt.rcParams['axes.linewidth'] = 1.2
    plt.rcParams['xtick.direction'] = 'in'
    plt.rcParams['ytick.direction'] = 'in'
    plt.rcParams['grid.alpha'] = 0.2
    plt.rcParams['font.size'] = 12
    plt.rcParams['legend.fontsize'] = 10

    # 定义离散色（为每个参数分配独立色板）
    discrete_colors = {
        'Ea': plt.cm.Blues(np.linspace(0.2, 0.8, 10)),  # 10种蓝色系离散色
        'k0': plt.cm.Greens(np.linspace(0.2, 0.8, 10)),  # 10种绿色系离散色
        'delta_H': plt.cm.Reds(np.linspace(0.2, 0.8, 10))  # 10种红色系离散色
    }

    fig, axes = plt.subplots(1, 3, figsize=figsize, sharex=True, sharey=True)
    plt.subplots_adjust(wspace=0.15, hspace=0.1, top=0.88)

    param_info = {
        'Ea': {'name': '活化能', 'unit': 'J/mol', 'new_unit': 'kJ/mol'},
        'k0': {'name': '指前因子', 'unit': 'm³/(mol·s)', 'new_unit': 'm³/(mol·s)'},
        'delta_H': {'name': '反应焓变绝对值', 'unit': 'J/mol', 'new_unit': 'kJ/mol'}
    }

    for i, scan_results in enumerate(scan_results_list):
        param_name = scan_results['param_name']
        results = scan_results['results']
        ax = axes[i]

        # 遍历结果，用离散色绘制
        for j, res in enumerate(results):
            color = discrete_colors[param_name][j]  # 取离散色
            ax.plot(
                res['z'], res['T'],
                color=color, linewidth=2, alpha=0.8,
                label=f"{param_info[param_name]['name']}: {res['param_value']:.2e}"
            )

        # 入口温度基准线
        ax.axhline(
            results[0]['T'][0],
            color='gray', linestyle='--',
            linewidth=1.5, alpha=0.8,
            label='入口温度'
        )

        # 标题与标签
        ax.set_title(
            f'{param_info[param_name]["name"]}变化影响',
            fontsize=14, fontweight='bold', pad=15
        )
        if i == 0:
            ax.set_ylabel('温度 (K)', fontsize=12, fontweight='bold')
        ax.set_xlabel('反应器长度 (m)', fontsize=12, fontweight='bold')

        # 子图内部图例（清晰显示参数值）
        ax.legend(
            loc='upper left', bbox_to_anchor=(1.02, 1.02),
            title=param_info[param_name]['name'],
            frameon=True, facecolor='white', framealpha=0.9
        )

    # 全局标题
    fig.suptitle(
        '管式反应器温度分布参数敏感性分析',
        fontsize=20, fontweight='bold', y=0.95
    )

    # 底部说明
    fig.text(
        0.5, 0.01,
        '注：不同颜色代表不同参数值，同参数下颜色越深表示参数值越大',
        ha='center', fontsize=10, alpha=0.8
    )

    return fig


# ----------------------------------------------------------
# 主程序（执行分析流程）
# ----------------------------------------------------------
def main():
    start_time = time.time()
    print("管式反应器温度分布分析")
    print(f"Numba加速: {'已启用' if numba_available else '未安装，已禁用'}")
    print("=" * 60)

    # 初始化配置
    config = ReactorConfig()
    print("1. 已加载基准参数")
    print(f"   反应器长度: {config.base_params['L']} m")
    print(f"   流速: {config.base_params['u']} m/s")
    print(f"   入口温度: {config.base_params['T_j']} K")

    # 生成扫描范围
    param_ranges = config.get_parameter_ranges(num_points=10)
    print("\n2. 参数扫描范围 (每参数10个点):")
    for k, v in param_ranges.items():
        print(f"   {k}: {v[0]:.2e} ~ {v[-1]:.2e}")

    # 执行并行扫描
    scan_results_list = []
    for key in ['Ea', 'k0', 'delta_H']:
        scan_results_list.append(scan_parameter(key, config, param_ranges[key]))

    # 保存配置
    config.save_config("last_config.json")

    # 绘制可视化
    print("\n3. 绘制温度曲线图...")
    fig_combined = plot_combined_temperature_curves(scan_results_list, figsize=(18, 6))
    plt.savefig("combined_temperature_curves.png", dpi=300, bbox_inches='tight')
    plt.show()

    # 统计耗时
    total_time = time.time() - start_time
    print("\n" + "=" * 60)
    print(f"程序运行完成，总耗时: {total_time:.2f} 秒")
    print(f"配置已保存到: last_config.json")


if __name__ == "__main__":
    main()