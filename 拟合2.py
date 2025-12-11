import math
import numpy as np
import pandas as pd
from scipy.interpolate import interp1d
import matplotlib.pyplot as plt


def simulate_curing(T0, alpha0, dt, total_time, measured_data, phi_c, delta_T_ad_phi0, E_R):
    """
    模拟聚合物固化过程的温度和转化率变化

    参数:
    T0 -- 初始温度 (K)
    alpha0 -- 初始转化率 (0-1)
    dt -- 时间步长 (s)
    total_time -- 总模拟时间 (s)
    measured_data -- 字典格式的实测曲线数据:
        {
            'alpha': [转化率数组],
            'T_phi0': [对应温度数组],
            'beta_phi0': [对应加热速率数组 (K/s)],
            'phi_o': [对应热流率数组]
        }
    phi_c -- 目标热流率
    delta_T_ad_phi0 -- 总绝热温升 (K)
    E_R -- 活化能除以气体常数 (K)

    返回:
    DataFrame -- 包含时间、温度、转化率的模拟结果
    """
    # 创建实测曲线的插值函数
    interp_T = interp1d(measured_data['alpha'], measured_data['T_phi0'],
                        bounds_error=False, fill_value="extrapolate")
    interp_beta = interp1d(measured_data['alpha'], measured_data['beta_phi0'],
                           bounds_error=False, fill_value="extrapolate")
    interp_phi_o = interp1d(measured_data['alpha'], measured_data['phi_o'],
                            bounds_error=False, fill_value="extrapolate")

    # 初始化数组
    num_steps = int(total_time / dt) + 1
    times = np.zeros(num_steps)
    alphas = np.zeros(num_steps)
    temperatures = np.zeros(num_steps)

    # 设置初始值
    times[0] = 0
    temperatures[0] = T0
    alphas[0] = alpha0

    # 迭代计算
    for i in range(1, num_steps):
        current_alpha = alphas[i - 1]
        current_temp = temperatures[i - 1]

        # 从实测曲线获取当前转化率对应的值
        T_phi0 = interp_T(current_alpha)
        beta_phi0 = interp_beta(current_alpha)
        phi_o = interp_phi_o(current_alpha)

        # 防止除零错误
        if np.isclose(phi_o, 0) or np.isclose(phi_c, 0):
            phi_o = max(phi_o, 1e-10)
            phi_c = max(phi_c, 1e-10)

        # 计算ΔT (公式1)
        delta_T = (phi_o / phi_c) * beta_phi0 * math.exp(E_R * (1 / T_phi0 - 1 / current_temp)) * dt

        # 计算Δα (公式2)
        delta_alpha = (phi_c / phi_o) * (1 / delta_T_ad_phi0) * delta_T

        # 更新状态变量 (公式3-4)
        new_alpha = current_alpha + delta_alpha
        new_temp = current_temp + delta_T

        # 应用边界条件
        new_alpha = max(0, min(1.0, new_alpha))  # 转化率限制在0-1之间
        new_temp = max(0, new_temp)  # 温度不能低于0K

        # 保存结果
        alphas[i] = new_alpha
        temperatures[i] = new_temp
        times[i] = times[i - 1] + dt

    # 创建结果DataFrame
    results = pd.DataFrame({
        'Time (s)': times,
        'Temperature (K)': temperatures,
        'Conversion': alphas
    })

    return results


def plot_results(results):
    """绘制模拟结果图表"""
    plt.figure(figsize=(12, 8))

    # 温度-时间图
    plt.subplot(2, 1, 1)
    plt.plot(results['Time (s)'], results['Temperature (K)'], 'b-')
    plt.title('Temperature Profile')
    plt.xlabel('Time (s)')
    plt.ylabel('Temperature (K)')
    plt.grid(True)

    # 转化率-时间图
    plt.subplot(2, 1, 2)
    plt.plot(results['Time (s)'], results['Conversion'], 'r-')
    plt.title('Conversion Progress')
    plt.xlabel('Time (s)')
    plt.ylabel('Conversion (α)')
    plt.ylim(0, 1)
    plt.grid(True)

    plt.tight_layout()
    plt.show()


# 示例用法
if __name__ == "__main__":
    # 实测曲线示例数据（实际应用中应使用实验数据）
    measured_data = {
        'alpha': np.linspace(0, 1, 100),  # 转化率从0到1
        'T_phi0': np.linspace(300, 450, 100),  # 温度从300K到450K
        'beta_phi0': np.concatenate([np.linspace(0, 5, 50), np.linspace(5, 0, 50)]),  # 加热速率
        'phi_o': np.concatenate([np.zeros(25), np.linspace(0, 100, 50), np.linspace(100, 0, 25)])  # 热流率
    }

    # 模拟参数
    T0 = 300  # 初始温度 (K)
    alpha0 = 0  # 初始转化率
    dt = 1  # 时间步长 (s)
    total_time = 300  # 总模拟时间 (s)
    phi_c = 80  # 目标热流率
    delta_T_ad_phi0 = 150  # 总绝热温升 (K)
    E_R = 5000  # E/R值 (K)

    # 运行模拟
    results = simulate_curing(T0, alpha0, dt, total_time, measured_data,
                              phi_c, delta_T_ad_phi0, E_R)

    # 显示最后10个数据点
    print("模拟结果摘要:")
    print(results.tail(10))

    # 绘制结果图表
    plot_results(results)

    # 保存结果到CSV
    results.to_csv('curing_simulation_results.csv', index=False)