import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit

# 反应速率方程
def reaction_rate(T, C, A, Ea):
    R = 8.314  # 气体常数 (J/(mol*K))
    k = A * np.exp(-Ea / (R * T))
    return k * C

# 放热速率
def heat_release_rate(T, C, A, Ea, delta_H):
    return -delta_H * reaction_rate(T, C, A, Ea)

# 移热速率
def heat_removal_rate(T, T_cooling):
    U = 100  # 总传热系数 (W/(m^2*K))
    A_area = 1  # 传热面积 (m^2)
    return U * A_area * (T - T_cooling)

# 能量平衡方程
def energy_balance(T, C0, T_cooling, A, Ea, delta_H):
    C = C0  # 假设反应物浓度恒定
    dT_dx = (heat_release_rate(T, C, A, Ea, delta_H) - heat_removal_rate(T, T_cooling)) / (1000 * 1)  # 假设密度和比热容为常数
    return dT_dx

# 欧拉方法求解常微分方程
def euler_method(x, C0, T0, T_cooling, A, Ea, delta_H):
    T = np.zeros_like(x)
    T[0] = T0
    for i in range(1, len(x)):
        dx = x[i] - x[i - 1]
        dT_dx = energy_balance(T[i - 1], C0, T_cooling, A, Ea, delta_H)
        T[i] = T[i - 1] + dT_dx * dx
    return T

# 实验数据
x = np.array([0, 0.25, 0.50, 1, 2, 3, 4.5, 6])
T = np.array([313, 316, 318, 317, 315, 314, 313, 313])

# 初始猜测值
initial_guess = [1e6, 80e3, -100e3]  # A, Ea, delta_H

# 拟合参数
def fit_function(x, A, Ea, delta_H):
    C0 = 1
    T0 = T[0]
    T_cooling = 290
    return euler_method(x, C0, T0, T_cooling, A, Ea, delta_H)

popt, pcov = curve_fit(fit_function, x, T, p0=initial_guess)
A_fit, Ea_fit, delta_H_fit = popt

# 绘制拟合曲线
x_fit = np.linspace(0, 6, 100)
C0 = 1
T0 = T[0]
T_cooling = 290
T_fit = euler_method(x_fit, C0, T0, T_cooling, A_fit, Ea_fit, delta_H_fit)

plt.scatter(x, T, label='Experimental Data', color='red')
plt.plot(x_fit, T_fit, label='Fitted Curve', color='blue')
plt.xlabel('Tube Length (m)')
plt.ylabel('Temperature (K)')
plt.legend()
plt.show()

print(f"Fitted A: {A_fit}")
print(f"Fitted Ea: {Ea_fit} J/mol")
print(f"Fitted delta_H: {delta_H_fit} J/mol")