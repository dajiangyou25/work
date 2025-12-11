import math
import numpy as np
from scipy.integrate import solve_ivp
from matplotlib import pyplot as plt


class FlowReactor:
    def __init__(self, heat_trans_coef, kinetic_a, kinetic_e, enthalpy_change):
        # 反应器参数
        self.diameter = 0.004 # 反应器直径 (m)
        self.length = 20 # 反应器长度 (m)
        self.heat_trans_coef = heat_trans_coef  # 传热系数 (W/m²/K)
        self.cooling_temp = -0 + 273.15  # 冷却温度 (K)
        self.density = 890 # 密度 (kg/m³)
        self.scp = 1720  # 比热容 (J/kg/K)
        self.conc = 0.36  # 初始浓度 (mol/L)
        self.reaction_temp = -0 + 273.15  # 入口温度 (K)
        self.kinetic_a = kinetic_a  # 指前因子
        self.kinetic_e = kinetic_e  # 活化能 (J/mol)
        self.enthalpy_change = enthalpy_change  # 焓变 (J/mol)
        self.vol_rate = 110 # 体积流量 (mL/min)

    def solve_temp(self, x_output):
        def reactor_ode(x, y):
            C, T = y
            # 单位换算
            vol_rate_m3_per_s = self.vol_rate * 1e-6 / 60
            v = 4 * vol_rate_m3_per_s / (math.pi * self.diameter ** 2)

            # 反应速率计算
            k = self.kinetic_a * math.exp(-self.kinetic_e / (8.314 * T))
            reaction_rate = k * C * C

            # 控制方程
            dCdx = -reaction_rate / v
            heat_reaction = -1000 * reaction_rate * self.enthalpy_change
            heat_cooling = 4 * self.heat_trans_coef * (T - self.cooling_temp) / self.diameter
            dTdx = (heat_reaction - heat_cooling) / (self.density * self.scp * v)
            return [dCdx, dTdx]

        # 求解ODE
        y0 = [self.conc, self.reaction_temp]
        sol = solve_ivp(reactor_ode, [0, self.length], y0, t_eval=x_output, method='LSODA')
        return sol.t, sol.y[1], sol.y[0]


if __name__ == '__main__':
    # 给定的传热系数和反应参数
    heat_trans_coef = 558 # 传热系数 (W/m²/K)
    kinetic_a = 2826174403    # 指前因子
    kinetic_e = 53782   # 活化能 (J/mol)
    enthalpy_change = -374024   # 焓变 (J/mol)

    # 创建反应器对象
    reactor = FlowReactor(heat_trans_coef, kinetic_a, kinetic_e, enthalpy_change)

    # 生成模拟的位置数据
    x_sim = np.linspace(0, reactor.length, 100)
    _, T_sim,C_c = reactor.solve_temp(x_sim)

    # 绘制温度分布图
    plt.figure(figsize=(10, 6))
    plt.plot(x_sim, T_sim, 'r--', label='Model Temperature', lw=2)
    plt.xlabel("Reactor Length (m)", fontsize=12)
    plt.ylabel("Temperature (K)", fontsize=12)
    # plt.plot(x_sim, C_c, 'r--', label='Model Temperature', lw=2)
    plt.ylabel("Temperature (K))", fontsize=12)
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.show()
