import math
import numpy as np
from scipy.optimize import differential_evolution, minimize
from scipy.integrate import solve_ivp
from matplotlib import pyplot as plt


class FlowReactor:
    def __init__(self):
        # 反应器参数
        self.diameter = 0.005  # 反应器直径 (m)
        self.length = 200  # 反应器长度 (m)
        self.heat_trans_coef = 26  # 传热系数 (W/m²/K)
        self.cooling_temp = 40 + 273.15  # 冷却温度 (K)
        self.density = 1600  # 密度 (kg/m³)
        self.scp = 1280  # 比热容 (J/kg/K)
        self.conc = 0.37  # 初始浓度 (mol/L)
        self.reaction_temp = 40 + 273.15  # 入口温度 (K)
        self.kinetic_a = 24891593  # 指前因子
        self.kinetic_e = 50753  # 活化能 (J/mol)
        self.enthalpy_change = -166000# 焓变 (J/mol)
        self.vol_rate = 1875  # 体积流量 (mL/min)

    def solve_temp(self, x_output):
        def reactor_ode(x, y):
            C, T = y
            # 单位换算
            vol_rate_m3_per_s = self.vol_rate * 1e-6 / 60
            v = 4 * vol_rate_m3_per_s / (math.pi * self.diameter  ** 2)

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
        return sol.t, sol.y[1]


# 实验数据处理
x_data_raw = [1, 14, 28, 42, 56, 70, 84, 106, 128, 150, 172, 194, 216, 258, 300, 342, 404, 466]
temp_data_raw = [27.1, 38.099998, 36.200001, 32.100002, 29.4, 27.300001, 25.599998,
                 23.699999, 23, 22.300001, 21.9, 21.700001, 21.5, 21.200001, 21.1, 21.1, 21, 21.299999]

x_data = np.array(x_data_raw) / 100  # 厘米转米
temp_data = np.array(temp_data_raw) + 273.15  # 摄氏转开尔文


def objective(theta, x_data, temp_data):
    reactor = FlowReactor()
    reactor.kinetic_a = theta[0]
    reactor.kinetic_e = theta[1]
    reactor.enthalpy_change = theta[2]
    _, T_sim = reactor.solve_temp(x_data)
    return np.sum((T_sim - temp_data)  ** 2)

if __name__ == '__main__':
        # 参数边界设置
        bounds = [
            (1e3, 1e7),  # 指前因子 A
            (1000, 300000),  # 活化能 E (J/mol)
            (-400000, -10000)  # 焓变 ΔH (J/mol)
        ]

        # 第一步：差分进化全局优化
        de_result = differential_evolution(
            objective,
            bounds,
            args=(x_data, temp_data),
            strategy='best1bin',
            maxiter=50,
            popsize=10,
            mutation=(0.5, 1),
            recombination=0.7,
            tol=0.1,
            seed=42
        )
        print("差分进化优化结果:")
        print(f"A = {de_result.x[0]:.3e} 1/s")
        print(f"E = {de_result.x[1]:.1f} J/mol")
        print(f"ΔH = {de_result.x[2]:.1e} J/mol")

        # 第二步：局部优化精修
        local_result = minimize(
            objective,
            de_result.x,
            args=(x_data, temp_data),
            method='powell',
            bounds=bounds,
            options={'maxiter': 1000}
        )
        print("\n局部优化结果:")
        print(f"A = {local_result.x[0]:.3e} 1/s")
        print(f"E = {local_result.x[1]:.1f} J/mol")
        print(f"ΔH = {local_result.x[2]:.1e} J/mol")

        # 最终结果可视化
        reactor = FlowReactor()
        reactor.kinetic_a = local_result.x[0]
        reactor.kinetic_e = local_result.x[1]
        reactor.enthalpy_change = local_result.x[2]

        x_sim = np.linspace(0, reactor.length, 100)
        _, T_sim = reactor.solve_temp(x_sim)

        plt.figure(figsize=(10, 6))
        # plt.scatter(x_data, temp_data, s=80, label='Experimental Data', zorder=3)
        plt.plot(x_sim, T_sim, 'r--', label='Optimized Model', lw=2)
        plt.xlabel("Reactor Length (m)", fontsize=12)
        plt.ylabel("Temperature (K)", fontsize=12)
        plt.legend()
        plt.grid(alpha=0.3)
        plt.tight_layout()
        plt.show()