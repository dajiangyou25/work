import math
from matplotlib import pyplot as plt

LENGTH = 6  # m 管总长度
DIAMETER = 0.025  # m 管直径
DENSITY = 1154.344  # kg/m^3    物料密度
SCP = 1974.3  # J/kg/K  比热容
Q_R = 132000  # J/kg    比放热量-反应
Q_D = 753378  # J/kg    比放热量-分解
HM_R = 125560  # J/mol  焓变-反应
HM_D = 716622  # J/mol  焓变-分解
KINETIC_E_R = 79540*1000  # J/mol   反应活化能
KINETIC_A_R = math.exp(15.782)  # s^-1   反应
KINETIC_E_D = 90970
KINETIC_A_D = math.exp(16.126)
R = 8.314
U = 150  # W/m^-2/K^-1   # 换热系数
TEMP_INIT = 160  # °C   夹套温度
TIME = 123 * 60  # s convertion rate = 0.9999999
FLOW_RATE = math.pi * math.pow(DIAMETER / 2, 2) * LENGTH / TIME  # m^3/s，根据停留时间和管长度计算
CONC = 1214  # mol/m^3  物料浓度

print(FLOW_RATE)

def model(x, z, theta):
    T, C = z
    A, Ea, H = theta
    dTdt = 1 / (DENSITY * FLOW_RATE * SCP) * (A * math.exp(-KINETIC_E_R / R / T) * C * H - U * 4 / d * (T - Tj))/ u
    dCdt = A * math.exp(-KINETIC_E_R / R / T) * C
    return [dTdt, dCdt]


def func_derivative(x, y):
    """
    温度随转化率关系
    :param x: 转化率
    :param y:
    :return:
    """
    heat_release = Q_R * DENSITY * KINETIC_A_R * math.exp(-KINETIC_E_R / R / (y + 273.15)) * (1 - x)
    heat_remove = 4 * U * (TEMP_INIT - y) / DIAMETER
    factor = 4 * FLOW_RATE * DENSITY * SCP / math.pi / math.pow(DIAMETER, 2)
    return (heat_release + heat_remove) / factor

def el_solve(init_temp):
    # 欧拉法
    t = [0]
    c_r = [CONC]
    c_d = [0]
    y_r = [150]
    y_d = [150]
    h = 1  # s  时间步
    c_min = 0.01 * CONC
    h_max = 7200
    y_factor = DENSITY * DIAMETER * SCP

    while c_r[-1] > c_min and h < h_max:
        k_r = KINETIC_A_R * math.exp(-KINETIC_E_R / R / (y_r[-1] + 273.15)) # 目标反应速率 k*
        k_d = KINETIC_A_D * math.exp(-KINETIC_E_D / R / (y_d[-1] + 273.15)) # 分解反应速率
        t_next = t[-1] + h  # 时间
        # 温度
        # 温度 = 上一步温度 + （时间步）(反应热 = 体积*浓度*焓变 - 移热 = A * deltaT) / 热容
        y_r_next = y_r[-1] + h * (HM_R * DIAMETER * k_r * c_r[-1] + 4 * U * (init_temp - y_r[-1])) / y_factor
        y_d_next = y_d[-1] + h * (HM_R * DIAMETER * k_r * c_r[-1] + HM_D * DIAMETER * k_d * (CONC - c_r[-1] - c_d[-1]) + 4 * U * (init_temp - y_d[-1])) / y_factor
        # 浓度
        c_r_next = c_r[-1] - h * k_r * c_r[-1]
        c_d_next = c_d[-1] + h * k_d * (CONC - c_r[-1] - c_d[-1])
        # 存结果
        t.append(t_next)
        y_r.append(y_r_next)
        y_d.append(y_d_next)
        c_r.append(c_r_next)
        c_d.append(c_d_next)
    x = [ti / t[-1] * LENGTH for ti in t]
    # 画图
    plt.plot(x, y_r)
    plt.plot(x, y_d)
    plt.show()
    print('yield: %.2f' % (100 * c_d[-1] / (CONC - c_r[-1])))
    with open('./results/%d.txt' % init_temp, 'w') as f:
        f.write('length(m)\ttime(s)\ttemp R(°C)\ttemp D(°C)\tConc R(mol/m^3)\tConc D(mol/m^3)\n')
        for i in range(len(x)):
            f.write('%.6f\t%.6f\t%.6f\t%.6f\t%.6f\t%.6f\n' % (x[i], t[i], y_r[i], y_d[i], c_r[i], c_d[i]))


if __name__ == '__main__':
    # 模拟不同夹套温度条件下
    for temp in [150]:
        el_solve(temp)
