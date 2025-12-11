import numpy as np
from scipy.optimize import curve_fit
import matplotlib.pyplot as plt


# 定义模型函数
def model_func(data, a, b, n, c):
    x1, x2,x3 = data
    return c*(a * x1+b * x2) * (x3 ** n)


# 输入数据
x1 = np.array([
    149.75,
    149.75,
    149.75,
    149.75,
    149.75,

    42.75,
    42.75,
    42.75,
    42.75,
    42.75,

    33.25,
    33.25,
    33.25,
    33.25,
    33.25,

    41.25,
    41.25,
    41.25,
    41.25,
    41.25,

    87.5,
    87.5,
    87.5,
    87.5,
    87.5

])
x2 = np.array([
4250,
4250,
4250,
4250,
4250,
#DIV/0!
4250,
4250,
4250,
4250,
4250,
#DIV/0!
4250,
4250,
4250,
4250,
4250,
#DIV/0!
4250,
4250,
4250,
4250,
4250,
#DIV/0!,
4250,
4250,
4250,
4250,
4250



])
x3 = np.array([
    3.694700543, 7.389401086, 11.08410163, 14.77880217, 18.47350272,
    6.040819387, 12.08163877, 18.12245816, 24.16327755, 30.20409693,
    5.775414667, 11.55082933, 17.326244, 23.10165867, 28.87707333,
    4.802046291, 9.604092581, 14.40613887, 19.20818516, 24.01023145,
    3.729139885, 7.45827977, 11.18741966, 14.91655954, 18.64569943
])
y = np.array([
    442,
    493,
    588,
    654,
    701,

    197,
    227,
    314,
    388,
    448,

    271,
    335,
    365,
    393,
    439,

    265,
    330,
    409,
    403,
    449,

    333,
    332,
    402,
    456,
    475

])


# 误差评估函数（计算平方和误差SSE）
def calculate_error(params, x1, x2, x3,y):
    y_pred = model_func((x1, x2,x3), *params)
    return np.sum((y_pred - y) ** 2)


# 多次尝试不同初始值，寻找最小误差的拟合结果
def find_best_fit(num_trials=80):
    best_error = float('inf')
    best_params = None
    param_ranges = {
        'a': (0.01, 10),  # a的合理范围
        'b': (0.01, 10),  # a的合理范围
        'n': (0.1, 2.0),  # n的合理范围
        'c': (0.01, 3),  # c的合理范围

    }

    for i in range(num_trials):
        # 随机生成初始值（在合理范围内）
        initial_guess = [
            np.random.uniform(*param_ranges['a']),
            np.random.uniform(*param_ranges['b']),
            np.random.uniform(*param_ranges['n']),
            np.random.uniform(*param_ranges['c'])

        ]

        try:
            # 尝试拟合，增加迭代次数提高收敛概率
            params, cov = curve_fit(
                model_func,
                (x1, x2,x3),
                y,
                p0=initial_guess,
                maxfev=20000,  # 增加迭代次数
                method='trf'  # 鲁棒性更好的优化方法
            )

            # 计算当前拟合的误差
            current_error = calculate_error(params, x1, x2,x3, y)

            # 更新最优结果
            if current_error < best_error:
                best_error = current_error
                best_params = params
                print(f"第{i + 1}次尝试: 误差={current_error:.2f}, 参数={params.round(3)}")

        except (RuntimeError, ValueError):
            # 忽略拟合失败的情况
            continue

    return best_params, best_error


# 执行多次拟合寻找最优解
best_params, min_error = find_best_fit(num_trials=50)

# 验证最优参数
a, b,n, c = best_params
y_fit = model_func((x1, x2,x3), a,b, n, c)
r_squared = 1 - (min_error / np.sum((y - np.mean(y)) ** 2))  # 计算R²值

# 输出最终结果
print("\n===== 最优拟合结果 =====")
print(f"拟合参数: a={a:.2f},b={b:.2f}, n={n:.3f}, c={c:.5f}")
print(f"最小平方和误差(SSE): {min_error:.2f}")
print(f"决定系数(R²): {r_squared:.4f} (越接近1越好)")

# 可视化拟合效果
plt.figure(figsize=(10, 6))
plt.scatter(range(len(y)), y, label='ture', color='blue', alpha=0.6)
plt.scatter(range(len(y_fit)), y_fit, label='sim', color='red', alpha=0.6)
plt.xlabel('数据点索引')
plt.ylabel('值')
plt.title('实际值与拟合值对比')
plt.legend()
plt.grid(True, alpha=0.3)
plt.show()
