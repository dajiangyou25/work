import numpy as np
from scipy.optimize import curve_fit
from sklearn.metrics import r2_score

# 输入你的数据
x = np.array([
517.3363536,
1034.672707,
1552.009061,
2069.345414,
2586.681768




])

y = np.array([
135,
139,
150,
162,
189




])

# 1️⃣ 对数拟合
def log_func(x, a, b):
    return a * np.log(x) + b

log_params, _ = curve_fit(log_func, x, y)
a_log, b_log = log_params
print(f"对数拟合: y = {a_log:.3f} * ln(x) + {b_log:.3f}")

# 2️⃣ 幂函数拟合
def power_func(x, a, b):
    return a * x**b

power_params, _ = curve_fit(power_func, x, y)
a_pow, b_pow = power_params
print(f"幂函数拟合: y = {a_pow:.3f} * x^{b_pow:.3f}")

# 3️⃣ 多项式拟合（二次、三次）
poly2 = np.polyfit(x, y, 2)
poly3 = np.polyfit(x, y, 3)

print(f"二次多项式: y = {poly2[0]:.6f}*x² + {poly2[1]:.3f}*x + {poly2[2]:.3f}")
print(f"三次多项式: y = {poly3[0]:.8f}*x³ + {poly3[1]:.5f}*x² + {poly3[2]:.3f}*x + {poly3[3]:.2f}")

# 计算R²
r2_log = r2_score(y, log_func(x, *log_params))
r2_pow = r2_score(y, power_func(x, *power_params))
r2_poly2 = r2_score(y, np.polyval(poly2, x))
r2_poly3 = r2_score(y, np.polyval(poly3, x))

print(f"R² (对数): {r2_log:.4f}")
print(f"R² (幂函数): {r2_pow:.4f}")
print(f"R² (二次多项式): {r2_poly2:.4f}")
print(f"R² (三次多项式): {r2_poly3:.4f}")