import matplotlib.pyplot as plt
import numpy as np

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['Noto Sans CJK JP']
plt.rcParams['axes.unicode_minus'] = False

# 定义数据
months = [str(i) for i in range(1, 13)]  # 1-12月
values_2024 = [29, 17, 26, 31, 24, 32, 32, 18, 10, 12, 18, 14]  # 2024年数据
values_2025 = [16, 20, 18, 26, 20, 20, 25, 18, 44, 38, 0, 0]  # 2025年数据，10月更新为38，缺失值设为0

# 创建图表
fig, ax = plt.subplots(figsize=(12, 6))

# 设置柱状图位置
x = np.arange(len(months))
width = 0.35

# 绘制柱状图 - 使用红蓝配色
bars1 = ax.bar(x - width/2, values_2024, width, label='2024年', color='#FF6B6B')  # 红色
bars2 = ax.bar(x + width/2, values_2025, width, label='2025年', color='#4D96FF')  # 蓝色

# 设置图表标题和标签
ax.set_title('RC：2025年前10个月与2024年相比', fontsize=16)  # 修改标题
ax.set_xlabel('月份')
ax.set_ylabel('数值')
ax.set_xticks(x)
ax.set_xticklabels(months)
ax.legend(loc='upper right')

# 设置y轴范围
ax.set_ylim(0, 50)
ax.set_yticks(range(0, 51, 10))

# 在柱子上添加数值标签
for bar in bars1:
    height = bar.get_height()
    if height > 0:
        ax.annotate(f'{int(height)}',
                    xy=(bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 3),
                    textcoords="offset points",
                    ha='center', va='bottom')

for bar in bars2:
    height = bar.get_height()
    if height > 0:  # 只标注大于0的柱子
        ax.annotate(f'{int(height)}',
                    xy=(bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 3),
                    textcoords="offset points",
                    ha='center', va='bottom')

# 添加网格线，使图表更易读
ax.grid(True, axis='y', alpha=0.3)

# 保存图片
plt.tight_layout()
img_path = 'rc_comparison_red_blue.png'
plt.savefig(img_path)
print(img_path)