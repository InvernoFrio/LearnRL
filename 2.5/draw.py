import pandas as pd
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['SimHei']  # 用来正常显示中文标签
plt.rcParams['axes.unicode_minus'] = False  # 用来正常显示负号

# 读取数据
data = pd.read_csv('experiment_results.csv')

# 创建图表
plt.figure(figsize=(12, 5))

# 平均奖励对比
plt.subplot(1, 2, 1)
plt.plot(data['Step'], data['Sample_Avg_Reward'], label='采样平均 (1/n)')
plt.plot(data['Step'], data['Const_Step_Reward'], label=f'常数步长 (α=0.1)')
plt.xlabel('训练步数')
plt.ylabel('平均奖励')
plt.title('非平稳问题中的平均奖励对比')
plt.legend()
plt.grid(True)

# 最优动作比例对比
plt.subplot(1, 2, 2)
plt.plot(data['Step'], data['Sample_Avg_Optimal'], label='采样平均 (1/n)')
plt.plot(data['Step'], data['Const_Step_Optimal'], label=f'常数步长 (α=0.1)')
plt.xlabel('训练步数')
plt.ylabel('选择最优动作的比例')
plt.title('非平稳问题中的最优动作选择比例')
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.show()