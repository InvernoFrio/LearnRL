import numpy as np
import matplotlib.pyplot as plt
import matplotlib

# 设置中文字体
matplotlib.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS']
matplotlib.rcParams['axes.unicode_minus'] = False

def load_corrected_data():
    """从修正后的文件加载数据"""
    # 加载值函数数据
    value_data = np.loadtxt('value_function_corrected.txt')
    states_v = value_data[:, 0].astype(int)
    values = value_data[:, 1]
    
    # 加载策略数据
    policy_data = np.loadtxt('policy_corrected.txt')
    states_p = policy_data[:, 0].astype(int)
    policies = policy_data[:, 1].astype(int)
    
    return states_v, values, states_p, policies

def plot_corrected_results(states_v, values, states_p, policies, p_head):
    """绘制修正后的结果"""
    plt.figure(figsize=(15, 10))
    
    # 1. 值函数图（获胜概率）
    plt.subplot(2, 2, 1)
    plt.plot(states_v, values, 'b-', linewidth=2, marker='o', markersize=4)
    plt.axhline(y=1.0, color='r', linestyle='--', alpha=0.5, label='最大值=1')
    plt.axhline(y=0.0, color='r', linestyle='--', alpha=0.5)
    plt.xlabel('资本（美元）')
    plt.ylabel('获胜概率 V(s)')
    plt.title(f'赌徒问题：状态价值函数 (p={p_head})')
    plt.grid(True, alpha=0.3)
    plt.legend()
    
    # 2. 策略图
    plt.subplot(2, 2, 2)
    plt.stem(states_p, policies, linefmt='b-', markerfmt='bo')
    plt.xlabel('资本（美元）')
    plt.ylabel('最优下注额')
    plt.title(f'赌徒问题：最优策略 (p={p_head})')
    plt.grid(True, alpha=0.3)
    
    # 3. 值函数分布直方图
    plt.subplot(2, 2, 3)
    plt.hist(values, bins=20, color='skyblue', edgecolor='black', alpha=0.7)
    plt.axvline(x=0.5, color='r', linestyle='--', label='中间值=0.5')
    plt.xlabel('获胜概率')
    plt.ylabel('状态数量')
    plt.title('值函数分布')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # 4. 策略分布直方图
    plt.subplot(2, 2, 4)
    non_zero = policies[1:-1]  # 排除终止状态
    non_zero = non_zero[non_zero > 0]  # 只考虑正下注
    plt.hist(non_zero, bins=20, color='lightgreen', edgecolor='black', alpha=0.7)
    plt.xlabel('下注额')
    plt.ylabel('状态数量')
    plt.title('下注额分布（非零）')
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('gambler_corrected_results.png', dpi=300, bbox_inches='tight')
    plt.show()
    
def plot_comparison():
    """绘制修正前后的对比图"""
    # 加载旧数据（如果有）
    try:
        old_value_data = np.loadtxt('value_function.txt')
        old_states = old_value_data[:, 0].astype(int)
        old_values = old_value_data[:, 1]
        
        old_policy_data = np.loadtxt('policy.txt')
        old_policies = old_policy_data[:, 1].astype(int)
    except:
        print("未找到旧数据，仅显示修正后结果")
        return
    
    # 加载新数据
    new_states, new_values, _, new_policies = load_corrected_data()
    
    plt.figure(figsize=(14, 8))
    
    # 值函数对比
    plt.subplot(2, 2, 1)
    plt.plot(old_states, old_values, 'r--', linewidth=2, label='修正前 (有错误)')
    plt.plot(new_states, new_values, 'b-', linewidth=2, label='修正后 (正确)')
    plt.axhline(y=1.0, color='g', linestyle=':', alpha=0.5, label='理论最大值')
    plt.xlabel('资本（美元）')
    plt.ylabel('值函数')
    plt.title('值函数对比')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # 值函数差值
    plt.subplot(2, 2, 2)
    # 对齐两个数组（假设状态相同）
    diff = new_values - old_values[:len(new_values)]
    plt.bar(new_states, diff, alpha=0.6)
    plt.axhline(y=0, color='r', linewidth=1)
    plt.xlabel('资本（美元）')
    plt.ylabel('值函数差值 (新-旧)')
    plt.title('值函数差值')
    plt.grid(True, alpha=0.3)
    
    # 策略对比
    plt.subplot(2, 2, 3)
    plt.plot(old_states, old_policies, 'r--', linewidth=2, label='修正前')
    plt.plot(new_states, new_policies, 'b-', linewidth=2, label='修正后')
    plt.xlabel('资本（美元）')
    plt.ylabel('下注额')
    plt.title('策略对比')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # 策略差值
    plt.subplot(2, 2, 4)
    diff_policy = new_policies - old_policies[:len(new_policies)]
    plt.bar(new_states, diff_policy, alpha=0.6)
    plt.axhline(y=0, color='r', linewidth=1)
    plt.xlabel('资本（美元）')
    plt.ylabel('策略差值 (新-旧)')
    plt.title('策略差值')
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('gambler_comparison.png', dpi=300, bbox_inches='tight')
    plt.show()

def analyze_corrected_results(values, policies):
    """分析修正后的结果"""
    print("=" * 60)
    print("赌徒问题结果分析 (修正后)")
    print("=" * 60)
    
    # 基本统计
    print(f"\n1. 值函数统计:")
    print(f"   最小值: {np.min(values):.6f}")
    print(f"   最大值: {np.max(values):.6f}")
    print(f"   平均值: {np.mean(values):.6f}")
    print(f"   中位数: {np.median(values):.6f}")
    
    # 验证值函数范围
    if np.max(values) > 1.0 + 1e-6:
        print(f"   ⚠️ 警告：值函数最大值超过1.0！")
    else:
        print(f"   ✓ 值函数范围正确 [0, 1]")
    
    # 关键状态分析
    print(f"\n2. 关键状态分析:")
    key_states = [0, 25, 50, 75, 100]
    for s in key_states:
        v = values[s]
        a = policies[s]
        print(f"   资本{s:3d}: 获胜概率={v:.4f}, 下注额={a}")
    
    # 策略分析
    print(f"\n3. 策略分析:")
    total_states = len(policies) - 2  # 排除终止状态
    zero_bet = np.sum(policies[1:-1] == 0)
    small_bet = np.sum((policies[1:-1] > 0) & (policies[1:-1] <= 5))
    medium_bet = np.sum((policies[1:-1] > 5) & (policies[1:-1] <= 20))
    large_bet = np.sum(policies[1:-1] > 20)
    
    print(f"   总状态数: {total_states}")
    print(f"   不下注状态: {zero_bet} ({zero_bet/total_states*100:.1f}%)")
    print(f"   小下注状态 (1-5): {small_bet} ({small_bet/total_states*100:.1f}%)")
    print(f"   中下注状态 (6-20): {medium_bet} ({medium_bet/total_states*100:.1f}%)")
    print(f"   大下注状态 (>20): {large_bet} ({large_bet/total_states*100:.1f}%)")
    
    # 理论验证
    print(f"\n4. 理论验证:")
    print(f"   当p={0.4}<0.5时，保守策略可能更优")
    print(f"   值函数应单调递增：{np.all(np.diff(values) >= -1e-6)}")

def main():
    """主函数"""
    p_head = 0.40
    
    print("赌徒问题分析 (修正版)")
    print("=" * 60)
    
    # 加载数据
    print("\n加载修正后的数据...")
    states_v, values, states_p, policies = load_corrected_data()
    
    # 绘制结果
    print("\n绘制结果图...")
    plot_corrected_results(states_v, values, states_p, policies, p_head)
    
    # 绘制对比图
    print("\n绘制修正前后对比图...")
    plot_comparison()
    
    # 分析结果
    print("\n分析修正后的结果...")
    analyze_corrected_results(values, policies)
    
    print("\n" + "=" * 60)
    print("所有分析完成！")
    print("生成的图像:")
    print("  - gambler_corrected_results.png: 修正后结果")
    print("  - gambler_comparison.png: 修正前后对比")

if __name__ == "__main__":
    main()