#include <iostream>
#include <vector>
#include <algorithm>
#include <iomanip>
#include <cmath>
#include <fstream>

using namespace std;

const int MAX_MONEY = 100;        // 目标金额
const double GAMMA = 1.0;      // 赌徒问题使用γ=1
const double THETA = 1e-9;        // 收敛阈值
const double P_HEAD = 0.9;       // 硬币正面概率

int main() {
    // 初始化值函数和策略
    vector<double> V(MAX_MONEY + 1, 0.0);
    vector<int> policy(MAX_MONEY + 1, 0);

    // 设置终止状态
    V[0] = 0.0;
    V[MAX_MONEY] = 1.0;  // 注意：这里是1.0，因为是终止状态的奖励

    double delta;
    int iterations = 0;

    cout << "赌徒问题（p=" << P_HEAD << "）值迭代求解" << endl;
    cout << "======================================" << endl;

    // 值迭代主循环
    do {
        delta = 0.0;
        vector<double> old_V = V;  // 同步更新

        // 遍历所有非终止状态（1到99）
        for (int s = 1; s < MAX_MONEY; s++) {
            double best_value = -1.0;
            int best_action = 0;

            // 遍历所有可能的投注额（从1到min(s, MAX_MONEY-s)）
            for (int a = 1; a <= min(s, MAX_MONEY - s); a++) {
                // for (int a = min(s, MAX_MONEY - s); a >= 1; a--) {
                double q_value = 0.0;

                int win_state = s + a;
                if (win_state == MAX_MONEY) {
                    // 达到目标：只有即时奖励，没有未来价值
                    q_value += P_HEAD * 1.0;
                }
                else {
                    // 未达到目标：继续游戏
                    q_value += P_HEAD * (GAMMA * old_V[win_state]);
                }

                // 失败的情况
                int lose_state = s - a;
                q_value += (1.0 - P_HEAD) * (GAMMA * old_V[lose_state]);

                // 更新最优值
                if (q_value > best_value + 1e-10) {
                    best_value = q_value;
                    best_action = a;
                }
            }

            // 检查是否应该不下注
            if (old_V[s] > best_value) {
                best_value = old_V[s];
                best_action = 0;
            }

            // 更新值函数和策略
            V[s] = best_value;
            policy[s] = best_action;

            // 更新最大变化量
            delta = max(delta, fabs(old_V[s] - V[s]));
        }

        iterations++;

    } while (delta > THETA);

    // 输出结果到控制台
    cout << "值迭代完成，共 " << iterations << " 次迭代" << endl;

    // 验证值函数范围
    double min_v = *min_element(V.begin(), V.end());
    double max_v = *max_element(V.begin(), V.end());
    cout << "值函数范围: [" << min_v << ", " << max_v << "]" << endl;

    // 输出结果到文件
    ofstream value_file("value_function_corrected.txt");
    ofstream policy_file("policy_corrected.txt");

    if (value_file.is_open() && policy_file.is_open()) {
        for (int s = 0; s <= MAX_MONEY; s++) {
            value_file << s << " " << fixed << setprecision(6) << V[s] << endl;
            policy_file << s << " " << policy[s] << endl;
        }
        value_file.close();
        policy_file.close();
        cout << "结果已保存到 value_function_corrected.txt 和 policy_corrected.txt" << endl;
    }

    return 0;
}