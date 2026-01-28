#include <iostream>
#include <vector>
#include <cmath>
#include <algorithm>
#include <iomanip>
#include <fstream>

using namespace std;

// 常量定义
const int MAX_CARS = 20;          // 每个地点最大车辆数
const int MAX_MOVE = 5;           // 最大移动车辆数
const double RENT_REWARD = 10.0;  // 租车收益（每辆车）
const double MOVE_COST = 2.0;     // 移动成本（每辆车）
const double GAMMA = 0.9;         // 折扣因子 - 关键修正！

// 泊松分布的lambda参数
const double LAMBDA_RENT_A = 3.0;
const double LAMBDA_RENT_B = 4.0;
const double LAMBDA_RETURN_A = 3.0;
const double LAMBDA_RETURN_B = 2.0;

// 截断泊松分布的最大值（确保覆盖99.9%的概率）
const int POISSON_MAX = 10;

// 计算泊松分布概率质量函数
double poisson_prob(double lambda, int k) {
    if (k < 0) return 0.0;
    return exp(-lambda) * pow(lambda, k) / tgamma(k + 1);
}

// 预计算泊松分布概率
vector<vector<double>> precompute_poisson() {
    vector<vector<double>> poisson_probs(4, vector<double>(POISSON_MAX + 1, 0.0));

    double lambdas[4] = { LAMBDA_RENT_A, LAMBDA_RENT_B, LAMBDA_RETURN_A, LAMBDA_RETURN_B };

    for (int i = 0; i < 4; i++) {
        for (int k = 0; k <= POISSON_MAX; k++) {
            poisson_probs[i][k] = poisson_prob(lambdas[i], k);
        }
    }

    return poisson_probs;
}

// 预计算转移概率和期望收益
void precompute_transitions(const vector<vector<double>>& poisson_probs,
    vector<vector<double>>& trans_prob_A,
    vector<vector<double>>& trans_prob_B,
    vector<double>& exp_rent_A,
    vector<double>& exp_rent_B) {

    // 初始化数组
    trans_prob_A.resize(MAX_CARS + 1, vector<double>(MAX_CARS + 1, 0.0));
    trans_prob_B.resize(MAX_CARS + 1, vector<double>(MAX_CARS + 1, 0.0));
    exp_rent_A.resize(MAX_CARS + 1, 0.0);
    exp_rent_B.resize(MAX_CARS + 1, 0.0);

    // 计算地点A的转移概率和期望收益
    for (int start = 0; start <= MAX_CARS; start++) {
        double total_prob = 0.0;
        for (int rent = 0; rent <= POISSON_MAX; rent++) {
            double prob_rent = poisson_probs[0][rent];
            if (prob_rent < 1e-7) continue;

            for (int ret = 0; ret <= POISSON_MAX; ret++) {
                double prob_return = poisson_probs[2][ret];
                if (prob_return < 1e-7) continue;

                double prob = prob_rent * prob_return;
                total_prob += prob;

                // 实际租出数量
                int actual_rent = min(rent, start);

                // 收益贡献
                exp_rent_A[start] += prob * actual_rent * RENT_REWARD;

                // 计算结束时的车辆数
                int remaining = start - actual_rent;
                int end_cars = min(remaining + ret, MAX_CARS);
                if (end_cars < 0) end_cars = 0;

                // 转移概率贡献
                trans_prob_A[start][end_cars] += prob;
            }
        }

        // 归一化
        if (total_prob > 0) {
            exp_rent_A[start] /= total_prob;
            for (int end = 0; end <= MAX_CARS; end++) {
                trans_prob_A[start][end] /= total_prob;
            }
        }
    }

    // 计算地点B的转移概率和期望收益
    for (int start = 0; start <= MAX_CARS; start++) {
        double total_prob = 0.0;
        for (int rent = 0; rent <= POISSON_MAX; rent++) {
            double prob_rent = poisson_probs[1][rent];
            if (prob_rent < 1e-7) continue;

            for (int ret = 0; ret <= POISSON_MAX; ret++) {
                double prob_return = poisson_probs[3][ret];
                if (prob_return < 1e-7) continue;

                double prob = prob_rent * prob_return;
                total_prob += prob;

                // 实际租出数量
                int actual_rent = min(rent, start);

                // 收益贡献
                exp_rent_B[start] += prob * actual_rent * RENT_REWARD;

                // 计算结束时的车辆数
                int remaining = start - actual_rent;
                int end_cars = min(remaining + ret, MAX_CARS);
                if (end_cars < 0) end_cars = 0;

                // 转移概率贡献
                trans_prob_B[start][end_cars] += prob;
            }
        }

        // 归一化
        if (total_prob > 0) {
            exp_rent_B[start] /= total_prob;
            for (int end = 0; end <= MAX_CARS; end++) {
                trans_prob_B[start][end] /= total_prob;
            }
        }
    }
}

// 策略评估（使用迭代法）
void policy_evaluation(vector<vector<double>>& V,
    const vector<vector<int>>& policy,
    const vector<vector<double>>& trans_prob_A,
    const vector<vector<double>>& trans_prob_B,
    const vector<double>& exp_rent_A,
    const vector<double>& exp_rent_B) {

    const double THETA = 0.01;  // 收敛阈值
    double delta;
    int eval_iter = 0;

    do {
        delta = 0.0;
        eval_iter++;

        // 创建价值函数副本用于同步更新
        vector<vector<double>> V_old = V;

        // 遍历所有状态
        for (int x = 0; x <= MAX_CARS; x++) {
            for (int y = 0; y <= MAX_CARS; y++) {
                int a = policy[x][y];

                // 计算移动后的车辆数
                int x_start = x - a;
                int y_start = y + a;

                // 边界检查
                if (x_start < 0) x_start = 0;
                if (x_start > MAX_CARS) x_start = MAX_CARS;
                if (y_start < 0) y_start = 0;
                if (y_start > MAX_CARS) y_start = MAX_CARS;

                // 计算即时收益期望
                double reward = exp_rent_A[x_start] + exp_rent_B[y_start] - MOVE_COST * abs(a);

                // 计算期望下一状态价值
                double expected_next_value = 0.0;
                for (int x_end = 0; x_end <= MAX_CARS; x_end++) {
                    for (int y_end = 0; y_end <= MAX_CARS; y_end++) {
                        expected_next_value += trans_prob_A[x_start][x_end]
                            * trans_prob_B[y_start][y_end]
                            * V_old[x_end][y_end];
                    }
                }

                // 新价值（关键：添加折扣因子）
                double new_v = reward + GAMMA * expected_next_value;

                // 更新delta
                delta = max(delta, abs(new_v - V_old[x][y]));

                // 更新价值函数
                V[x][y] = new_v;
            }
        }

        // 调试输出：每10次评估迭代打印一次delta
        if (eval_iter % 10 == 0) {
            cout << "    策略评估迭代 " << eval_iter << "，delta = " << delta << endl;
        }

    } while (delta > THETA);

    cout << "    策略评估完成，共 " << eval_iter << " 次迭代，最终 delta = " << delta << endl;
}

// 策略改进
bool policy_improvement(vector<vector<int>>& policy,
    const vector<vector<double>>& V,
    const vector<vector<double>>& trans_prob_A,
    const vector<vector<double>>& trans_prob_B,
    const vector<double>& exp_rent_A,
    const vector<double>& exp_rent_B) {

    bool policy_changed = false;

    // 遍历所有状态
    for (int x = 0; x <= MAX_CARS; x++) {
        for (int y = 0; y <= MAX_CARS; y++) {
            int old_action = policy[x][y];
            double best_value = -1e100;
            int best_action = old_action;

            // 遍历所有可能的动作
            int min_move = max(-MAX_MOVE, -y);  // 不能从B移出比y更多的车
            int max_move = min(MAX_MOVE, x);    // 不能从A移出比x更多的车

            for (int a = min_move; a <= max_move; a++) {
                int x_start = x - a;
                int y_start = y + a;

                // 边界检查
                x_start = max(0, min(MAX_CARS, x_start));
                y_start = max(0, min(MAX_CARS, y_start));

                // 计算即时收益期望
                double reward = exp_rent_A[x_start] + exp_rent_B[y_start] - MOVE_COST * abs(a);

                // 计算期望下一状态价值
                double expected_next_value = 0.0;
                for (int x_end = 0; x_end <= MAX_CARS; x_end++) {
                    for (int y_end = 0; y_end <= MAX_CARS; y_end++) {
                        expected_next_value += trans_prob_A[x_start][x_end]
                            * trans_prob_B[y_start][y_end]
                            * V[x_end][y_end];
                    }
                }

                // Q值（关键：添加折扣因子）
                double q_value = reward + GAMMA * expected_next_value;

                // 更新最佳动作
                if (q_value > best_value) {
                    best_value = q_value;
                    best_action = a;
                }
            }

            // 检查策略是否改变
            if (best_action != old_action) {
                policy[x][y] = best_action;
                policy_changed = true;
            }
        }
    }

    return policy_changed;
}

int main() {
    cout << "杰克租车问题 - 策略迭代算法（修正版）" << endl;
    cout << "==================================" << endl;
    cout << "折扣因子 γ = " << GAMMA << endl;

    // 步骤1：预计算泊松分布概率
    cout << "\n1. 预计算泊松分布概率..." << endl;
    auto poisson_probs = precompute_poisson();

    // 步骤2：预计算转移概率和期望收益
    cout << "2. 预计算转移概率和期望收益..." << endl;
    vector<vector<double>> trans_prob_A, trans_prob_B;
    vector<double> exp_rent_A, exp_rent_B;
    precompute_transitions(poisson_probs, trans_prob_A, trans_prob_B, exp_rent_A, exp_rent_B);

    // 步骤3：初始化策略和价值函数
    cout << "3. 初始化策略和价值函数..." << endl;
    vector<vector<double>> V(MAX_CARS + 1, vector<double>(MAX_CARS + 1, 0.0));
    vector<vector<int>> policy(MAX_CARS + 1, vector<int>(MAX_CARS + 1, 0));

    // 步骤4：策略迭代
    cout << "\n4. 开始策略迭代..." << endl;
    int iteration = 0;
    bool policy_stable;

    do {
        iteration++;
        cout << "\n--- 策略迭代第 " << iteration << " 轮 ---" << endl;

        // 策略评估
        cout << "  开始策略评估..." << endl;
        policy_evaluation(V, policy, trans_prob_A, trans_prob_B, exp_rent_A, exp_rent_B);

        // 策略改进
        cout << "  开始策略改进..." << endl;
        policy_stable = !policy_improvement(policy, V, trans_prob_A, trans_prob_B, exp_rent_A, exp_rent_B);

        cout << "  策略" << (policy_stable ? "稳定" : "已改变") << endl;

        // // 防止无限循环
        // if (iteration > 50) {
        //     cout << "警告：超过50次迭代，强制停止！" << endl;
        //     break;
        // }

    } while (!policy_stable);

    // 步骤5：输出结果
    cout << "\n策略在 " << iteration << " 次迭代后收敛。" << endl;

    // 输出部分结果
    cout << "\n最优策略前20x20部分（从A移动到B的车辆数）：" << endl;
    for (int x = 0; x < 20; x++) {
        for (int y = 0; y < 20; y++) {
            cout << setw(3) << policy[x][y] << " ";
        }
        cout << endl;
    }

    cout << "\n价值函数前20x20部分：" << endl;
    for (int x = 0; x < 20; x++) {
        for (int y = 0; y < 20; y++) {
            cout << setw(8) << fixed << setprecision(2) << V[x][y] << " ";
        }
        cout << endl;
    }

    // 保存完整结果
    ofstream value_file("value_function_corrected.txt");
    ofstream policy_file("policy_corrected.txt");

    if (value_file.is_open() && policy_file.is_open()) {
        for (int x = 0; x <= MAX_CARS; x++) {
            for (int y = 0; y <= MAX_CARS; y++) {
                value_file << V[x][y] << " ";
                policy_file << policy[x][y] << " ";
            }
            value_file << endl;
            policy_file << endl;
        }
        value_file.close();
        policy_file.close();
        cout << "\n完整结果已保存到文件。" << endl;
    }

    return 0;
}