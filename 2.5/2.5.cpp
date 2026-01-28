#include<bits/stdc++.h>
using namespace std;

random_device rd;
mt19937 gen(rd());

double generate_normal(double mean, double stddev) {
    normal_distribution<>dist(mean, stddev);
    return dist(gen);
}
double generate_uniform(double min_val, double max_val) {
    uniform_real_distribution<> dist(min_val, max_val);
    return dist(gen);
}
int epsilon_greedy(const vector<double>& Q, double epsilon) {
    if (generate_uniform(0.0, 1.0) < epsilon)
        return static_cast<int>(generate_uniform(0.0, 1.0) * Q.size());
    else
        return distance(Q.begin(), max_element(Q.begin(), Q.end()));
}

int main() {
    const int kArms = 10;
    const int kSteps = 10000;
    const double kEpsilon = 0.1;
    const double kAlpha = 0.1;

    vector<double>q_true(kArms, 0.0);

    vector<double>Q_sample_avg(kArms, 0.0);
    vector<double>Q_const_step(kArms, 0.0);

    vector<int>N(kArms, 0);

    vector<double>Rewards_sample_avg(kSteps, 0);
    vector<double>Rewards_const_step(kSteps, 0.0);

    vector<bool>optimal_sample_avg(kSteps, 0);
    vector<bool>optimal_const_step(kSteps, 0);

    for (int step = 0;step < kSteps;step++) {
        for (int i = 0;i < kArms;i++) {
            q_true[i] += generate_normal(0.0, 0.01);
        }
        int optimal_action = distance(q_true.begin(), max_element(q_true.begin(), q_true.end()));

        int action_sample = epsilon_greedy(Q_sample_avg, kEpsilon);
        double reward_sample = q_true[action_sample];

        N[action_sample]++;
        double step_size = 1.0 / N[action_sample];
        Q_sample_avg[action_sample] += step_size * (reward_sample - Q_sample_avg[action_sample]);

        Rewards_sample_avg[step] = reward_sample;
        optimal_sample_avg[step] = (action_sample == optimal_action);

        //----------------------------------------------
        int action_const = epsilon_greedy(Q_const_step, kEpsilon);
        double reward_const = q_true[action_const];

        Q_const_step[action_const] += kAlpha * (reward_const - Q_const_step[action_const]);

        Rewards_const_step[step] = reward_const;
        optimal_const_step[step] = (action_const == optimal_action);

        if ((step + 1) % 1000 == 0) {
            cout << "Step" << step + 1 << "/" << kSteps
                << "- Sample Avg Reward: " << reward_sample
                << ", Const Step Reward: " << reward_const << endl;
        }
    }
    double avg_reward_sample = 0.0;
    double avg_reward_const = 0.0;
    double avg_optimal_sample = 0.0;
    double avg_optimal_const = 0.0;

    int last_steps = 1000;
    for (int i = kSteps - last_steps;i < kSteps;i++) {
        avg_reward_const += Rewards_sample_avg[i];
        avg_reward_const += Rewards_const_step[i];
        avg_optimal_sample += static_cast<double>(optimal_sample_avg[i]);
        avg_optimal_const += static_cast<double>(optimal_const_step[i]);
    }

    avg_reward_sample /= last_steps;
    avg_reward_const /= last_steps;
    avg_optimal_sample /= last_steps;
    avg_optimal_const /= last_steps;

    cout << "\n=== 实验结果 ===" << endl;
    cout << "采样平均方法（最后" << last_steps << "步）:" << endl;
    cout << "  平均奖励: " << avg_reward_sample << endl;
    cout << "  选择最优动作的比例: " << avg_optimal_sample * 100 << "%" << endl;

    cout << "\n常数步长方法（α=" << kAlpha << "，最后" << last_steps << "步）:" << endl;
    cout << "  平均奖励: " << avg_reward_const << endl;
    cout << "  选择最优动作的比例: " << avg_optimal_const * 100 << "%" << endl;

    // 5. 将结果保存到文件，用于绘制图表
    ofstream out_file("experiment_results.csv");
    out_file << "Step,Sample_Avg_Reward,Const_Step_Reward,Sample_Avg_Optimal,Const_Step_Optimal" << endl;

    // 为了绘图，我们可以每10步记录一次（避免数据点太多）
    for (int step = 0; step < kSteps; step += 10) {
        // 计算滑动窗口平均值（平滑曲线）
        double window_sample = 0.0;
        double window_const = 0.0;
        double window_opt_sample = 0.0;
        double window_opt_const = 0.0;
        int window_size = min(100, kSteps - step);

        for (int i = step; i < step + window_size && i < kSteps; i++) {
            window_sample += Rewards_sample_avg[i];
            window_const += Rewards_const_step[i];
            window_opt_sample += optimal_sample_avg[i];
            window_opt_const += optimal_const_step[i];
        }

        window_sample /= window_size;
        window_const /= window_size;
        window_opt_sample /= window_size;
        window_opt_const /= window_size;

        out_file << step << ","
            << window_sample << ","
            << window_const << ","
            << window_opt_sample << ","
            << window_opt_const << endl;
    }

    out_file.close();
    cout << "\n结果已保存到 experiment_results.csv" << endl;
    cout << "可以使用Python或Excel绘制图表进行分析" << endl;


    return 0;
}