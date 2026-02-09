import pandas as pd
import numpy as np
import os
import glob
import re
from pathlib import Path
# [新增] 绘图库
import seaborn as sns
import matplotlib.pyplot as plt

# ==========================================
# 1. 全局配置 (Configuration)
# ==========================================

# 输入/输出路径
CSV_FOLDER = r"C:\Users\10077\Desktop\毕业论文\csv\待处理"
OUTPUT_FILE = "rl_evaluation_metrics_limited.csv"  # 结果保存路径

# 专家基准分数
EXPERT_SCORES = {
    'ball_in_cup_catch': 1000.0,
    'cheetah_run': 800.0,
    'humanoid_stand': 364.0,
    'humanoid_walk': 460.0,
    'walker_walk': 940.0,
    'finger_spin': 980.0,
    'cartpole_swingup': 860.0,
    'hopper_hop': 300.0,
    'Unknown': 1.0
}

# 算法配置
ALGO_ORDER = ['2C-SFDIL', 'SFDIL', 'FDIL', 'DDIL', 'BC', 'DAC']
ALGO_KEYWORDS = {
    '2C-SFDIL': ['2c-slowdisc'],
    'SFDIL': ['slowdisc'],
    'FDIL': ['flow'],
    'DDIL': ['smiling'],
    'BC': ['bc_'],
    'DAC': ['dac']
}

# 评估参数
PEAK_WINDOW_PCT = 0.05
FINAL_WINDOW_PCT = 0.15
SMOOTH_WINDOW_PCT = 0.10

# [核心修改] 任务步数限制配置
# 如果任务不在列表中，将使用 DEFAULT_MAX_STEPS
DEFAULT_MAX_STEPS = 350000

TASK_STEPS_MAP = {
    'ball_in_cup_catch': 40000,  # 可以在此处修改具体数值，例如 100000
    'cheetah_run': 350000,  # 可以在此处修改具体数值
    'humanoid_stand': 600000,  # 可以在此处修改具体数值
    'humanoid_walk': 800000,  # 可以在此处修改具体数值
    # 其他任务将自动使用默认值
}


# ==========================================
# 2. 辅助函数：时间解析器
# ==========================================

def parse_duration_str(t_val):
    """
    解析时间字符串，支持 '1h48m37s' 或 纯秒数
    返回：秒数 (float)
    """
    if pd.isna(t_val):
        return np.nan

    # 如果已经是数字，直接返回
    if isinstance(t_val, (int, float)):
        return float(t_val)

    t_str = str(t_val).strip()

    # 尝试解析 '1h48m37s' 格式
    h_match = re.search(r'(\d+)h', t_str)
    m_match = re.search(r'(\d+)m', t_str)
    s_match = re.search(r'(\d+)s', t_str)

    # 如果匹配到了 h/m/s 中的任何一个，进行计算
    if h_match or m_match or s_match:
        seconds = 0
        if h_match: seconds += int(h_match.group(1)) * 3600
        if m_match: seconds += int(m_match.group(1)) * 60
        if s_match: seconds += int(s_match.group(1))
        return seconds

    # 尝试直接转换为数字 (可能是字符串格式的秒数)
    try:
        return float(t_str)
    except ValueError:
        return np.nan


# ==========================================
# 3. 核心指标计算函数
# ==========================================

def calculate_metrics(series, step_series, time_series, expert_score, max_steps_limit):
    """
    新增参数: max_steps_limit (当前任务的最大步数限制)
    """
    if series.empty or step_series.empty:
        return None

    # 1. 步数过滤 (使用传入的 max_steps_limit)
    mask = step_series <= max_steps_limit
    series = series[mask]
    step_series = step_series[mask]

    # 同步过滤时间序列
    if time_series is not None and len(time_series) == len(mask):
        time_series = time_series[mask]

    if series.empty:
        return None

    total_steps = len(step_series)
    max_step = step_series.max()

    # --- Metric 1: Peak Performance ---
    top_k = max(1, int(total_steps * PEAK_WINDOW_PCT))
    peak_score = series.nlargest(top_k).mean()

    # --- Metric 2: Final Performance ---
    final_zone_mask = step_series >= (1.0 - FINAL_WINDOW_PCT) * max_step
    final_zone_data = series[final_zone_mask]

    if not final_zone_data.empty:
        final_score = final_zone_data.mean()
        stability = final_zone_data.std()
    else:
        final_score = np.nan
        stability = np.nan

    # --- Metric 3: Success Rate ---
    success_rate = (peak_score / expert_score) * 100

    # --- Metric 4: Smoothness ---
    window_size = max(1, int(total_steps * SMOOTH_WINDOW_PCT))
    trend = series.rolling(window=window_size, center=True, min_periods=1).mean()
    noise = (series - trend).std()

    # --- Metric 5: Time Efficiency (智能解析) ---
    total_time_hours = np.nan
    if time_series is not None and not time_series.empty:
        # 应用解析函数
        seconds_series = time_series.apply(parse_duration_str)

        # 获取有效时间范围
        valid_seconds = seconds_series.dropna()
        if not valid_seconds.empty:
            max_val = valid_seconds.max()
            min_val = valid_seconds.min()

            # 判断是否为 Unix 时间戳 (> 1990年)
            if max_val > 631152000:
                total_seconds = max_val - min_val
            else:
                # 假设是相对时间 (Runtime)
                total_seconds = max_val

            total_time_hours = total_seconds / 3600.0

    return {
        'Peak Score': peak_score,
        'Final Score': final_score,
        'Success Rate (%)': success_rate,
        'Stability (Std)': stability,
        'Smoothness (Std)': noise,
        'Time (Hours)': total_time_hours,
        'Max Steps Used': max_steps_limit  # 记录实际使用的步数限制
    }


# ==========================================
# 4. [新增] 热力图生成功能
# ==========================================

def simplify_name_for_plot(name):
    """
    根据参考代码逻辑简化算法名称，用于热力图展示
    """
    # 移除基础前缀和括号
    name = name.replace('2C-SFDIL (', '').replace(')', '')

    # 根据关键词进行映射 (参考你的示例)
    if 'coefficient type Trig' in name: return 'Trig 系数'
    if 'noising type Trig' in name: return 'Trig 噪声'
    if 'train rollout steps' in name: return 'Rollout: ' + name.split()[-1]
    if 'trajectory penalty coeff 0' in name: return '无轨迹惩罚'
    if 'train dt' in name: return '步长 dt: ' + name.split()[-1]
    if 'lambda' in name:
        # 处理 lambda 2 0 -> λ: 2.0
        parts = name.split()
        if len(parts) >= 3:
            return f"λ: {parts[-2]}.{parts[-1]}"
        return name
    if 'droutput' in name or 'dropout' in name:
        parts = name.split()
        if len(parts) >= 2:
            return f"Dropout: {parts[-2]}.{parts[-1]}"
        return 'Dropout'

    return name


def generate_task_heatmap(result_df, output_folder=r"C:\Users\10077\Desktop\毕业论文\图片"):
    """
    为每个任务生成单独的热力图
    """
    # 设置中文字体，防止乱码 (优先尝试 Windows 常见字体)
    plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS', 'sans-serif']
    plt.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题

    # 按任务分组绘图
    tasks = result_df['Task'].unique()

    for task_name in tasks:
        print(f"正在生成热力图: {task_name} ...")

        # 筛选该任务的数据
        df_task = result_df[result_df['Task'] == task_name].copy()

        if df_task.empty:
            continue

        # 简化名称
        df_task['Algorithm_Short'] = df_task['Algorithm'].apply(simplify_name_for_plot)

        # 准备绘图数据
        # 映射列名为中文 (参考示例)
        col_map = {
            'Final Score': '最终得分',
            'Success Rate (%)': '成功率 (%)',
            'Stability (Std)': '稳定性 ↓',
            'Smoothness (Std)': '平滑度 ↓'
        }

        # 确保这些列存在
        valid_cols = [c for c in col_map.keys() if c in df_task.columns]
        valid_cols_cn = [col_map[c] for c in valid_cols]

        # 设置索引并重命名列
        heatmap_df = df_task.set_index('Algorithm_Short')[valid_cols].rename(columns=col_map)

        # 数据归一化 (Normalization)
        norm_df = heatmap_df.copy()
        for col in heatmap_df.columns:
            min_val = heatmap_df[col].min()
            max_val = heatmap_df[col].max()

            # 防止除以零
            if max_val == min_val:
                norm_df[col] = 0.5
            else:
                if '↓' in col:
                    # 越小越好：最大值变为0，最小值变为1
                    norm_df[col] = (max_val - heatmap_df[col]) / (max_val - min_val)
                else:
                    # 越大越好：最大值变为1，最小值变为0
                    norm_df[col] = (heatmap_df[col] - min_val) / (max_val - min_val)

        # 绘图
        plt.figure(figsize=(12, 0.8 * len(heatmap_df) + 2))  # 根据行数动态调整高度
        ax = sns.heatmap(norm_df, annot=heatmap_df, fmt=".2f", cmap="YlGnBu",
                         linewidths=1, linecolor='white',
                         cbar_kws={'label': '性能阶梯 (深蓝色为最佳)'})

        # 给基线或特定重要行加边框 (模糊匹配)
        # 这里的逻辑是：如果名字里包含 '1.5' (通常是基线) 或者就是纯算法名，加框
        for i, label in enumerate(heatmap_df.index):
            is_baseline = False
            if '1.5' in label and 'λ' in label: is_baseline = True
            if label.strip() == 'SFDIL': is_baseline = True

            if is_baseline:
                ax.add_patch(plt.Rectangle((0, i), len(heatmap_df.columns), 1,
                                           fill=False, edgecolor='red', lw=4, clip_on=False))

        plt.title(f"任务性能对比: {task_name}", fontsize=16, pad=20)
        plt.ylabel("算法变体", fontsize=12)
        plt.xlabel("评估指标", fontsize=12)
        plt.tight_layout()

        # 保存图片
        safe_task_name = re.sub(r'[^\w\-_\. ]', '_', task_name)
        save_path = os.path.join(output_folder, f"heatmap_{safe_task_name}.png")

        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        plt.close()  # 关闭画布释放内存
        print(f"   └─ 已保存: {save_path}")


# ==========================================
# 5. 主处理流程
# ==========================================

def process_files():
    all_results = []
    # 尝试多种路径模式，防止 windows 路径问题
    csv_files = glob.glob(os.path.join(CSV_FOLDER, "*.csv"))

    print(f"\n🚀 开始处理... 找到 {len(csv_files)} 个 CSV 文件")
    print(f"⚠️ 注意: 将根据任务类型应用不同的步数限制")
    print(f"   默认限制: {DEFAULT_MAX_STEPS}")
    print(f"   特定配置: {TASK_STEPS_MAP}")
    print("-" * 100)

    for file_path in csv_files:
        file_name = os.path.basename(file_path)

        try:
            df = pd.read_csv(file_path)
            df.columns = df.columns.str.strip()

            # --- 尝试寻找时间列 (不区分大小写) ---
            time_col = None
            potential_time_cols = ['runtime', 'relative time', 'wall time', 'time', 'duration']

            for col in df.columns:
                for potential in potential_time_cols:
                    if potential in col.lower():
                        time_col = col
                        break
                if time_col: break

            # --- 任务识别 ---
            current_task = 'Unknown'
            # 优先匹配文件名
            for task in EXPERT_SCORES:
                if task != 'Unknown' and task in file_name.lower():
                    current_task = task
                    break
            # 如果文件名没有，尝试匹配列名
            if current_task == 'Unknown':
                cols_str = " ".join(df.columns).lower()
                for task in EXPERT_SCORES:
                    if task != 'Unknown' and task in cols_str:
                        current_task = task
                        break
            expert_val = EXPERT_SCORES.get(current_task, 1.0)

            # --- [核心修改] 获取当前任务的步数限制 ---
            current_max_steps = TASK_STEPS_MAP.get(current_task, DEFAULT_MAX_STEPS)

            # --- 寻找 Step 列 ---
            step_cols = [c for c in df.columns if 'step' in c.lower()]
            if not step_cols: continue
            step_col = step_cols[0]
            df[step_col] = pd.to_numeric(df[step_col], errors='coerce')

            # --- 遍历算法 ---
            for algo in ALGO_ORDER:
                keywords = ALGO_KEYWORDS[algo]

                # 1. 收集所有匹配的列
                matching_cols = []
                for col in df.columns:
                    c_lower = col.lower()
                    if any(kw in c_lower for kw in
                           keywords) and 'reward' in c_lower and 'min' not in c_lower and 'max' not in c_lower:
                        # 排除冲突关键词
                        if algo == 'FDIL' and 'slow' in c_lower: continue
                        if algo == 'SFDIL' and '2c-' in c_lower: continue

                        matching_cols.append(col)

                # 2. 遍历所有找到的列进行计算
                for target_col in matching_cols:
                    data = df[[step_col, target_col]].dropna()

                    # 提取对应的时间数据
                    time_data = None
                    if time_col:
                        time_data = df.loc[data.index, time_col]

                    # [调用修改] 传入 current_max_steps
                    metrics = calculate_metrics(data[target_col], data[step_col], time_data, expert_val,
                                                current_max_steps)

                    if metrics:
                        # 3. 尝试提取后缀区分不同变体
                        clean_col_name = target_col.split(' - ')[0]

                        variant_suffix = clean_col_name
                        for kw in keywords:  # 移除算法关键词
                            variant_suffix = re.sub(kw, '', variant_suffix, flags=re.IGNORECASE)
                        variant_suffix = re.sub(current_task, '', variant_suffix, flags=re.IGNORECASE)  # 移除任务名
                        variant_suffix = re.sub(r'[_\W]+', ' ', variant_suffix).strip()  # 移除多余符号

                        # 如果有独特的后缀，就加到算法名后面
                        display_algo_name = algo
                        if len(variant_suffix) > 1:  # 长度大于1才认为有意义
                            display_algo_name = f"{algo} ({variant_suffix})"

                        metrics.update({'Task': current_task, 'Algorithm': display_algo_name, 'File': file_name})
                        all_results.append(metrics)

                        time_str = f"{metrics['Time (Hours)']:.2f}h" if pd.notna(metrics['Time (Hours)']) else "N/A"
                        print(
                            f"[{current_task[:15]:<15}] {display_algo_name:<20} | Peak: {metrics['Peak Score']:6.1f} | Final: {metrics['Final Score']:6.1f} | Time: {time_str} | Limit: {current_max_steps}")

        except Exception as e:
            print(f"❌ 处理文件 {file_name} 出错: {e}")

    if all_results:
        result_df = pd.DataFrame(all_results)
        cols = ['Task', 'Algorithm', 'Peak Score', 'Final Score', 'Success Rate (%)', 'Stability (Std)',
                'Smoothness (Std)', 'Time (Hours)', 'Max Steps Used', 'File']
        # 确保列存在再排序
        cols = [c for c in cols if c in result_df.columns]

        # 结果排序
        result_df = result_df[cols].sort_values(by=['Task', 'Peak Score'], ascending=[True, False])

        result_df.to_csv(OUTPUT_FILE, index=False)
        print("-" * 100)
        print(f"✅ 处理完成！结果已保存至: {OUTPUT_FILE}")

        # [修改] 不再使用 .head(10)，而是打印所有数据
        print(f"\n=== 最终摘要 (Total {len(result_df)} Rows) ===")
        # 使用 to_string() 确保所有行都被打印出来，不会被省略
        print(result_df.to_string(index=False))

        # [新增] 生成热力图
        print("\n🎨 开始绘制热力图...")
        # 确保保存路径与CSV相同，或者在当前目录
        generate_task_heatmap(
            result_df,
            output_folder=r"C:\Users\10077\Desktop\毕业论文\图片"
        )
        print("✅ 所有热力图绘制完成！")


if __name__ == "__main__":
    process_files()