import pandas as pd
import numpy as np
import os
import glob
import re
import io
import seaborn as sns
import matplotlib.pyplot as plt
from pathlib import Path

# ==========================================
# 0. 环境配置 (防止中文乱码)
# ==========================================
plt.rcParams['font.sans-serif'] = ['SimHei', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False

# ==========================================
# 1. 全局配置 (Configuration)
# ==========================================
CSV_FOLDER = r"C:\Users\10077\Desktop\毕业论文\csv\待处理"
OUTPUT_FILE = "rl_evaluation_metrics_limited.csv"

EXPERT_SCORES = {
    'ball_in_cup_catch': 1000.0, 'cheetah_run': 800.0, 'humanoid_stand': 364.0,
    'humanoid_walk': 460.0, 'walker_walk': 940.0, 'finger_spin': 980.0,
    'cartpole_swingup': 860.0, 'hopper_hop': 300.0, 'Unknown': 1.0
}

ALGO_ORDER = ['2C-SFDIL', 'SFDIL', 'FDIL', 'DDIL', 'BC', 'DAC']
ALGO_KEYWORDS = {
    '2C-SFDIL': ['2c-slowdisc'], 'SFDIL': ['slowdisc'], 'FDIL': ['flow'],
    'DDIL': ['smiling'], 'BC': ['bc_'], 'DAC': ['dac']
}

PEAK_WINDOW_PCT, FINAL_WINDOW_PCT, SMOOTH_WINDOW_PCT = 0.05, 0.15, 0.10
DEFAULT_MAX_STEPS = 350000
TASK_STEPS_MAP = {'ball_in_cup_catch': 40000, 'cheetah_run': 350000, 'humanoid_stand': 600000, 'humanoid_walk': 800000}


# ==========================================
# 2. 核心计算逻辑 (Data Generation)
# ==========================================
def parse_duration_str(t_val):
    if pd.isna(t_val): return np.nan
    if isinstance(t_val, (int, float)): return float(t_val)
    t_str = str(t_val).strip()
    h_match, m_match, s_match = re.search(r'(\d+)h', t_str), re.search(r'(\d+)m', t_str), re.search(r'(\d+)s', t_str)
    if h_match or m_match or s_match:
        seconds = 0
        if h_match: seconds += int(h_match.group(1)) * 3600
        if m_match: seconds += int(m_match.group(1)) * 60
        if s_match: seconds += int(s_match.group(1))
        return seconds
    try:
        return float(t_str)
    except:
        return np.nan


def calculate_metrics(series, step_series, time_series, expert_score, max_steps_limit):
    mask = step_series <= max_steps_limit
    series, step_series = series[mask], step_series[mask]
    if series.empty: return None

    total_steps = len(step_series)
    max_step = step_series.max()
    peak_score = series.nlargest(max(1, int(total_steps * PEAK_WINDOW_PCT))).mean()

    final_zone_mask = step_series >= (1.0 - FINAL_WINDOW_PCT) * max_step
    final_zone_data = series[final_zone_mask]
    final_score, stability = (final_zone_data.mean(), final_zone_data.std()) if not final_zone_data.empty else (
    np.nan, np.nan)

    window_size = max(1, int(total_steps * SMOOTH_WINDOW_PCT))
    trend = series.rolling(window=window_size, center=True, min_periods=1).mean()
    noise = (series - trend).std()

    total_time_hours = np.nan
    if time_series is not None and not time_series.empty:
        seconds_series = time_series.apply(parse_duration_str).dropna()
        if not seconds_series.empty:
            total_time_hours = (
                                   seconds_series.max() - seconds_series.min() if seconds_series.max() > 631152000 else seconds_series.max()) / 3600.0

    return {'Peak Score': peak_score, 'Final Score': final_score, 'Success Rate (%)': (peak_score / expert_score) * 100,
            'Stability (Std)': stability, 'Smoothness (Std)': noise, 'Time (Hours)': total_time_hours,
            'Max Steps Used': max_steps_limit}


def generate_data():
    all_results = []
    csv_files = glob.glob(os.path.join(CSV_FOLDER, "*.csv"))
    print(f"🚀 开始扫描文件... 找到 {len(csv_files)} 个 CSV")

    for file_path in csv_files:
        file_name = os.path.basename(file_path)
        try:
            df = pd.read_csv(file_path)
            df.columns = df.columns.str.strip()
            time_col = next(
                (c for c in df.columns if any(p in c.lower() for p in ['runtime', 'relative time', 'wall time'])), None)

            current_task = next((t for t in EXPERT_SCORES if
                                 t != 'Unknown' and (t in file_name.lower() or t in " ".join(df.columns).lower())),
                                'Unknown')
            expert_val = EXPERT_SCORES.get(current_task, 1.0)
            current_max_steps = TASK_STEPS_MAP.get(current_task, DEFAULT_MAX_STEPS)

            step_col = [c for c in df.columns if 'step' in c.lower()][0]
            df[step_col] = pd.to_numeric(df[step_col], errors='coerce')

            for algo in ALGO_ORDER:
                keywords = ALGO_KEYWORDS[algo]
                matching_cols = [c for c in df.columns if any(kw in c.lower() for kw in
                                                              keywords) and 'reward' in c.lower() and 'min' not in c.lower() and 'max' not in c.lower()]

                for target_col in matching_cols:
                    if (algo == 'FDIL' and 'slow' in target_col.lower()) or (
                            algo == 'SFDIL' and '2c-' in target_col.lower()): continue
                    data = df[[step_col, target_col]].dropna()
                    metrics = calculate_metrics(data[target_col], data[step_col],
                                                df.loc[data.index, time_col] if time_col else None, expert_val,
                                                current_max_steps)
                    if metrics:
                        suffix = re.sub(r'[_\W]+', ' ', re.sub(current_task, '', re.sub('|'.join(keywords), '',
                                                                                        target_col.split(' - ')[0],
                                                                                        flags=re.IGNORECASE),
                                                               flags=re.IGNORECASE)).strip()
                        display_name = f"{algo} ({suffix})" if len(suffix) > 1 else algo
                        metrics.update({'Task': current_task, 'Algorithm': display_name, 'File': file_name})
                        all_results.append(metrics)
        except Exception as e:
            print(f"❌ 出错 {file_name}: {e}")

    if not all_results: return pd.DataFrame()
    res_df = pd.DataFrame(all_results).sort_values(by=['Task', 'Peak Score'], ascending=[True, False])
    res_df.to_csv(OUTPUT_FILE, index=False)
    return res_df


# ==========================================
# 3. 绘图逻辑 (Visualizations)
# ==========================================
def simplify_name(name):
    name = name.replace('2C-SFDIL (', '').replace(')', '')
    mapping = {'coefficient type Trig': 'Trig 系数 (最优)', 'noising type Trig': 'Trig 噪声',
               'trajectory penalty coeff 0': '无轨迹惩罚 (劣)', 'train dt 0 2': '步长 dt: 0.2', 'lambda 2 0': 'λ: 2.0',
               'lambda 1 5': 'λ: 1.5 (基线)', 'droutput': 'Dropout'}
    for k, v in mapping.items():
        if k in name: return v if 'Rollout' not in name else f"Rollout: {name.split()[-1]}"
    return name


def draw_plots(df):
    if df.empty: return
    df = df.copy()
    df['Algorithm'] = df['Algorithm'].apply(simplify_name)

    # --- 图表 1: 消融热力图 ---
    plt.figure(figsize=(12, 8))
    col_map = {'Final Score': '最终得分', 'Success Rate (%)': '成功率 (%)', 'Stability (Std)': '稳定性 ↓',
               'Smoothness (Std)': '平滑度 ↓'}
    df_cn = df.rename(columns=col_map)
    metrics_cn = list(col_map.values())
    heatmap_data = df_cn.set_index('Algorithm')[metrics_cn]

    norm_df = heatmap_data.copy()
    for c in ['最终得分', '成功率 (%)']: norm_df[c] = (norm_df[c] - norm_df[c].min()) / (
                norm_df[c].max() - norm_df[c].min())
    for c in ['稳定性 ↓', '平滑度 ↓']: norm_df[c] = (norm_df[c].max() - norm_df[c]) / (
                norm_df[c].max() - norm_df[c].min())

    ax = sns.heatmap(norm_df, annot=heatmap_data, fmt=".2f", cmap="YlGnBu", linewidths=1,
                     cbar_kws={'label': '性能阶梯'})
    for i, label in enumerate(heatmap_data.index):
        if '基线' in label: ax.add_patch(
            plt.Rectangle((0, i), len(metrics_cn), 1, fill=False, edgecolor='red', lw=4, clip_on=False))

    plt.title("消融实验多指标性能分析热力图", fontsize=16)
    plt.savefig("ablation_heatmap.png", dpi=300, bbox_inches='tight')

    # --- 图表 2: 参数敏感度曲线图 (以 Rollout 为例) ---
    rollout_df = df[df['Algorithm'].str.contains('Rollout')].copy()
    if not rollout_df.empty:
        rollout_df['step_val'] = rollout_df['Algorithm'].str.extract('(\d+)').astype(int)
        rollout_df = rollout_df.sort_values('step_val')

        fig, ax1 = plt.subplots(figsize=(10, 6))
        ax2 = ax1.twinx()
        ax1.plot(rollout_df['step_val'], rollout_df['Final Score'], 'o-', color='tab:blue', lw=2, label='最终得分')
        ax2.plot(rollout_df['step_val'], rollout_df['Stability (Std)'], 's--', color='tab:red', lw=2,
                 label='不稳定性 (Std)')

        ax1.set_xlabel('Rollout Steps', fontsize=12)
        ax1.set_ylabel('Score (Higher is better)', color='tab:blue', fontsize=12)
        ax2.set_ylabel('Std (Lower is better)', color='tab:red', fontsize=12)
        plt.title("关键参数 (Rollout Steps) 对性能与稳定性的影响趋势", fontsize=14)
        plt.grid(True, alpha=0.3)
        plt.savefig("parameter_sensitivity_line.png", dpi=300)

    print("✅ 图表已生成: ablation_heatmap.png, parameter_sensitivity_line.png")


# ==========================================
# 4. 执行入口
# ==========================================
if __name__ == "__main__":
    final_df = generate_data()
    if not final_df.empty:
        print(f"\n=== 最终摘要 (Total {len(final_df)} Rows) ===")
        print(final_df.to_string(index=False))
        draw_plots(final_df)
    else:
        print("⚠️ 未找到有效数据，请检查 CSV 路径。")