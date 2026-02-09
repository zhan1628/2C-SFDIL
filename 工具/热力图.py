import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np
import io

# 原始数据
data = """Algorithm,Peak Score,Final Score,Success Rate (%),Stability (Std),Smoothness (Std)
2C-SFDIL (coefficient type Trig),737.376074,705.465005,92.172009,24.200662,40.619930
2C-SFDIL (lambda 2 0),730.894539,702.322908,91.361817,28.930668,37.497879
2C-SFDIL (noising type Trig),725.874042,677.244347,90.734255,36.510650,67.289310
2C-SFDIL (droutput 0 45),714.213832,688.756763,89.276729,21.324140,68.475341
2C-SFDIL (train dt 0 2),710.655578,689.087114,88.831947,17.470808,36.322732
2C-SFDIL (train rollout steps 10),710.122748,667.804713,88.765343,78.930545,52.506284
2C-SFDIL (train rollout steps 6),709.859322,680.842245,88.732415,26.695069,59.056682
2C-SFDIL (lambda 1 5),692.647139,664.173876,86.580892,43.155465,51.107935
2C-SFDIL (trajectory penalty coeff 0),677.071559,648.917618,84.633945,24.209601,56.266863
2C-SFDIL (train rollout steps 1),673.318989,631.758704,84.164874,87.215597,78.420409"""

df = pd.read_csv(io.StringIO(data))

# --- 精简名字并识别基线 ---
def simplify_name(name):
    name = name.replace('2C-SFDIL (', '').replace(')', '')
    if 'coefficient type Trig' in name: return 'Trig 系数 (最优)'
    if 'noising type Trig' in name: return 'Trig 噪声'
    if 'train rollout steps' in name: return 'Rollout: ' + name.split()[-1]
    if 'trajectory penalty coeff 0' in name: return '无轨迹惩罚 (劣)'
    if 'train dt 0 2' in name: return '步长 dt: 0.2'
    if 'lambda 2 0' in name: return 'λ: 2.0'
    if 'lambda 1 5' in name: return 'λ: 1.5 (基线)'
    if 'droutput' in name: return 'Dropout: 0.45'
    return name

df['Algorithm'] = df['Algorithm'].apply(simplify_name)

# 翻译列名
column_mapping = {
    'Final Score': '最终得分',
    'Success Rate (%)': '成功率 (%)',
    'Stability (Std)': '稳定性 ↓',
    'Smoothness (Std)': '平滑度 ↓'
}
df_cn = df.rename(columns=column_mapping)
metrics_cn = list(column_mapping.values())
heatmap_df = df_cn.set_index('Algorithm')[metrics_cn]

# 归一化 (让颜色对比更强烈)
norm_df = heatmap_df.copy()
for col in ['最终得分', '成功率 (%)']:
    norm_df[col] = (norm_df[col] - norm_df[col].min()) / (norm_df[col].max() - norm_df[col].min())
for col in ['稳定性 ↓', '平滑度 ↓']:
    norm_df[col] = (norm_df[col].max() - norm_df[col]) / (norm_df[col].max() - norm_df[col].min())

# 绘图
plt.figure(figsize=(12, 9))
# 使用更鲜明的配色 RdYlGn (红黄绿) 或者 YlGnBu
ax = sns.heatmap(norm_df, annot=heatmap_df, fmt=".2f", cmap="YlGnBu",
                 linewidths=1, linecolor='white', cbar_kws={'label': '性能阶梯 (深蓝色为最佳)'})

# 关键修正：给基线 lambda=1.5 加上醒目的边框
for i, label in enumerate(heatmap_df.index):
    if '基线' in label:
        ax.add_patch(plt.Rectangle((0, i), len(metrics_cn), 1, fill=False, edgecolor='red', lw=4, clip_on=False))

plt.title("SoFlow 消融实验对比图：谁超越了基线 (λ: 1.5)？", fontsize=18, pad=25)
plt.ylabel("实验配置 (精简名)", fontsize=13)
plt.xlabel("评估指标 (↓ 表示数值越小越好)", fontsize=13)

plt.tight_layout()
plt.savefig("soflow_baseline_comparison.png", dpi=300)
print("基线对比热力图生成成功。")