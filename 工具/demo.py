import numpy as np
import matplotlib.pyplot as plt
import matplotlib
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D

# ================= 1️⃣ 严格字体与排版配置 =================
config = {
    "font.family": ['Times New Roman', 'SimSun'],
    "axes.unicode_minus": False,
    "mathtext.fontset": "stix",
    "font.size": 10.5,
    "axes.linewidth": 1.0,
    "figure.dpi": 300,
    "savefig.dpi": 600,
}
plt.rcParams.update(config)

# ================= 2️⃣ 尺寸定义 (单位：英寸) =================
FIG_SIZE = (7.09, 3.2)

# ================= 自定义色系 =================
colors = {
    'primary': '#2C3E50',    # 主线
    'secondary': '#3498DB',  # Baseline填充
    'accent1': '#E74C3C',    # 红色
    'accent2': '#2ECC71',    # 绿色
    'accent3': '#F39C12',    # 橙色
    'gradient_start': '#3498DB',
    'gradient_end': '#2C3E50',
}

gradient_cmap = LinearSegmentedColormap.from_list(
    'custom_gradient',
    [colors['gradient_start'], colors['secondary'], colors['gradient_end']]
)

# ================= 轨迹数据 =================
x = np.linspace(0, 10, 500)
y = 0.9 * np.sin(0.6 * x) + 0.1 * np.sin(3 * x)

# ================= 创建图形 =================
fig, axes = plt.subplots(1, 2, figsize=FIG_SIZE)
fig.patch.set_facecolor('white')

# 调整边距
plt.subplots_adjust(top=0.85, bottom=0.20, left=0.05, right=0.98, wspace=0.15)

# =========================================================
# 左图：Baseline (探索范围较小)
# =========================================================
ax = axes[0]
ax.set_facecolor('#FAFAFA')

# 1. 渐变填充 (范围窄：0.05 - 0.3)
x_fill = np.linspace(0, 10, 200)
y_fill = 0.9 * np.sin(0.6 * x_fill)
for i in np.linspace(0.05, 0.3, 15):
    ax.fill_between(
        x_fill, y_fill - i, y_fill + i,
        color=colors['secondary'],
        alpha=0.02 + i / 20,
        edgecolor='none'
    )

# 2. 主轨迹线
ax.plot(x, y, color=colors['primary'], lw=1.5, zorder=10)

# 3. 关键点标记
highlight_points = [2, 5, 8]
for point in highlight_points:
    idx = np.argmin(np.abs(x - point))
    ax.plot(x[idx], y[idx], 'o',
            markersize=4,
            markerfacecolor='white',
            markeredgecolor=colors['primary'],
            markeredgewidth=1.0,
            zorder=15)

ax.set_title("Baseline: Standard Dropout ($p=0$)",
             fontsize=10.5, fontweight='bold', pad=10)

ax.set_xlim(-0.5, 10.5)
ax.set_ylim(-2, 2)
ax.set_xticks([])
ax.set_yticks([])
ax.grid(True, alpha=0.05, linestyle='-', linewidth=0.5)
for spine in ax.spines.values():
    spine.set_linewidth(0.8)
    spine.set_color('#555555')

# =========================================================
# 右图：Proposed (探索范围显著增大)
# =========================================================
ax = axes[1]
ax.set_facecolor('#FAFAFA')

# 1. 渐变不确定性区域 (范围显著扩大：0.1 - 0.85)
# 修改点：将上限从之前的 0.4 提升到 0.85，并移除了指数压缩，使宽度线性扩展
for i in np.linspace(0.1, 0.85, 25):
    ax.fill_between(
        x_fill,
        y_fill - i,      # 直接使用 i，不进行压缩
        y_fill + i,
        color=gradient_cmap(i / 0.85),
        # 调整 alpha 让边缘更柔和，中心更实
        alpha=0.015 + 0.02 * (1 - i / 0.85),
        edgecolor='none'
    )

# 2. 主轨迹线
ax.plot(x, y, color=colors['primary'], lw=1.5, zorder=10)

# 3. 条件 Dropout 箭头 (位置调整以适应更宽的区域)
dropout_positions = [2.5, 6.5]
for i, px in enumerate(dropout_positions):
    py = 0.9 * np.sin(0.6 * px)
    # 箭头向外指得更远一点，暗示探索边界外扩
    ax.annotate(
        "",
        xy=(px + 0.6, py + 0.9), xytext=(px, py), # 终点坐标拉远
        arrowprops=dict(
            arrowstyle="fancy,head_length=0.5,head_width=0.4,tail_width=0.15",
            lw=0, color=colors['accent3'],
            connectionstyle="arc3,rad=0.2", alpha=0.9
        ),
        zorder=20
    )

# 4. Lambda 约束符号
lambda_positions = [4.2, 8.2]
for px in lambda_positions:
    py = 0.9 * np.sin(0.6 * px)
    # 双箭头稍微拉长，适应变宽的区域
    ax.annotate(
        "",
        xy=(px, py - 0.6), xytext=(px, py + 0.6), # 拉长箭头范围
        arrowprops=dict(arrowstyle="<|-|>", lw=1.2, color=colors['accent1'], shrinkA=0, shrinkB=0),
        zorder=20
    )
    ax.text(px + 0.3, py, r"$\lambda$", fontsize=12, fontweight='bold',
            color=colors['accent1'], ha='left', va='center', zorder=25)

ax.set_title("Proposed: Conditional Dropout + Constraints",
             fontsize=10.5, fontweight='bold', pad=10)

ax.set_xlim(-0.5, 10.5)
ax.set_ylim(-2, 2)
ax.set_xticks([])
ax.set_yticks([])
ax.grid(True, alpha=0.05, linestyle='-', linewidth=0.5)
for spine in ax.spines.values():
    spine.set_linewidth(0.8)
    spine.set_color('#555555')

# ================= 3️⃣ 全局装饰与输出 =================

legend_elements = [
    Line2D([0], [0], color=colors['primary'], lw=1.5, label='专家轨迹 '),
    Line2D([0], [0], marker='o', color='w', markerfacecolor='white',
           markeredgecolor=colors['primary'], markersize=5, label='关键状态 '),
    Line2D([0], [0], color=colors['accent3'], lw=2, label='条件扰动 '), # 图例文字微调暗示含义
    Line2D([0], [0], color=colors['accent1'], lw=1.5, label='对偶约束 '),
]

fig.legend(handles=legend_elements,
           loc='lower center',
           ncol=4,
           frameon=False,
           fontsize=9,
           columnspacing=1.5,
           bbox_to_anchor=(0.5, 0.02))

plt.savefig('clean_trajectory_comparison_wider.png',
            dpi=600,
            bbox_inches='tight',
            facecolor='white',
            edgecolor='none')

plt.show()