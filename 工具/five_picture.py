import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import ScalarFormatter
from matplotlib.lines import Line2D
from pathlib import Path
import math
import yaml
import os
import datetime
import sys
import matplotlib.font_manager as fm
import re  # 导入正则库用于清洗名字


# --- 1. 基础配置与样式处理 ---

def load_config(config_path):
    """加载配置文件"""
    with open(config_path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)


def validate_style_config(style_config):
    """验证字号是否符合硕士论文规范 (8-12pt)"""
    MAX_FONT_SIZE = 14
    keys_to_check = ['font.size', 'axes.titlesize', 'axes.labelsize',
                     'xtick.labelsize', 'ytick.labelsize', 'legend.fontsize']
    for key in keys_to_check:
        clean_key = key.replace('.', '_')
        if clean_key in style_config and style_config[clean_key] > MAX_FONT_SIZE:
            style_config[clean_key] = MAX_FONT_SIZE
    return style_config


def apply_style_config(style_config):
    """应用全局绘图样式 (修复中文乱码，实现英文字体Times+中文字体宋体)"""
    style_config = validate_style_config(style_config)

    # ================= [核心修改] =================
    plt.rcParams['font.family'] = ['Times New Roman', 'SimSun']

    base_font_size = style_config.get('font_size', 10.5)

    plt.rcParams.update({
        'font.size': base_font_size,
        'axes.titlesize': style_config.get('axes_titlesize', base_font_size),
        'axes.labelsize': style_config.get('axes_labelsize', 12),
        'xtick.labelsize': style_config.get('xtick_labelsize', base_font_size),
        'ytick.labelsize': style_config.get('ytick_labelsize', base_font_size),
        'legend.fontsize': style_config.get('legend_fontsize', base_font_size),

        'figure.dpi': 300,
        'savefig.dpi': 600,
        'pdf.fonttype': 42,
        'axes.unicode_minus': False,
        'grid.linestyle': style_config.get('grid_linestyle', '--'),
        'grid.alpha': style_config.get('grid_alpha', 0.1),
        'lines.linewidth': style_config.get('lines_linewidth', 1.0),
        'axes.linewidth': style_config.get('axes_linewidth', 0.8)
    })


def parse_column_info(col_name):
    """解析CSV列名中的算法、任务和指标信息"""
    if ' - ' not in col_name:
        return None, None, None
    prefix_part, metric_raw = col_name.split(' - ')
    prefix_lower = prefix_part.lower()

    algo_map = {
        '2c-slowdisc': '2C-SFDIL',
        'slowdisc': 'SFDIL',
        'flow': 'FDIL',
        'smiling': 'DDIL',
        'bc': 'BC',
        'dac': 'DAC'
    }
    # [修复] 补全任务列表
    valid_tasks = [
        'ball_in_cup_catch', 'cheetah_run', 'humanoid_walk', 'humanoid_stand',
        'cartpole_swingup', 'finger_spin', 'walker_walk', 'hopper_hop'
    ]

    detected_algo = None
    for key in sorted(algo_map.keys(), key=len, reverse=True):
        if prefix_lower.startswith(key):
            detected_algo = algo_map[key]
            break

    detected_task = "Unknown"
    for task in valid_tasks:
        if task in prefix_lower:
            detected_task = task
            break

    metric_name = metric_raw.split('/')[-1].replace('_', ' ').title()
    return detected_algo, detected_task, metric_name


# --- 2. 核心绘图逻辑 ---

def plot_academic_final_version(csv_folder, save_folder, config):
    CM_TO_INCH = 1 / 2.54
    FIGURE_WIDTHS = {'A': 8.5, 'B': 13.5, 'C': 18.0}

    out_path = Path(save_folder)
    out_path.mkdir(parents=True, exist_ok=True)

    TASK_ORDER = [
        'ball_in_cup_catch',
        'cartpole_swingup',
        'finger_spin',
        'cheetah_run',
        'walker_walk',
        'hopper_hop',
        'humanoid_walk',
        'humanoid_stand'
    ]

    def get_file_sort_key(file_path):
        filename = file_path.name.lower()
        for index, task_key in enumerate(TASK_ORDER):
            if task_key in filename:
                return index
        return 999, filename

    csv_files = sorted(Path(csv_folder).glob("*.csv"), key=get_file_sort_key)

    n = len(csv_files)
    if n == 0:
        print("❌ 未找到 CSV 文件")
        return

    custom_titles = []
    print(f"\n检测到 {n} 个数据文件，准备绘图。")
    for i, f in enumerate(csv_files):
        print(f"  {i + 1}. {f.name}")

    sys.stdout.flush()
    user_input = input("\n❓ 是否需要给 (a)(b) 后面加名字 (例如: (a) Cheetah Run)? [y/n]: ").strip().lower()

    if user_input == 'y':
        print("请输入每个子图的标题 (直接回车可跳过):")
        for i in range(n):
            file_name = csv_files[i].name
            title_input = input(f"   图 {chr(97 + i)} (文件: {file_name}): ").strip()
            custom_titles.append(title_input)
    else:
        print("已跳过自定义标题，直接生成。")

    fig_type = config.get('figure_type', 'C')
    target_width_cm = FIGURE_WIDTHS.get(fig_type, 18.0)

    if n <= 3:
        rows, cols = 1, n
    elif n == 4:
        rows, cols = 2, 2
    else:
        cols = 3
        rows = math.ceil(n / cols)

    if n == 8:
        rows, cols = 2, 4

    aspect_ratio_multiplier = 0.75
    if cols >= 3:
        aspect_ratio_multiplier = 0.90
    if rows >= 2:
        aspect_ratio_multiplier += 0.05

    fig_width_inch = target_width_cm * CM_TO_INCH
    fig_height_inch = (fig_width_inch / cols * aspect_ratio_multiplier) * rows

    layout_cfg = config['layout']
    w_space = layout_cfg.get('wspace', 0.25)
    h_space = layout_cfg.get('hspace', 0.45)

    if cols >= 3:
        w_space = 0.35
    if rows >= 2:
        h_space = 0.65

    leg_style = config['legend'].get('style', 'internal')
    bottom_margin = 0.22 if leg_style == 'external' else 0.15
    if rows > 1 and leg_style == 'external':
        bottom_margin += 0.05

    if user_input == 'y':
        bottom_margin += 0.02

    fig, axs = plt.subplots(rows, cols, figsize=(fig_width_inch, fig_height_inch))

    plt.subplots_adjust(
        left=layout_cfg.get('left', 0.1),
        right=layout_cfg.get('right', 0.95),
        bottom=bottom_margin,
        top=layout_cfg.get('top', 0.90),
        wspace=w_space,
        hspace=h_space
    )

    axs = np.atleast_1d(axs).flatten()

    y_cfg = config['y_axis']
    global_normalize_flag = y_cfg.get('normalize', True)
    expert_map = y_cfg.get('expert_performance', {})
    smoothing_config = config['smoothing']

    colors_hex = {
        "2C-SFDIL": "#cc78bc",
        "SFDIL": "#56b4e9",
        "FDIL": "#0173b2",
        "DDIL": "#d55e00",
        "BC": "#de8f05",
        "DAC": "#029e73"
    }

    # 获取步数限制配置 (可能是单个数值，也可能是字典)
    steps_limit_config = config.get('steps_limit', None)

    sub_labels_start = config['sub_labels']['start_char']
    legend_order = ['2C-SFDIL', 'SFDIL', 'FDIL', 'DDIL', 'BC', 'DAC']
    actual_algos_in_data = set()

    base_axis_label_size = 12
    base_tick_label_size = 10.5

    if cols >= 2 or rows >= 2:
        final_axis_label_size = base_axis_label_size - 1.5
        final_tick_label_size = base_tick_label_size - 1.5
    else:
        final_axis_label_size = base_axis_label_size
        final_tick_label_size = base_tick_label_size

    if cols >= 4:
        final_axis_label_size -= 1.0
        final_tick_label_size -= 1.0

    # [新增] 预编译正则，匹配英文括号()和中文括号（）及其内容
    bracket_pattern = r'[\(（].*?[\)）]'

    # ... 之前的代码保持不变 ...

    for idx, file_path in enumerate(csv_files):
        if idx >= len(axs): break

        ax = axs[idx]
        print(f"📄 Processing: {file_path.name}")

        df = pd.read_csv(file_path)
        df.columns = df.columns.str.strip().str.replace('\n', ' ')

        step_candidates = [c for c in df.columns if 'step' in c.lower()]
        step_col = step_candidates[0] if step_candidates else df.columns[0]

        df = df.dropna(subset=[step_col])
        df[step_col] = pd.to_numeric(df[step_col], errors='coerce')

        data_cols = [c for c in df.columns if ' - ' in c and "__" not in c]

        # 智能确定当前文件的任务
        current_file_task = "Unknown"
        for col in data_cols:
            _, t, _ = parse_column_info(col)
            if t != "Unknown":
                current_file_task = t
                break

        current_steps_limit = None
        if isinstance(steps_limit_config, dict):
            current_steps_limit = steps_limit_config.get(current_file_task, steps_limit_config.get('default'))
        else:
            current_steps_limit = steps_limit_config

        is_reward_plot = False
        if data_cols:
            _, _, m_name = parse_column_info(data_cols[0])
            if m_name and any(x in m_name.lower() for x in ['reward', 'score', 'success']):
                is_reward_plot = True

        perform_normalization = global_normalize_flag and is_reward_plot

        current_pi_e = 1.0
        for col in data_cols:
            _, task, _ = parse_column_info(col)
            if task in expert_map:
                current_pi_e = float(expert_map[task])
                break

        has_plot = False
        for col in data_cols:
            algo_label, _, metric_name = parse_column_info(col)
            if algo_label is None or algo_label not in colors_hex:
                continue

            display_metric = metric_name
            has_plot = True
            actual_algos_in_data.add(algo_label)

            min_c, max_c = col + "__MIN", col + "__MAX"
            relevant_cols = [step_col, col]
            has_shading = min_c in df.columns and max_c in df.columns
            if has_shading:
                relevant_cols.extend([min_c, max_c])

            algo_df = df[relevant_cols].dropna(subset=[col]).copy()
            if algo_df.empty: continue

            if current_steps_limit:
                algo_df = algo_df[algo_df[step_col] <= current_steps_limit]

            algo_df = algo_df.sort_values(step_col)
            val_scale = current_pi_e if perform_normalization else 1.0
            series = algo_df[col] / val_scale

            # ================= [修复震荡的关键修改] =================
            # 针对 ball_in_cup_catch 使用更大的平滑系数 (例如从 0.05 提升到 0.15)
            custom_window_ratio = smoothing_config['window_ratio']
            if current_file_task == 'ball_in_cup_catch':
                custom_window_ratio = max(custom_window_ratio * 3, 0.15)  # 强化平滑力度

            window = max(smoothing_config['min_window'],
                         int(len(series) * custom_window_ratio))

            # 使用更平滑的均值计算，并处理边缘
            smooth = series.rolling(window=window, min_periods=1, center=True).mean()
            # ==========================================================

            ax.plot(algo_df[step_col], smooth,
                    label=algo_label,
                    color=colors_hex[algo_label],
                    linewidth=config['style'].get('lines_linewidth', 1.0))

            if has_shading:
                # 对阴影边缘也进行平滑处理，防止阴影过于杂乱干扰趋势
                s_min = (algo_df[min_c] / val_scale).rolling(window=window, min_periods=1, center=True).mean()
                s_max = (algo_df[max_c] / val_scale).rolling(window=window, min_periods=1, center=True).mean()
                ax.fill_between(algo_df[step_col], s_min, s_max,
                                color=colors_hex[algo_label], alpha=0.12)

        # ... 之后的代码保持不变 ...

        # 轴范围设置
        if perform_normalization:
            ax.axhline(y=1.0, color='gray', linestyle='--', linewidth=1.1, label='$\pi^e$', zorder=1)
            ax.set_ylim(y_cfg['min'], 1.1)
        else:
            ax.set_ylim(auto=True)

        # ================= [使用动态确定的步数限制设置 X 轴] =================
        if current_steps_limit:
            ax.set_xlim(left=0, right=current_steps_limit)
        else:
            ax.set_xlim(left=df[step_col].min(), right=df[step_col].max())
        # =================================================================

        # [核心修改] X轴：去除括号及内容 (增强正则，兼容中英文括号)
        clean_xlabel = re.sub(bracket_pattern, '', config['axis']['xlabel']).strip()
        ax.set_xlabel(clean_xlabel, fontsize=final_axis_label_size, labelpad=5)

        if is_reward_plot:
            raw_ylabel = f"{config['axis']['ylabel_prefix']} {display_metric}"
        else:
            raw_ylabel = display_metric

        # [核心修改] Y轴：去除括号及内容，并且不添加 (Normalized)
        clean_ylabel = re.sub(bracket_pattern, '', raw_ylabel).strip()

        # 此处删除了原代码中 `if perform_normalization: clean_ylabel += " (Normalized)"` 的逻辑
        # 从而保证不保留任何括号内的内容

        ax.set_ylabel(clean_ylabel, fontsize=final_axis_label_size)

        ax.tick_params(axis='both', which='major', labelsize=final_tick_label_size)

        if config['axis']['use_scientific_notation']:
            fmt = ScalarFormatter(useMathText=False)
            fmt.set_powerlimits(tuple(config['axis']['scilimits']))
            ax.xaxis.set_major_formatter(fmt)
            ax.xaxis.get_offset_text().set_fontsize(final_tick_label_size - 1)

        ordered_legend_elements = []
        for a_name in legend_order:
            if a_name in actual_algos_in_data:
                ordered_legend_elements.append(Line2D([0], [0], color=colors_hex[a_name],
                                                      lw=2, label=a_name))

        if perform_normalization:
            ordered_legend_elements.append(Line2D([0], [0], color='gray', linestyle='--',
                                                  linewidth=1.1, label='$\pi^e$'))

        if leg_style == 'internal' and idx == 0 and has_plot:
            base_leg_size = 10.5
            if cols >= 4:
                final_leg_size = base_leg_size - 3
            elif cols >= 2:
                final_leg_size = base_leg_size - 2
            else:
                final_leg_size = base_leg_size

            final_leg_size = max(final_leg_size, 6)

            ax.legend(handles=ordered_legend_elements,
                      loc=config['legend']['loc'],
                      prop={'size': final_leg_size, 'family': ['Times New Roman', 'SimSun']},
                      frameon=config['legend']['frameon'],
                      labelspacing=0.3,
                      handlelength=1.5,
                      handletextpad=0.5
                      )

        base_lbl_size = final_axis_label_size
        current_char = chr(sub_labels_start + idx)
        full_label_text = f"({current_char})"
        if user_input == 'y' and idx < len(custom_titles) and custom_titles[idx]:
            full_label_text += f" {custom_titles[idx]}"

        label_y_pos = -0.30
        if rows == 1:
            label_y_pos = -0.25
        elif rows >= 2:
            label_y_pos = -0.35
        if cols >= 4: label_y_pos = -0.40

        ax.text(0.5, label_y_pos, full_label_text,
                transform=ax.transAxes, ha='center', va='top',
                fontsize=base_lbl_size, fontweight='normal')

    if leg_style == 'external':
        fig.legend(handles=ordered_legend_elements, loc='lower center', ncol=len(ordered_legend_elements),
                   bbox_to_anchor=(0.5, 0.05), frameon=False,
                   fontsize=config['legend'].get('fontsize', 10.5))

    for i in range(n, len(axs)): axs[i].axis('off')

    original_path_str = config['paths']['output_filename']
    original_path = Path(original_path_str)
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    new_filename = f"{original_path.stem}_{timestamp}{original_path.suffix}"

    save_file = Path(save_folder) / new_filename

    plt.savefig(save_file, bbox_inches='tight', dpi=config['style'].get('savefig_dpi', 600))
    plt.close()
    print(f"\n🎉 图片已生成 (Layout: {rows}x{cols}, Adaptive Legend Size, File: {new_filename})")


# --- 3. 运行入口 ---

if __name__ == "__main__":
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(script_dir)
    config_path = os.path.join(project_root, "config", "plot", "five_picture.yaml")

    try:
        cfg = load_config(config_path)
        apply_style_config(cfg['style'])

        plot_academic_final_version(
            csv_folder=cfg['paths']['csv_dir'],
            save_folder=cfg['paths']['save_dir'],
            config=cfg
        )
    except Exception as e:
        print(f"❌ 运行过程中出错: {e}")