import math
import time
import wandb
import torch
import numpy as np
from collections import deque
import matplotlib.pyplot as plt
import seaborn as sns
import os
from typing import Dict, Set, Tuple

class StateSpaceCoverage:
    """
    状态空间覆盖度监测类，针对Humanoid任务优化，使用子空间投影和固定边界解决维数灾难
    
    Args:
        state_dim (int): 状态空间维度
        grid_size (int): 每个维度的网格数量
        enable_monitoring (bool): 是否启用监测
        sample_freq (int): 采样频率，每N步更新一次覆盖度
        monitor_indices (list): 要监测的状态维度索引列表，默认为Humanoid的[0,1,2]
        fixed_min (list): 固定的最小边界值，与monitor_indices对应
        fixed_max (list): 固定的最大边界值，与monitor_indices对应
    """
    def __init__(self, 
                 state_dim: int,
                 grid_size: int = 8,
                 enable_monitoring: bool = False,
                 sample_freq: int = 5,
                 monitor_indices: list = None,
                 fixed_min: list = None,
                 fixed_max: list = None):
        # 基本配置
        self.state_dim = state_dim
        self.grid_size = grid_size
        self.enable_monitoring = enable_monitoring
        self.sample_freq = sample_freq
        
        # 子空间投影配置：默认使用Humanoid的关键维度
        if monitor_indices is None:
            # 根据配置文件设置默认监测维度
            self.monitor_indices = [2, 3, 8]
        else:
            self.monitor_indices = monitor_indices
        
        self.monitor_dim = len(self.monitor_indices)
        
        # 固定物理边界配置
        if fixed_min is None or fixed_max is None:
            # 根据配置文件设置默认物理边界
            if self.monitor_dim == 3:
                # 配置文件中的边界值
                self.fixed_min = torch.tensor([-5.0, -3.14, -3.14])
                self.fixed_max = torch.tensor([5.0, 3.14, 3.14])
            else:
                # 其他情况的默认边界
                self.fixed_min = torch.tensor([-1.0] * self.monitor_dim)
                self.fixed_max = torch.tensor([1.0] * self.monitor_dim)
        else:
            self.fixed_min = torch.tensor(fixed_min)
            self.fixed_max = torch.tensor(fixed_max)
        
        # 确保边界维度匹配
        assert len(self.fixed_min) == self.monitor_dim, f"fixed_min维度({len(self.fixed_min)})与monitor_indices维度({self.monitor_dim})不匹配"
        assert len(self.fixed_max) == self.monitor_dim, f"fixed_max维度({len(self.fixed_max)})与monitor_indices维度({self.monitor_dim})不匹配"
        
        # 访问记录
        self.visited_grids: Set[Tuple] = set()
        self.grid_visit_counts: Dict[Tuple, int] = {}
        
        # 统计信息
        self.step_count = 0
        self.last_update_step = 0
        # 固定total_grids为grid_size的立方或更小，避免溢出
        self.total_grids = grid_size ** min(self.monitor_dim, 3)
        
        # 新颖状态统计
        self.new_states_in_window = 0
        self.window_size = 1000
        self.state_history = deque(maxlen=self.window_size)
        
        # 指标缓存机制
        self._cache_metrics = {}
        self._last_calc_step = 0
        self._cache_interval = 300
        
    def state_to_grid(self, states: torch.Tensor) -> list:
        """
        将状态转换为网格坐标，使用torch向量化操作处理batch数据
        
        Args:
            states (torch.Tensor): 输入状态，形状为 (batch_size, state_dim) 或 (state_dim,)
            
        Returns:
            list: 网格坐标列表，形状为 (batch_size, monitor_dim)，每个元素为Tuple
        """
        # 确保states是batch格式 (batch_size, state_dim)
        if states.dim() == 1:
            states = states.unsqueeze(0)
        
        # 子空间投影：仅保留监测维度
        projected_states = states[:, self.monitor_indices]
        
        # 确保固定边界与状态在同一设备
        if projected_states.is_cuda and not self.fixed_min.is_cuda:
            self.fixed_min = self.fixed_min.cuda()
            self.fixed_max = self.fixed_max.cuda()
        
        # 使用固定边界归一化到 [0, 1]（向量化操作）
        normalized_states = (projected_states - self.fixed_min) / (self.fixed_max - self.fixed_min + 1e-8)
        
        # 转换为网格坐标（向量化操作）
        grid_coords = (normalized_states * self.grid_size).long()
        
        # 确保坐标在有效范围内（向量化操作）
        grid_coords = torch.clamp(grid_coords, 0, self.grid_size - 1)
        
        # 批量转换为元组列表
        grid_coords_list = [tuple(coords.tolist()) for coords in grid_coords]
        
        return grid_coords_list
    
    def update(self, states: torch.Tensor, step: int):
        """
        更新状态覆盖度，使用向量化操作批量处理
        
        Args:
            states (torch.Tensor): 输入状态，形状为 (batch_size, state_dim) 或 (state_dim,)
            step (int): 当前训练步数
        """
        if not self.enable_monitoring:
            return
        
        self.step_count += 1
        
        # 按采样频率更新，确保大batch训练时的性能
        if (step - self.last_update_step) < self.sample_freq:
            return
        
        self.last_update_step = step
        
        # 确保states是batch格式 (batch_size, state_dim)
        if states.dim() == 1:
            states = states.unsqueeze(0)
        
        # 使用向量化操作批量计算所有网格坐标
        grid_coords_list = self.state_to_grid(states)
        
        # 批量更新访问记录，使用字典推导和Counter提高性能
        from collections import Counter
        
        # 统计当前batch中的网格访问次数
        batch_grid_counts = Counter(grid_coords_list)
        
        # 批量更新访问记录
        for grid_coord, count in batch_grid_counts.items():
            if grid_coord not in self.visited_grids:
                self.visited_grids.add(grid_coord)
                self.grid_visit_counts[grid_coord] = count
                self.new_states_in_window += 1
            else:
                self.grid_visit_counts[grid_coord] += count
        
        # 批量更新状态历史，限制窗口大小
        self.state_history.extend(grid_coords_list)
        if len(self.state_history) > self.window_size:
            self.state_history = deque(list(self.state_history)[-self.window_size:], maxlen=self.window_size)
    
    def get_coverage_ratio(self) -> float:
        """
        获取状态空间覆盖比例
        
        Returns:
            float: 覆盖比例，范围 [0, 1]
        """
        if not self.enable_monitoring or len(self.visited_grids) == 0:
            return 0.0
        
        return len(self.visited_grids) / self.total_grids
    
    def get_state_entropy(self) -> float:
        """
        获取状态分布熵，评估探索的均匀性
        
        Returns:
            float: 状态熵，值越大表示探索越均匀
        """
        if not self.enable_monitoring or len(self.grid_visit_counts) == 0:
            return 0.0
        
        # 使用numpy向量化计算熵，提高性能
        counts = np.array(list(self.grid_visit_counts.values()))
        total_visits = counts.sum()
        
        # 计算概率
        probs = counts / total_visits
        
        # 过滤掉概率为0的项
        probs = probs[probs > 0]
        
        # 向量化计算熵
        entropy = -np.sum(probs * np.log(probs))
        
        return float(entropy)
    
    def get_novel_state_rate(self) -> float:
        """
        获取新颖状态发现率，评估探索的新颖性
        
        Returns:
            float: 新颖状态发现率，范围 [0, 1]
        """
        if not self.enable_monitoring or len(self.state_history) == 0:
            return 0.0
        
        # 计算窗口内的新颖状态比例
        return float(self.new_states_in_window / len(self.state_history))
    
    def reset(self):
        """重置状态空间覆盖度监测器"""
        self.visited_grids.clear()
        self.grid_visit_counts.clear()
        self.min_state = None
        self.max_state = None
        self.step_count = 0
        self.last_update_step = 0
        self.new_states_in_window = 0
        self.state_history.clear()
    
    def get_metrics(self) -> Dict[str, float]:
        """
        获取所有覆盖度指标，使用缓存机制，每隔500步才重新计算复杂指标

        Returns:
            Dict[str, float]: 包含所有指标的字典
        """
        # 检查是否需要重新计算指标
        if self._last_calc_step == 0 or (self.step_count - self._last_calc_step) >= self._cache_interval:
            # 重新计算指标
            metrics = {
                "coverage_ratio": self.get_coverage_ratio(),
                "state_entropy": self.get_state_entropy(),
                "novel_state_rate": self.get_novel_state_rate(),
                "visited_grids": float(len(self.visited_grids)),
                "total_grids": float(self.total_grids)
            }
            # 更新缓存
            self._cache_metrics = metrics
            self._last_calc_step = self.step_count
        else:
            # 使用缓存的指标
            metrics = self._cache_metrics.copy()
        
        return metrics
    
    def save_heatmap(self, save_dir):
        """
        保存状态空间覆盖度热力图
        
        Args:
            save_dir: 保存目录
        """
        # 检查是否有数据
        if not self.grid_visit_counts:
            return
        
        # 确保保存目录存在
        os.makedirs(save_dir, exist_ok=True)
        
        # 确定使用的维度（默认取前两个维度）
        plot_dim = min(2, self.monitor_dim)
        if plot_dim < 2:
            return
        
        # 创建dense 2D数组
        heatmap_data = np.zeros((self.grid_size, self.grid_size))
        
        # 将稀疏数据转换为dense数组
        for grid_coord, count in self.grid_visit_counts.items():
            # 只取前两个维度
            if len(grid_coord) >= 2:
                x, y = grid_coord[0], grid_coord[1]
                if x < self.grid_size and y < self.grid_size:
                    heatmap_data[x, y] += count
        
        # 绘制热力图
        plt.figure(figsize=(10, 8))
        sns.heatmap(heatmap_data, cmap="viridis", cbar_kws={"label": "Visit Count"})
        
        # 设置坐标轴标签
        if len(self.monitor_indices) >= 2:
            # 计算真实物理值的刻度
            x_min, x_max = self.fixed_min[0].item(), self.fixed_max[0].item()
            y_min, y_max = self.fixed_min[1].item(), self.fixed_max[1].item()
            
            # 设置刻度位置和标签
            tick_positions = [0, self.grid_size // 2, self.grid_size - 1]
            x_tick_labels = [f"{x_min:.2f}", f"{(x_min+x_max)/2:.2f}", f"{x_max:.2f}"]
            y_tick_labels = [f"{y_min:.2f}", f"{(y_min+y_max)/2:.2f}", f"{y_max:.2f}"]
            
            plt.xticks(tick_positions, x_tick_labels)
            plt.yticks(tick_positions, y_tick_labels)
            
            plt.xlabel(f"Dimension {self.monitor_indices[0]}")
            plt.ylabel(f"Dimension {self.monitor_indices[1]}")
        
        plt.title("State Space Coverage Heatmap")
        plt.tight_layout()
        
        # 使用时间戳防止文件名覆盖
        timestamp = int(time.time())
        file_name = f"coverage_heatmap_{timestamp}.png"
        save_path = os.path.join(save_dir, file_name)
        
        plt.savefig(save_path)
        plt.close()
        
        # 上传到wandb
        if wandb.run is not None:
            wandb.log({"coverage/heatmap": wandb.Image(save_path)}, commit=False)
