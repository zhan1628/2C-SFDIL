import math
import time
import wandb
import torch
import torch.nn as nn
import torch.nn.functional as F
from pathlib import Path
from algorithm import Algorithm
from algorithm.coverage import StateSpaceCoverage
from typing import Literal, Dict, Set, Tuple
import numpy as np
from collections import deque
import matplotlib.pyplot as plt
import seaborn as sns
import os

# ==============================================================================
# 1. 状态空间覆盖度监测模块
# ==============================================================================
# 已移至 algorithm/coverage.py


class SinusoidalPosEmb(nn.Module):
    """
    正弦位置嵌入
    """
    def __init__(self, dim):
        super().__init__()
        self.dim = dim
    
    def forward(self, x):
        device = x.device
        half_dim = self.dim // 2
        emb = math.log(10000) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, device=device) * -emb)
        emb = x[:, None] * emb[None, :]
        emb = torch.cat((emb.sin(), emb.cos()), dim=-1)
        return emb


class SoFlowScheduler(nn.Module):
    """
    SoFlow 调度器
    提供解算子系数 a(t,s), b(t,s) 及其导数。
    """
    def __init__(self, noising_type: Literal['Linear', 'Trig'] = 'Linear', 
                 coefficient_type: Literal['Euler', 'Trig'] = 'Euler'):
        super().__init__()
        self.noising_type = noising_type
        self.coefficient_type = coefficient_type

    # --- 基础系数 ---
    def alpha(self, t): return (1 - t) if self.noising_type == 'Linear' else torch.cos(torch.pi / 2.0 * t)
    def beta(self, t): return t if self.noising_type == 'Linear' else torch.sin(torch.pi / 2.0 * t)
    def alpha_grad(self, t): return (-torch.ones_like(t)) if self.noising_type == 'Linear' else (-torch.pi / 2.0 * torch.sin(torch.pi / 2.0 * t))
    def beta_grad(self, t): return torch.ones_like(t) if self.noising_type == 'Linear' else (torch.pi / 2.0 * torch.cos(torch.pi / 2.0 * t))
    
    def get_x_t_v_t(self, x_0, x_1, t):
        """计算真实的 x_t (加噪状态) 和 v_t (目标速度)"""
        t = t.view(x_0.size(0), 1)
        alpha, beta = self.alpha(t), self.beta(t)
        alpha_grad, beta_grad = self.alpha_grad(t), self.beta_grad(t)
        x_t = alpha * x_0 + beta * x_1
        v_t = alpha_grad * x_0 + beta_grad * x_1
        return x_t, v_t
        
    # --- 解算子系数 ---
    def a(self, t, s): return torch.ones_like(t, requires_grad=t.requires_grad) if self.coefficient_type == 'Euler' else torch.cos(torch.pi / 2.0 * (s - t))
    def b(self, t, s): return (s - t) if self.coefficient_type == 'Euler' else torch.sin(torch.pi / 2.0 * (s - t))
    
    def a_grad(self, t, s):
        if self.coefficient_type == 'Euler': return (torch.zeros_like(t, requires_grad=t.requires_grad), torch.zeros_like(s, requires_grad=s.requires_grad))
        else: 
            val = torch.pi / 2.0 * torch.sin(torch.pi / 2.0 * (s - t))
            return (val, -val)
    
    def b_grad(self, t, s):
        if self.coefficient_type == 'Euler': return (-torch.ones_like(t, requires_grad=t.requires_grad), torch.ones_like(s, requires_grad=s.requires_grad))
        else: 
            val = -torch.pi / 2.0 * torch.cos(torch.pi / 2.0 * (s - t))
            return (val, -val)

# ==============================================================================
# 2. 神经网络模块 (SoFlow MLP)
# ==============================================================================

class SoFlowMLP(nn.Module):
    """
    [改进] 增加 force_dropout 和 cond_drop_prob 支持
    """
    def __init__(self, state_dim, device, time_emb_dim, hidden_dim, hidden_depth, no_activation, cond_drop_prob=0.0):
        super().__init__()
        self.device = device
        self.time_emb_dim = time_emb_dim
        self.cond_drop_prob = cond_drop_prob
        
        self.time_mlp = nn.Sequential(
            SinusoidalPosEmb(time_emb_dim),
            nn.Linear(time_emb_dim, time_emb_dim * 2),
            nn.SiLU(),
            nn.Linear(time_emb_dim * 2, time_emb_dim)
        )
        
        input_dim = state_dim * 2 + time_emb_dim * 2
        
        layers = [nn.Linear(input_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.SiLU()]
        for _ in range(hidden_depth - 1):
            layers.extend([nn.Linear(hidden_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.SiLU()])
        layers.append(nn.Linear(hidden_dim, state_dim))
        
        self.net = nn.Sequential(*layers)

    def forward(self, x, cond, t, s, force_dropout=False):
        t, s = t.float(), s.float()
        
        # [逻辑] 条件 Dropout 控制
        if force_dropout:
             # 强制抹零，用于 Reward 计算或无条件采样
             cond = torch.zeros_like(cond)
        elif self.cond_drop_prob > 0.0 and self.training:
            # 训练时随机抹零，增加鲁棒性
            mask = torch.bernoulli(torch.ones(x.shape[0], 1, device=x.device) * (1 - self.cond_drop_prob))
            cond = cond * mask
            
        x_input = torch.cat([x, cond, self.time_mlp(t), self.time_mlp(s)], dim=1)
        return self.net(x_input)

# ==============================================================================
# 3. SDIL 模型核心
# ==============================================================================

class SDILModel:
    def __init__(self, obs_dim, timesteps, lr, time_emb_dim, hidden_dim, hidden_depth, 
                 noising_type='Linear', coefficient_type='Euler', linear=False, 
                 use_consistency_loss=True, consistency_weight=1.0, p=0.0, eps=0.01, 
                 # RFCL Config
                 use_rfcl=False, rfcl_success_threshold=0.6, rfcl_t_min=1.0, rfcl_t_max=1.0, 
                 rfcl_expansion_step=0.01, rfcl_window_size=200, rfcl_phase='reverse',
                 # [改进] 新增配置
                 cond_drop_prob=0.15,
                 train_rollout_steps=3, 
                 train_dt=0.02          
                 ):
        
        self.device = torch.device("cuda")
        self.state_dim = obs_dim
        self.p, self.eps = p, eps
        
        # 训练配置
        self.train_rollout_steps = train_rollout_steps
        self.train_dt = train_dt
        
        # RFCL State
        self.use_rfcl = use_rfcl
        self.rfcl_success_threshold = rfcl_success_threshold
        self.rfcl_t_min, self.rfcl_t_max = rfcl_t_min, rfcl_t_max
        self.rfcl_expansion_step = rfcl_expansion_step
        self.rfcl_window_size = rfcl_window_size
        self.rfcl_phase = rfcl_phase
        self.rfcl_success_rate = 0.0
        self.rfcl_success_history = []
        
        self.scheduler = SoFlowScheduler(noising_type, coefficient_type)
        self.model = SoFlowMLP(obs_dim, self.device, time_emb_dim, hidden_dim, hidden_depth, linear, cond_drop_prob).to(self.device)
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=lr, weight_decay=1e-5)
        self.scaler = torch.cuda.amp.GradScaler()
        self.scheduler_lr = torch.optim.lr_scheduler.CosineAnnealingLR(self.optimizer, T_max=100, eta_min=lr * 0.01)

    def preprocess_clean_images(self, batch):
        return batch.float().to(self.device).view(batch.shape[0], self.state_dim)

    def predict_velocity(self, x_t, cond, t, use_dropout=False):
        batch_size = x_t.size(0)
        da_dt = self.scheduler.a_grad(t, t)[0]
        db_dt = self.scheduler.b_grad(t, t)[0]
        # 传递 force_dropout
        nn_out = self.model(x_t, cond, t, t, force_dropout=use_dropout)
        return da_dt.view(batch_size, 1) * x_t + db_dt.view(batch_size, 1) * nn_out

    def solution_operator(self, x_t, cond, t, s, use_dropout=False):
        batch_size = x_t.size(0)
        nn_out = self.model(x_t, cond, t, s, force_dropout=use_dropout)
        return self.scheduler.a(t, s).view(batch_size, 1) * x_t + \
               self.scheduler.b(t, s).view(batch_size, 1) * nn_out

    # --- [核心修复] 多步训练 Loss 计算 ---
    def get_train_loss(self, x_1, cond, t):
        batch_size = x_1.size(0)
        x_0 = torch.randn_like(x_1)
        
        # 1. 计算初始时刻 t 的状态
        x_curr, _ = self.scheduler.get_x_t_v_t(x_0, x_1, t)
        t_curr = t.view(batch_size, 1)
        
        total_loss = 0.0
        
        # 2. 循环推演 (Trajectory Training)
        for _ in range(self.train_rollout_steps):
            # A. 获取当前时刻的真实速度场 (Ground Truth Velocity)
            # 关键修改：我们比较的是"速度"，而不是"位移"，以避免 dt^2 导致的梯度消失
            _, v_target_curr = self.scheduler.get_x_t_v_t(x_0, x_1, t_curr.flatten())
            
            # B. 模型预测速度
            v_pred = self.predict_velocity(x_curr, cond, t_curr.flatten(), use_dropout=False)
            
            # C. 损失函数：速度匹配 (Velocity Matching)
            # 即使在多步回溯中，每一步也应该努力对齐流场方向
            loss_step = (v_pred - v_target_curr).pow(2).mean()
            total_loss += loss_step
            
            # D. 欧拉步更新状态 (保留梯度，实现 BPTT)
            # x_next 依赖于 v_pred，而 v_pred 依赖于参数，因此后续步骤的 loss 会回传给当前步骤
            x_curr = x_curr + v_pred * self.train_dt
            
            # E. 更新时间
            t_curr = torch.clamp(t_curr + self.train_dt, 0.0, 1.0)
            
        return total_loss / self.train_rollout_steps

    def train(self, dataloader, val_dataloader, num_epochs, verbose, log, global_epoch):
        for epoch in range(num_epochs):
            metrics = {"diffusion/global_epoch": global_epoch}
            total_loss_val = 0
            valid_pairs = 0
            self.model.train()
            
            # 计算 t 的安全采样范围
            t_buffer = self.train_rollout_steps * self.train_dt
            t_max_rfcl = self.rfcl_t_max if self.use_rfcl else 1.0
            
            # 留出 buffer，防止 t + steps*dt > 1.0
            t_max_safe = max(0.0, t_max_rfcl - t_buffer)
            t_min = self.rfcl_t_min if self.use_rfcl else 0.0
            if t_min > t_max_safe: t_min = max(0.0, t_max_safe - 0.05) # 保护

            for _, batch in enumerate(dataloader):
                current = self.preprocess_clean_images(batch)
                if current.shape[0] < 2: continue

                prev_state = current[:-1]
                curr_state = current[1:]
                batch_size = curr_state.size(0)
                
                # 采样 t
                t = t_min + torch.rand(batch_size, device=self.device) * (t_max_safe - t_min)
                
                with torch.cuda.amp.autocast():
                    loss = self.get_train_loss(curr_state, prev_state, t)

                self.optimizer.zero_grad()
                self.scaler.scale(loss).backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                self.scaler.step(self.optimizer)
                self.scaler.update()

                total_loss_val += loss.item() * batch_size
                valid_pairs += batch_size

            self.scheduler_lr.step()
            
            if valid_pairs > 0:
                total_loss_val /= valid_pairs
                
            if verbose and epoch % 5 == 0:
                print(f"Epoch {epoch} : Loss {total_loss_val:.4f} | t=[{t_min:.2f}, {t_max_safe:.2f}]")
            
            if log:
                metrics.update({
                    "diffusion/loss": total_loss_val,
                    "diffusion/t_min": t_min
                })
                wandb.log(metrics)
        
        return total_loss_val

    def save(self, model_dir):
        model_dir.mkdir(parents=True, exist_ok=True)
        torch.save(self.model.state_dict(), model_dir / "sdil.pt")

    def load(self, model_dir):
        self.model.load_state_dict(torch.load(model_dir / "sdil.pt"))

# ==============================================================================
# 4. 算法封装模块 (Algorithm)
# ==============================================================================

class SDILAlgorithm(Algorithm):
    def __init__(self, cfg, obs_dim):
        super(SDILAlgorithm, self).__init__(cfg, obs_dim)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.obs_mean = torch.zeros(obs_dim, device=self.device)
        self.obs_std = torch.ones(obs_dim, device=self.device)
        self.is_stats_initialized = False

        default_hidden_dim = getattr(cfg.alg, 'hidden_dim', 512)
        default_depth = getattr(cfg.alg, 'hidden_depth', 3)
        default_time_dim = getattr(cfg.alg, 'time_emb_dim', 128)
        
        model_kwargs = {
            'obs_dim': obs_dim, 'timesteps': cfg.alg.timesteps, 'lr': cfg.alg.lr,
            'time_emb_dim': default_time_dim, 'hidden_dim': default_hidden_dim, 'hidden_depth': default_depth,
            'noising_type': getattr(cfg.alg, 'noising_type', 'Linear'),
            'coefficient_type': getattr(cfg.alg, 'coefficient_type', 'Euler'),
            'linear': cfg.use_linear,
            'use_rfcl': getattr(cfg.alg, 'use_rfcl', True),
            'rfcl_success_threshold': getattr(cfg.alg, 'rfcl_success_threshold', 0.6),
            'rfcl_t_min': getattr(cfg.alg, 'rfcl_t_min', 1.0),
            'rfcl_t_max': getattr(cfg.alg, 'rfcl_t_max', 1.0),
            'rfcl_expansion_step': getattr(cfg.alg, 'rfcl_expansion_step', 0.01),
            'rfcl_window_size': getattr(cfg.alg, 'rfcl_window_size', 200),
            'rfcl_phase': getattr(cfg.alg, 'rfcl_phase', 'reverse'),
            'cond_drop_prob': getattr(cfg.alg, 'cond_drop_prob', 0.15),
            # [配置] 多步训练参数
            'train_rollout_steps': getattr(cfg.alg, 'train_rollout_steps', 3),
            'train_dt': getattr(cfg.alg, 'train_dt', 0.02)
        }

        self.expert_sdil = SDILModel(**model_kwargs)
        self.expert_sdil.use_rfcl = False 
        self.current_sdil = SDILModel(**model_kwargs) 

        # 从配置中读取状态空间覆盖度监测相关参数
        enable_coverage = getattr(cfg.alg, 'enable_coverage', False)  # 默认禁用覆盖度计算
        
        if enable_coverage:
            coverage_grid_size = getattr(cfg.alg, 'coverage_grid_size', 8)
            coverage_sample_freq = getattr(cfg.alg, 'coverage_sample_freq', 5)
            coverage_cache_interval = getattr(cfg.alg, 'coverage_cache_interval', 300)
            coverage_monitor_indices = getattr(cfg.alg, 'coverage_monitor_indices', [2, 3, 4])
            coverage_fixed_min = getattr(cfg.alg, 'coverage_fixed_min', [-5.0, -3.14, -3.14])
            coverage_fixed_max = getattr(cfg.alg, 'coverage_fixed_max', [5.0, 3.14, 3.14])
            
            # 初始化状态空间覆盖度监测器
            self.state_coverage = StateSpaceCoverage(
                state_dim=obs_dim,
                grid_size=coverage_grid_size,
                enable_monitoring=True,
                sample_freq=coverage_sample_freq,
                monitor_indices=coverage_monitor_indices,
                fixed_min=coverage_fixed_min,
                fixed_max=coverage_fixed_max
            )
            
            # 更新缓存间隔
            self.state_coverage._cache_interval = coverage_cache_interval
        else:
            # 禁用覆盖度计算
            print("Coverage calculation disabled.")

        self.normalize_reward = cfg.alg.normalize_reward
        self.target_std = cfg.alg.target_std
        self._reward_step = 0
        
        # 初始化奖励计算相关参数
        self.lambda_validity = getattr(cfg.alg, 'lambda_validity', 1.5)
        self.penalty_coeff = getattr(cfg.alg, 'trajectory_penalty_coeff', 0.8)

    def update_stats(self, dataloader):
        if self.is_stats_initialized: return
        print("[SDIL] Initializing stats...")
        all_obs = []
        count = 0
        for batch in dataloader:
            obs = batch.float().to(self.device).view(-1, self.expert_sdil.state_dim)
            all_obs.append(obs)
            count += obs.shape[0]
            if count > 10000: break
        if len(all_obs) > 0:
            all_obs = torch.cat(all_obs, dim=0)
            self.obs_mean = all_obs.mean(dim=0)
            self.obs_std = all_obs.std(dim=0) + 1e-5
            self.is_stats_initialized = True

    def normalize_obs(self, obs):
        return (obs - self.obs_mean) / self.obs_std

    def update(self, dataloader, val_dataloader, num_epochs, verbose, log, global_epoch, train_expert=False):
        self.update_stats(dataloader)
        
        # [新增] 在这里统一记录覆盖率指标，确保每个 Epoch 都会稳定上传一次覆盖率曲线
        enable_coverage = getattr(self.cfg.alg, 'enable_coverage', False)
        if enable_coverage and log and hasattr(self, 'state_coverage') and wandb.run is not None:
            coverage_metrics = self.state_coverage.get_metrics()
            wandb.log({"coverage/" + k: v for k, v in coverage_metrics.items()}, commit=False)
        
        sdil = self.expert_sdil if train_expert else self.current_sdil
        
        orig_preprocess = sdil.preprocess_clean_images
        sdil.preprocess_clean_images = lambda batch: self.normalize_obs(
            batch.float().to(self.device).view(batch.shape[0], sdil.state_dim)
        )
        
        total_loss = sdil.train(dataloader, val_dataloader, num_epochs, verbose, log, global_epoch)
        sdil.preprocess_clean_images = orig_preprocess
        
        if not train_expert and sdil.use_rfcl:
            self._update_rfcl_status(sdil, total_loss)

    def _update_rfcl_status(self, sdil, metric_val):
        success = (torch.tensor([metric_val]) < 2.0).float().item()
        sdil.rfcl_success_history.append(success)
        if len(sdil.rfcl_success_history) > sdil.rfcl_window_size:
            sdil.rfcl_success_history.pop(0)
        if len(sdil.rfcl_success_history) > 0:
            sdil.rfcl_success_rate = sum(sdil.rfcl_success_history) / len(sdil.rfcl_success_history)
        if sdil.rfcl_phase == "reverse":
            if sdil.rfcl_success_rate >= sdil.rfcl_success_threshold and len(sdil.rfcl_success_history) >= sdil.rfcl_window_size:
                if sdil.rfcl_t_min > 0.0:
                    sdil.rfcl_t_min = max(0.0, sdil.rfcl_t_min - sdil.rfcl_expansion_step)
                    sdil.rfcl_t_max = 1.0 
                    sdil.rfcl_success_history = []
                    print(f"RFCL: Expanding range to [{sdil.rfcl_t_min:.3f}, 1.0]")
                else:
                    sdil.rfcl_phase = "full"
                    print("RFCL: Switched to full range")

    # ==============================================================
    # [核心] 用于奖励计算的多步推演
    # ==============================================================
    def _rollout_trajectory(self, model_wrapper, x_start, cond, t_start, steps=3, dt=0.02):
        trajectory = []
        x_curr = x_start.clone()
        t_curr = t_start.clone()
        
        for _ in range(steps):
            t_curr = torch.clamp(t_curr, 0.0, 1.0)
            s_next = torch.clamp(t_curr + dt, 0.0, 1.0)
            
            # 使用解算子跳跃，强制 force_dropout=True
            x_next = model_wrapper.solution_operator(x_curr, cond, t_curr, s_next, use_dropout=True)
            
            trajectory.append(x_next)
            x_curr = x_next
            t_curr = s_next
            
        return torch.stack(trajectory, dim=1)

    @torch.no_grad()
    def __reward_compute(self, obs):
        self._reward_step += 1
        batch_size = obs.shape[0]
        
        # 获取动态参数（支持 W&B Sweep 注入）
        l_val = getattr(self.cfg.alg, 'lambda_validity', 1.5)
        p_coeff = getattr(self.cfg.alg, 'trajectory_penalty_coeff', 0.8)
        
        # 增加调试打印，验证每一步使用的λ是否真的是Sweep传入的值
        if self._reward_step % 500 == 0:
            print(f"--- 实时校验: Current Lambda = {l_val} ---")
        
        x_1 = self.normalize_obs(obs.float().to(self.device))
        cond_dummy = torch.zeros_like(x_1)
        
        t_max_safe = 1.0 - (getattr(self.cfg.alg, 'lookahead_steps', 4) * getattr(self.cfg.alg, 'rollout_dt', 0.05))
        t = torch.rand(batch_size, device=self.device) * t_max_safe
        x_0 = torch.randn_like(x_1)

        with torch.cuda.amp.autocast():
            x_t, v_target = self.expert_sdil.scheduler.get_x_t_v_t(x_0, x_1, t)
            
            # 1. 计算单步速度场差异 (Intrinsic Reward)
            v_pred_exp = self.expert_sdil.predict_velocity(x_t, cond_dummy, t, use_dropout=True)
            loss_exp = (v_pred_exp - v_target).pow(2).mean(dim=1, keepdim=True)

            v_pred_sch = self.current_sdil.predict_velocity(x_t, cond_dummy, t, use_dropout=True)
            loss_sch = (v_pred_sch - v_target).pow(2).mean(dim=1, keepdim=True)

            # 平衡公式：Scholar Loss (新颖性) - Lambda * Expert Loss (偏离专家的惩罚)
            intrinsic_reward = loss_sch - (l_val * loss_exp)
            
            # 2. 计算多步轨迹距离 (Trajectory Penalty)
            traj_exp = self._rollout_trajectory(self.expert_sdil, x_t, cond_dummy, t,
                                                steps=self.cfg.alg.lookahead_steps, dt=self.cfg.alg.rollout_dt)
            traj_sch = self._rollout_trajectory(self.current_sdil, x_t, cond_dummy, t,
                                                steps=self.cfg.alg.lookahead_steps, dt=self.cfg.alg.rollout_dt)
            traj_dist = (traj_sch - traj_exp).pow(2).mean(dim=-1).mean(dim=1, keepdim=True)
            
            # 3. 最终组合
            reward = intrinsic_reward - (p_coeff * traj_dist)
            reward = torch.clamp(reward, min=-5.0, max=5.0)

        # 记录统计数据到 W&B
        self._reward_stats = {
            "reward/intrinsic": intrinsic_reward.mean().item(),
            "reward/traj_dist": traj_dist.mean().item(),
            "reward/final": reward.mean().item(),
            "config/lambda_validity": l_val
        }
        return reward

    @torch.no_grad()
    def reward_fn(self, obs):
        r = self.__reward_compute(obs)
        if self.normalize_reward:
            mean = r.mean()
            std = r.std(unbiased=False) + 1e-8
            r = (r - mean) / std * self.target_std
            # 更新标准化后的奖励统计
            self._reward_stats["reward/final"] = r.mean().item()
        
        # [保留] 只保留 update，删除这里的 logging
        enable_coverage = getattr(self.cfg.alg, 'enable_coverage', False)
        if enable_coverage and hasattr(self, 'state_coverage'):
            self.state_coverage.update(obs, self._reward_step)
        
        # [保留] 奖励统计的 log (commit=False)
        if wandb.run is not None:
            wandb.log(self._reward_stats, commit=False)
            
        return r

    def load_expert_sdil(self, name):
        self.expert_sdil.load(Path.cwd() / "models" / name)
    def save_expert_sdil(self, name):
        self.expert_sdil.save(Path.cwd() / "models" / name)
    
    # def save_coverage_plot(self, path=r"C:\Users\10077\Desktop\毕业论文\图片"):
    #     """
    #     保存状态空间覆盖度热力图
        
    #     Args:
    #         path: 保存目录路径
    #     """
    #     enable_coverage = getattr(self.cfg.alg, 'enable_coverage', False)
    #     if enable_coverage and hasattr(self, 'state_coverage'):
    #         self.state_coverage.save_heatmap(path)