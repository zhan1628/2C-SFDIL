import math
import wandb
import torch
import torch.nn as nn
import torch.nn.functional as F
from pathlib import Path
from algorithm import Algorithm
from torch.cuda.amp import autocast, GradScaler

# ==========================================
# 新增：流匹配相关库 (参考代码1)
# ==========================================
from flow_matching.path import AffineProbPath
from flow_matching.path.scheduler import (
    CondOTScheduler,
    PolynomialConvexScheduler,
    VPScheduler,
    CosineScheduler,
    LinearVPScheduler,
)

class SinusoidalPosEmb(nn.Module):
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


class FlowMLP(nn.Module):
    """
    参考代码1的 FlowMLP
    流匹配通常将时间 t 直接映射后与状态 x 拼接
    """
    def __init__(
            self, state_dim, device, time_emb_dim, hidden_dim, hidden_depth, no_activation
    ):
        super().__init__()
        self.device = device

        self.time_mlp = nn.Sequential(
            SinusoidalPosEmb(time_emb_dim),
            nn.Linear(time_emb_dim, time_emb_dim * 2),
            nn.LeakyReLU() if not no_activation else nn.Identity(),
            nn.Linear(time_emb_dim * 2, time_emb_dim),
        )

        input_dim = state_dim + time_emb_dim

        modules = [
            nn.Linear(input_dim, hidden_dim),
            nn.LeakyReLU() if not no_activation else nn.Identity(),
        ]
        for _ in range(hidden_depth - 1):
            modules.append(nn.Linear(hidden_dim, hidden_dim))
            modules.append(nn.LeakyReLU() if not no_activation else nn.Identity())
        self.mid_layer = nn.Sequential(*modules)
        self.final_layer = nn.Linear(hidden_dim, state_dim)

    def forward(self, x, t):
        """前向传播: t 输入形状为 [batch, 1] 或 [batch]"""
        if t.dim() == 1:
            t = t.view(-1, 1)
        t = t.float()
        
        t_emb = self.time_mlp(t).view(x.size(0), -1)
        h = torch.cat([x, t_emb], dim=1)
        return self.final_layer(self.mid_layer(h))


class FlowMatchingModel:
    """
    将 DiffusionModel 替换为 FlowMatchingModel
    """
    def __init__(
        self,
        obs_dim,
        timesteps, # 流匹配其实不需要离散的 timesteps，但为了兼容 config 保留
        lr,
        time_emb_dim,
        hidden_dim,
        hidden_depth,
        linear=False,
        scheduler_name="condot", # 默认使用条件最优传输
    ):
        self.device = torch.device("cuda")
        
        assert isinstance(obs_dim, tuple) or isinstance(obs_dim, int)
        # 如果是 tuple (e.g. 图像)，展平处理，参考代码1
        self.state_dim = obs_dim if isinstance(obs_dim, int) else obs_dim[0] # 简化处理，假设展平

        print("Flow Matching input size", self.state_dim)

   # 1. 初始化流匹配路径 (Path)
        self.schedulers = {
            "condot": CondOTScheduler(),
            "poly2": PolynomialConvexScheduler(n=2.0),
            "vp": VPScheduler(beta_min=0.1, beta_max=20.0),
            "linear_vp": LinearVPScheduler(),
        }

        # [修改] 强制使用 poly2 (直接从字典中取 'poly2')
        # 这会覆盖掉外部传入的 scheduler_name 参数
        sched = self.schedulers["poly2"]
        
        self.path = AffineProbPath(scheduler=sched)

        # 2. 初始化网络
        self.model = FlowMLP(
            state_dim=self.state_dim,
            device=self.device,
            time_emb_dim=time_emb_dim,
            hidden_dim=hidden_dim,
            hidden_depth=hidden_depth,
            no_activation=linear,
        ).to(self.device)

        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=lr)

    def preprocess_clean_images(self, batch):
        obs = batch.float().to(self.device).view(batch.shape[0], self.state_dim)
        return obs

    def train(
        self,
        dataloader,
        val_dataloader,
        num_epochs,
        verbose: bool,
        log: bool,
        global_epoch: int,
    ):
        for epoch in range(num_epochs):
            metrics = dict()
            metrics.update({"flow/global_epoch": global_epoch})

            train_loss = 0
            for _, batch in enumerate(dataloader):
                
                # x1: 真实数据 (Data)
                x1 = self.preprocess_clean_images(batch)
                batch_size = x1.shape[0]

                # x0: 噪声 (Noise)
                x0 = torch.randn_like(x1).to(self.device)
                
                # t: 时间步 [0, 1] 均匀采样
                t = torch.rand(batch_size, device=self.device)

                # ==========================================
                # 流匹配核心逻辑：路径采样
                # ==========================================
                # path_sample 包含:
                # .x_t: 当前插值状态 (输入给网络)
                # .dx_t: 目标向量场/速度 (Label)
                path_sample = self.path.sample(t=t, x_0=x0, x_1=x1)

                # 预测速度场 v_theta
                pred = self.model(path_sample.x_t, path_sample.t)
                
                # Loss: MSE(预测速度, 真实路径导数)
                loss = F.mse_loss(pred, path_sample.dx_t)
                
                train_loss += loss.detach().item() * batch_size

                self.optimizer.zero_grad()
                loss.backward()
                # 可选：梯度裁剪
                # torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                self.optimizer.step()

                logs = {
                    "flow/loss": loss.detach().item(),
                    "flow/lr": self.optimizer.param_groups[0]["lr"],
                }

            train_loss /= len(dataloader.dataset)

            if verbose and epoch % 5 == 0:
                print(f"Epoch {epoch} : train_loss {train_loss}")

            if val_dataloader is not None and epoch % 50 == 0:
                with torch.no_grad():
                    val_loss = 0
                    for _, batch in enumerate(val_dataloader):
                        x1 = self.preprocess_clean_images(batch)
                        x0 = torch.randn_like(x1).to(self.device)
                        t = torch.rand(x1.shape[0], device=self.device)
                        
                        path_sample = self.path.sample(t=t, x_0=x0, x_1=x1)
                        pred = self.model(path_sample.x_t, path_sample.t)
                        
                        val_loss += F.mse_loss(pred, path_sample.dx_t).item() * x1.shape[0]

                    val_loss /= len(val_dataloader.dataset)
                    if verbose:
                        print(f"val_loss: {val_loss}")
                    metrics.update({"flow/val_loss": val_loss})

            metrics.update(logs)
            if log:
                wandb.log(metrics)

    def save(self, model_dir):
        model_dir.mkdir(parents=True, exist_ok=True)
        torch.save(self.model.state_dict(), model_dir / "flow_matching.pt")
        print(f"flow matching model saved at {model_dir}", flush=True)

    def load(self, model_dir):
        self.model.load_state_dict(torch.load(model_dir / "flow_matching.pt"))
        print(f"flow matching model loaded from {model_dir}", flush=True)


class FlowMatch(Algorithm):
    """
    对应 Diff 类，但改为 FlowMatch
    """
    def __init__(self, cfg, obs_dim):
        super(FlowMatch, self).__init__(cfg, obs_dim)

        # 这里使用 FlowMatchingModel 代替 DiffusionModel
        self.expert_flow = FlowMatchingModel(
            obs_dim=obs_dim,
            timesteps=cfg.alg.timesteps,
            lr=cfg.alg.lr,
            time_emb_dim=cfg.alg.time_emb_dim,
            hidden_dim=cfg.alg.hidden_dim,
            hidden_depth=cfg.alg.hidden_depth,
            linear=cfg.use_linear,
            scheduler_name=getattr(cfg.alg, 'scheduler_name', 'condot'),
        )

        self.current_flow = FlowMatchingModel(
            obs_dim=obs_dim,
            timesteps=cfg.alg.timesteps,
            lr=cfg.alg.lr,
            time_emb_dim=cfg.alg.time_emb_dim,
            hidden_dim=cfg.alg.hidden_dim,
            hidden_depth=cfg.alg.hidden_depth,
            linear=cfg.use_linear,
            scheduler_name=getattr(cfg.alg, 'scheduler_name', 'condot'),
        )

        self.normalize_reward = cfg.alg.normalize_reward
        self.target_std = cfg.alg.target_std
        self.cfg = cfg # 保存配置供后续使用

    def load_expert_flow(self, flow_model_name):
        # 注意：这里假设文件名也做了相应修改，如果为了兼容旧文件名可以保持 diffusion.pt
        self.expert_flow.load(Path.cwd() / "models" / flow_model_name)

    def save_expert_flow(self, flow_model_name):
        self.expert_flow.save(Path.cwd() / "models" / flow_model_name)

    # 兼容性接口：如果外部代码调用 load_expert_diff，指向 load_expert_flow
    def load_expert_diff(self, name): self.load_expert_flow(name)
    def save_expert_diff(self, name): self.save_expert_flow(name)

    def update(
        self,
        dataloader,
        val_dataloader,
        num_epochs: int,
        verbose: bool,
        log: bool,
        global_epoch: int,
        train_expert: bool = False,
    ):
        flow = self.expert_flow if train_expert else self.current_flow
        flow.train(
            dataloader=dataloader,
            val_dataloader=val_dataloader,
            num_epochs=num_epochs,
            verbose=verbose,
            log=log,
            global_epoch=global_epoch,
        )

    @torch.no_grad()
    def __reward_compute(
        self,
        obs,
        t_sample_cnt,
    ):
        """
        流匹配的奖励计算逻辑 (参考代码1 compute_mse_reward)
        奖励 = MSE(Current) - MSE(Expert) (或者相反，取决于优化目标)
        此处逻辑：如果 Current 比 Expert 更接近真实向量场，奖励应更高？
        通常在模仿学习中，我们希望 Current 接近 Expert，
        但在对抗/差异奖励中，我们通常计算两者对同一路径的预测差异。
        
        参考代码1逻辑：reward = mse_current - mse_expert (gap)
        """
        
        batch_size = obs.shape[0]
        obs = self.expert_flow.preprocess_clean_images(obs) # x1 (Data)

        # 1. 生成采样时间步 t (使用分层采样以获得更好的估计)
        # 简单起见，这里使用均匀采样 + repeat
        t_single = torch.linspace(0, 1, t_sample_cnt, device=obs.device) # [t_sample_cnt]
        t = t_single.repeat_interleave(batch_size) # [batch_size * t_sample_cnt]
        
        # 2. 准备数据 x0, x1
        # x1 重复 t_sample_cnt 次
        x1 = obs.repeat(t_sample_cnt, 1) 
        # x0 随机噪声
        x0 = torch.randn_like(x1)
        
        # 3. 路径采样 (Ground Truth)
        path_samples = self.expert_flow.path.sample(t=t, x_0=x0, x_1=x1)
        
        # 4. 模型预测
        expert_pred = self.expert_flow.model(path_samples.x_t, path_samples.t)
        current_pred = self.current_flow.model(path_samples.x_t, path_samples.t)

        # 5. 计算 MSE 损失 (Reduction: none -> mean over dim)
        # 形状: [batch_size * t_sample_cnt]
        mse_expert = F.mse_loss(expert_pred, path_samples.dx_t, reduction='none').mean(dim=1)
        mse_current = F.mse_loss(current_pred, path_samples.dx_t, reduction='none').mean(dim=1)

        # 6. 计算奖励 Gap
        # 代码1中: reward = mse_current - mse_expert
        # 这意味着：如果 current 的误差比 expert 大，reward 为正？
        # 注意：这取决于外部 RL 算法是最大化还是最小化。
        # 如果是 GAIL/AIRL 类，通常是用 Discriminator 区分。
        # 如果是 DMD (Distribution Matching Distillation)，目标是最小化 KL，
        # reward 往往设计为 log(p_expert/p_current) 近似项。
        # 这里严格遵循代码1的实现：
        mse_gap = mse_current - mse_expert
        
        # Reshape back to [t_sample_cnt, batch_size] and mean over time
        reward = mse_gap.view(t_sample_cnt, batch_size).mean(dim=0) # [bs]
        reward = reward.unsqueeze(1) # [bs, 1]

        return reward

    @torch.no_grad()
    def reward_fn(self, obs):
        # 获取采样数，默认 10
        t_sample_cnt = getattr(self.cfg.alg, 't_sample_cnt', 10)
        
        r = self.__reward_compute(obs, t_sample_cnt)

        # normalize r
        if self.normalize_reward:
            r = (r - r.mean()) / (r.std() + 1e-6) * self.target_std

        # 记录简单的统计
        if wandb.run is not None:
             wandb.log({"reward/final_mean": r.mean().item()}, commit=False)

        return r