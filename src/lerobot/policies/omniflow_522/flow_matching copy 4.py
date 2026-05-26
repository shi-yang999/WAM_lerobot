"""
Flow Matching utilities for unified trajectory completion.

Convention:
    z_t = (1 - (1 - t)^2) * z1 + (1 - t)^2 * z0
    t=0 -> noise, t=1 -> clean data
    target velocity = 2 * (1 - t) * (z1 - z0)

Training uses endpoint-heavy time sampling:
    t=0: pure noise / fully unknown start
    0<t<1: interpolated flow state
    t=1: clean endpoint, target velocity is 0 and still contributes
         to the dense loss as a stability anchor
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


# from .optimal_transport import OTPlanSampler


class FlowMatching:
    """Stateless Flow Matching algorithm component."""

    DEFAULT_MODAL_SIZES = {"VISUAL": 324, "STATE": 7, "ACTION": 7}

    def __init__(
        self,
        modal_sizes_dict: dict | None = None,
    ):
        if modal_sizes_dict is None:
            modal_sizes_dict = self.DEFAULT_MODAL_SIZES
        # Clamping this range gives about 25% exact t=0, 25% exact t=1,
        # and 50% continuous times in (0, 1).
        self.time_distribution = torch.distributions.Uniform(low=-18.0, high=2.0)
        self.modal_sizes_dict = dict(modal_sizes_dict)
        self.modal_names = list(modal_sizes_dict.keys())
        self.modal_sizes = list(modal_sizes_dict.values())
        self.num_modals = len(self.modal_sizes)
        self.total_dim = sum(self.modal_sizes)

        # self.ot_sampler = OTPlanSampler(method="exact")

    def sample_noise(self, shape, device=None, dtype=None):
        return torch.randn(shape, device=device, dtype=dtype)

    # 包括0和1在内的闭区间采样，确保训练中包含完全未知和完全已知的情况，非常核心这部分
    # 同时结合MAE和流匹配的思想，允许t在0和1之间连续变化，提供更丰富的训练信号
    # 这个注释不要删除，因为它解释了为什么采样范围是[-0.5, 1.5]，以及这个设计的核心意义。
    def _sample_interior_time(self, shape, device, dtype):
        t = self.time_distribution.sample(shape).to(device=device, dtype=dtype)
        eps=0.0
        return t.clamp(0.0+eps, 1.0-eps)

    def _expand_modal_to_dim(self, modal_tensor: Tensor):
        repeats = torch.tensor(self.modal_sizes, device=modal_tensor.device)
        return torch.repeat_interleave(modal_tensor, repeats=repeats, dim=-1)

    # def _sample_flow_time_modal(self, batch_size: int, seq_len: int, device, dtype):
    #     """Sample modality-level time."""
    #     # 【修复重点】：强制转换为纯 Python int，防止 Tensor 类型残留
    #     B = int(batch_size)
    #     T = int(seq_len)

    #     # 动作模态：全 0
    #     t_action = torch.randn((B, T, 1), device=device, dtype=dtype)
        
    #     # 观测模态：第一帧为 1，后续帧随机
    #     t_obs = self._sample_interior_time((B, T, 1), device, dtype)
    #     t_obs[:, 0:2, :] = 1.0-1e-6   # 第一帧已知

    #     # t_shared_obs=self._sample_interior_time((B, T, 1), device, dtype)
    #     # t_action=self._sample_interior_time((B, T, 1), device, dtype)

    #     modal_times = []
    #     for name in self.modal_names:
    #         if name == "VISUAL":
    #             modal_times.append(t_obs)
    #         elif name == "STATE":
    #             modal_times.append(t_obs)
    #         elif name == "ACTION":
    #             modal_times.append(t_action)

    #     return torch.cat(modal_times, dim=-1)

    def _sample_flow_time_modal(self, batch_size: int, seq_len: int, device, dtype):
        """Sample modality-level time."""
        B = int(batch_size)
        T = int(seq_len)

        # 动作模态：正常采样流匹配的连续时间分布
        t_action = self._sample_interior_time((B, T, 1), device, dtype)
        
        # 观测模态：基础采样
        t_obs = self._sample_interior_time((B, T, 1), device, dtype)
        
        # 需要确保至少有一帧观测
        random_one_idx = torch.randint(0, T, (B, 1, 1), device=device)
        t_obs.scatter_(dim=1, index=random_one_idx, value=1.0)
        # --------------------------------------------------------

        modal_times = []
        for name in self.modal_names:
            if name == "VISUAL":
                modal_times.append(t_obs)
            elif name == "STATE":
                modal_times.append(t_obs)
            elif name == "ACTION":
                modal_times.append(t_action)

        return torch.cat(modal_times, dim=-1)

    def sample_training_schedule(self, batch_size: int, seq_len: int, device, dtype) -> Tensor:
        """
        Build the feature-level endpoint-heavy flow schedule.

        Each modality at each timestep receives one scalar t, then t is
        expanded across that modality's feature dimensions. VISUAL and STATE
        share the observation scalar; ACTION receives its own scalar.
        """
        t_modal = self._sample_flow_time_modal(batch_size, seq_len, device, dtype)
        return self._expand_modal_to_dim(t_modal)



    def _modal_losses(self, pred_velocity: Tensor, target_velocity: Tensor):
            pred_splits = torch.split(pred_velocity, self.modal_sizes, dim=-1)
            target_splits = torch.split(target_velocity, self.modal_sizes, dim=-1)
  
            # Dense loss by design: t=1 has zero target velocity but is not masked.
            return {
                name: F.mse_loss(pred, target, reduction="none") 
                for name, pred, target in zip(self.modal_names, pred_splits, target_splits)
            }

    def compute_loss(self, velocity_net: nn.Module, z1: Tensor, global_cond: Tensor = None):
        device, dtype = z1.device, z1.dtype
        batch_size, seq_len, _ = z1.shape

        z0 = self.sample_noise(z1.shape, device=device, dtype=dtype)

        t = self.sample_training_schedule(batch_size, seq_len, device=device, dtype=dtype)
        # 新的插值路径：z_t = (1 - (1-t)^2) * z1 + (1-t)^2 * z0
        # 自动处理边界，能把已知信息部分速度设置为0，同时在t=0附近提供更丰富的训练信号，促进模型学习更平滑的速度场
        # 参考Vejepa 2.1 密集预测损失，这是一种基于掩蔽的目标，所有标记——无论是可见上下文还是掩蔽标记——都对训练损失有贡献，鼓励显式的空间和时间基础

        # alpha = 1 - (1 - t) ** 2   # shape broadcast 自动处理
        # z_t = alpha * z1 + (1 - alpha) * z0   # 等价于 (1 - (1-t)^2)*z1 + (1-t)^2*z0
        # # 目标速度（自然包含 (1-t) 因子）
        # target_velocity = 2 * (1 - t) * (z1 - z0)

        z_t = t * z1 + (1 - t) * z0   # 等价于 (1 - (1-t)^2)*z1 + (1-t)^2*z0
        # 目标速度（自然包含 (1-t) 因子）
        target_velocity = (z1 - z0)

        pred_velocity = velocity_net(noisy_joint=z_t, t_joint=t, global_cond=global_cond)
        
        return self._modal_losses(pred_velocity, target_velocity)

    @torch.no_grad()
    def sample_ode(
        self,
        velocity_net: nn.Module,
        z_start: Tensor,
        t_start: Tensor,
        global_cond=None,
        num_steps=50,
    ):
        """
        Euler integration with native inpainting semantics.

        known:   t_start=1 -> dt=0, frozen,为已知条件
        unknown: t_start<1 -> integrated toward t=1
        """
        t_goal=torch.ones_like(t_start)
        dt = (t_goal - t_start) / num_steps
        z = z_start.clone()

        for i in range(num_steps):
            cur_t = t_start + i * dt
            velocity = velocity_net(noisy_joint=z, t_joint=cur_t, global_cond=global_cond)
            z = z + velocity * dt
        return z


class DynamicsTaskSolver:
    """Solve concrete completion masks supplied by the caller."""

    REQUIRED_MODALITIES = ("VISUAL", "STATE", "ACTION")

    def __init__(
        self,
        fm_algo: FlowMatching,
        modal_sizes_dict: dict,
        action_steps: int | None = None,
    ):
        self.fm = fm_algo
        self.action_steps = action_steps
        self.modal_names = list(modal_sizes_dict.keys())
        self.modal_sizes = list(modal_sizes_dict.values())
        self.total_dim = sum(self.modal_sizes)
        self.slices = self._build_slices()

        missing = [name for name in self.REQUIRED_MODALITIES if name not in self.slices]
        if missing:
            raise KeyError(f"Missing required modalities: {missing}")

        self.v_slice = self.slices["VISUAL"]
        self.s_slice = self.slices["STATE"]
        self.a_slice = self.slices["ACTION"]

    def _build_slices(self):
        slices = {}
        start = 0
        for name, size in zip(self.modal_names, self.modal_sizes):
            slices[name] = slice(start, start + size)
            start += size
        return slices

    def _solve(self, velocity_net, clean_seq, t_start, global_cond=None, num_steps=20):
        z_start = torch.where(t_start == 1.0, clean_seq, torch.randn_like(clean_seq))
        return self.fm.sample_ode(velocity_net, z_start, t_start, global_cond, num_steps)

    def _empty_mask(self, clean_seq):
        return torch.zeros_like(clean_seq)

    def predict_future(self, velocity_net, clean_seq,num_steps=20,n_obs_steps=1, global_cond=None):
        """
        Complete the trajectory from the provided t_start condition schedule.
        根据当前观测预测未来
        """
        t_start = self._empty_mask(clean_seq)
        t_start[:, :n_obs_steps, self.s_slice] = 1.0
        t_start[:, :n_obs_steps, self.v_slice] = 1.0
        return self._solve(velocity_net, clean_seq, t_start, global_cond, num_steps), t_start

    def generate_action(self, velocity_net, clean_seq, num_steps=20,n_obs_steps=1, global_cond=None):
        """
        Complete action tokens from the provided t_start condition schedule.
        Returns predicted actions and the completion mask.
        """
        pred_seq, t_start = self.predict_future(velocity_net, clean_seq, num_steps,n_obs_steps, global_cond)
        start = 0
        end = self.action_steps
        pred_action = pred_seq[:, start:end, self.a_slice]
        return pred_action, t_start

    def forward_dynamics(self, velocity_net, clean_seq, action_clean,  num_steps=20, global_cond=None):
        """Complete visual/state tokens from an explicit condition schedule."""

        t_start = self._empty_mask(clean_seq)
        t_start[:, 0, self.s_slice] = 1.0
        t_start[:, 0, self.v_slice] = 1.0
        t_start[:, :, self.a_slice] = 1.0
  
        clean_seq = clean_seq.clone()
        clean_seq[..., self.a_slice] = action_clean
        return self._solve(velocity_net, clean_seq, t_start, global_cond, num_steps), t_start

    def inverse_dynamics(self, velocity_net, clean_seq,  num_steps=20, global_cond=None):
        """Complete action tokens from an explicit condition schedule."""

        t_start = self._empty_mask(clean_seq)
        t_start[:, 0, self.s_slice] = 1.0
        t_start[:, 0, self.v_slice] = 1.0
        t_start[:, -1, self.s_slice] = 1.0
        t_start[:, -1, self.v_slice] = 1.0
        return self._solve(velocity_net, clean_seq, t_start, global_cond, num_steps), t_start


if __name__ == "__main__":
    class DummyVelocityNet(nn.Module):
        def forward(self, noisy_joint, t_joint, global_cond=None):
            return torch.zeros_like(noisy_joint)

    modal_dict = {"VISUAL": 3, "STATE": 2, "ACTION": 1}
    B, T = 2, 4
    total_dim = sum(modal_dict.values())

    fm = FlowMatching(modal_sizes_dict=modal_dict)
    solver = DynamicsTaskSolver(fm_algo=fm, modal_sizes_dict=modal_dict, action_steps=8)
    net = DummyVelocityNet()

    z1 = torch.randn(B, T, total_dim)
    condition = torch.randn(B, 10)

    modal_losses = fm.compute_loss(velocity_net=net, z1=z1, global_cond=condition)
    total_loss = sum(loss.mean() for loss in modal_losses.values())
    print("--- Training smoke test ---")
    print(f"Total loss: {total_loss.item():.4f}")
    print({name: round(loss.mean().item(), 4) for name, loss in modal_losses.items()})

    t = fm.sample_training_schedule(B, T, device=z1.device, dtype=z1.dtype)
    print("\n--- Time sampling smoke test ---")
    print(f"t value=s: {t.flatten().tolist()} ...")
    print(f"t range: [{t.min().item():.1f}, {t.max().item():.1f}]")
    print(f"has t=0: {bool((t == 0).any())}, has t=1: {bool((t == 1).any())}")

    t_start_forward = torch.zeros_like(z1)
    t_start_forward[:, :, solver.a_slice] = 1.0
    pred_seq, t_start_forward = solver.forward_dynamics(
        velocity_net=net,
        clean_seq=z1,
        action_clean=torch.randn(B, T, modal_dict["ACTION"]),
        num_steps=10,
        global_cond=condition,
    )
    t_start_future = torch.zeros_like(z1)
    t_start_future[:, :2, solver.v_slice] = 1.0
    t_start_future[:, :2, solver.s_slice] = 1.0
    pred_future, t_start_future = solver.predict_future(
        velocity_net=net, clean_seq=z1,  num_steps=10
    )
    t_start_inverse = torch.zeros_like(z1)
    t_start_inverse[:, :, solver.v_slice] = 1.0
    t_start_inverse[:, :, solver.s_slice] = 1.0
    _, t_start_inverse = solver.inverse_dynamics(
        velocity_net=net, clean_seq=z1,  num_steps=10
    )
    _, t_start_action = solver.generate_action(
        velocity_net=net, clean_seq=z1,  num_steps=10
    )

    print("\n--- Inference smoke test ---")
    print(f"Prediction shape ok: {pred_seq.shape == z1.shape and pred_future.shape == z1.shape}")

    def show_t_start_matrix(t_start, modal_slices, modal_names, sample=0, max_time=None):
        _, seq_len, _ = t_start.shape
        max_time = min(seq_len, 10) if max_time is None else max_time
        print("\nKnown mask by modality (first dim, first steps):")
        print("T: ", end="")
        for t_idx in range(max_time):
            print(f"{t_idx:4d}", end="")
        print()
        for name in modal_names:
            sl = modal_slices[name]
            row = [int(t_start[sample, t_idx, sl.start].item()) for t_idx in range(max_time)]
            print(f"{name[0]}: ", end="")
            for val in row:
                print(f" {val:3d}", end="")
            print()

    print("\n=== Forward Dynamics ===")
    show_t_start_matrix(t_start_forward, solver.slices, solver.modal_names, sample=0, max_time=T)
    print("\n=== Predict Future ===")
    show_t_start_matrix(t_start_future, solver.slices, solver.modal_names, sample=0, max_time=T)
    print("\n=== Inverse Dynamics ===")
    show_t_start_matrix(t_start_inverse, solver.slices, solver.modal_names, sample=0, max_time=T)
    print("\n=== Generate Action ===")
    show_t_start_matrix(t_start_action, solver.slices, solver.modal_names, sample=0, max_time=T)
