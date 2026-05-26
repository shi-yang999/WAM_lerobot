"""
Flow Matching utilities for unified trajectory completion.

Convention:
    z_t = t * z1 + (1 - t) * z0
    t=0 -> noise, t=1 -> clean data
    target velocity = z1 - z0

Training uses t for two related but different meanings:
    known token:   t=1, z_t=z1, no velocity loss
    unknown token: t in [0, 1), including exact 0 starts, with velocity loss
"""

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


# from .optimal_transport import OTPlanSampler


@dataclass(frozen=True)
class FlowTrainingBatch:
    """Feature-level training schedule."""

    t: Tensor
    loss_mask: Tensor


class FlowMatching:
    """Stateless Flow Matching algorithm component."""

    DEFAULT_MODAL_SIZES = {"VISUAL": 324, "STATE": 7, "ACTION": 7}
    TIME_STYLE_PROBS = (0.25, 0.25, 0.50)  # global, temporal, per-modality
    TASK_PROBS = (0.20, 0.35, 0.15, 0.20, 0.10)  # random, policy, obs-prefix, forward, goal
    POLICY_INFERENCE_SCHEDULE_PROB = 0.25
    POLICY_INFERENCE_ZERO_START_PROB = 0.50

    def __init__(
        self,
        time_sampling: str = "uniform",
        modal_sizes_dict: dict | None = None,
        time_eps: float = 1e-4,
        zero_start_prob: float = 0.10,
        random_known_prob: float = 0.35,
        policy_prefix_len: int = 1,
        task_probs: tuple[float, ...] | None = None,
        policy_inference_schedule_prob: float | None = None,
        policy_inference_zero_start_prob: float | None = None,
    ):
        if modal_sizes_dict is None:
            modal_sizes_dict = self.DEFAULT_MODAL_SIZES

        if time_sampling == "uniform":
            self.time_distribution = torch.distributions.Uniform(low=0.0, high=1.0)
        elif time_sampling == "beta":
            self.time_distribution = torch.distributions.Beta(1.5, 1.0)
        else:
            raise ValueError(f"Unknown time_sampling: {time_sampling}")

        self.modal_sizes_dict = dict(modal_sizes_dict)
        self.modal_names = list(modal_sizes_dict.keys())
        self.modal_sizes = list(modal_sizes_dict.values())
        self.num_modals = len(self.modal_sizes)
        self.total_dim = sum(self.modal_sizes)

        self.time_eps = time_eps
        self.zero_start_prob = zero_start_prob
        self.random_known_prob = random_known_prob
        self.policy_prefix_len = max(1, int(policy_prefix_len))
        self.task_probs = tuple(task_probs) if task_probs is not None else self.TASK_PROBS
        self.policy_inference_schedule_prob = (
            self.POLICY_INFERENCE_SCHEDULE_PROB
            if policy_inference_schedule_prob is None
            else float(policy_inference_schedule_prob)
        )
        self.policy_inference_zero_start_prob = (
            self.POLICY_INFERENCE_ZERO_START_PROB
            if policy_inference_zero_start_prob is None
            else float(policy_inference_zero_start_prob)
        )
        # self.ot_sampler = OTPlanSampler(method="exact")

    def sample_noise(self, shape, device=None, dtype=None):
        return torch.randn(shape, device=device, dtype=dtype)

    def _probs(self, values, device):
        return torch.tensor(values, device=device, dtype=torch.float32)

    def _sample_interior_time(self, shape, device, dtype):
        t = self.time_distribution.sample(shape).to(device=device, dtype=dtype)
        return t.clamp(self.time_eps, 1.0 - self.time_eps)

    def _modal_selector(self, names: tuple[str, ...], device):
        return torch.tensor([name in names for name in self.modal_names], device=device, dtype=torch.bool)

    def _expand_modal_to_dim(self, modal_tensor: Tensor):
        repeats = torch.tensor(self.modal_sizes, device=modal_tensor.device)
        return torch.repeat_interleave(modal_tensor, repeats=repeats, dim=-1)

    def _sample_flow_time_modal(self, batch_size: int, seq_len: int, device, dtype):
        """Sample continuous flow time before applying completion conditions."""
        B, T, M = batch_size, seq_len, self.num_modals
        style = torch.multinomial(self._probs(self.TIME_STYLE_PROBS, device), B, replacement=True).view(B, 1, 1)

        global_t = self._sample_interior_time((B, 1, 1), device, dtype).expand(B, T, M)
        temporal_t = self._sample_interior_time((B, T, 1), device, dtype).expand(B, T, M)
        modal_t = self._sample_interior_time((B, T, M), device, dtype)

        return torch.where(style == 0, global_t, torch.where(style == 1, temporal_t, modal_t))

    def _sample_known_mask_modal(self, batch_size: int, seq_len: int, device):
        """Sample known tokens for random, policy, forward-dynamics, and goal-completion tasks."""
        B, T, M = batch_size, seq_len, self.num_modals
        task = torch.multinomial(self._probs(self.task_probs, device), B, replacement=True).view(B, 1, 1)

        time = torch.arange(T, device=device).view(1, T, 1)
        policy_prefix = min(self.policy_prefix_len, T)
        policy_prefix_mask = time < policy_prefix
        random_prefix = torch.randint(1, T + 1, (B, 1, 1), device=device)
        random_prefix_mask = time < random_prefix
        last_mask = time == (T - 1)

        obs = self._modal_selector(("VISUAL", "STATE"), device).view(1, 1, M)
        action = self._modal_selector(("ACTION",), device).view(1, 1, M)
        random_known = torch.rand(B, T, M, device=device) < self.random_known_prob

        known = (
            ((task == 0) & random_known)
            | ((task == 1) & policy_prefix_mask & obs)
            | ((task == 2) & random_prefix_mask & obs)
            | ((task == 3) & ((policy_prefix_mask & obs) | action))
            | ((task == 4) & ((policy_prefix_mask | last_mask) & obs))
        )
        return self._avoid_degenerate_mask(known)

    def _policy_known_mask_modal(self, batch_size: int, seq_len: int, device):
        """Known mask used by online action inference: prefix observations are clean."""
        B, T, M = batch_size, seq_len, self.num_modals
        time = torch.arange(T, device=device).view(1, T, 1)
        policy_prefix = min(self.policy_prefix_len, T)
        policy_prefix_mask = time < policy_prefix
        obs = self._modal_selector(("VISUAL", "STATE"), device).view(1, 1, M)
        known = policy_prefix_mask.expand(B, T, M) & obs
        return self._avoid_degenerate_mask(known)

    @staticmethod
    def _avoid_degenerate_mask(known: Tensor):
        """Keep every sample from becoming entirely known or entirely unknown."""
        B = known.shape[0]
        flat = known.view(B, -1)
        if flat.shape[1] <= 1:
            return known

        all_known = flat.all(dim=1)
        if all_known.any():
            rows = all_known.nonzero(as_tuple=True)[0]
            cols = torch.randint(flat.shape[1], (rows.numel(),), device=known.device)
            flat[rows, cols] = False

        all_unknown = ~flat.any(dim=1)
        if all_unknown.any():
            rows = all_unknown.nonzero(as_tuple=True)[0]
            cols = torch.randint(flat.shape[1], (rows.numel(),), device=known.device)
            flat[rows, cols] = True

        return known

    def sample_training_schedule(self, batch_size: int, seq_len: int, device, dtype) -> FlowTrainingBatch:
        """
        Build a feature-level completion schedule.

        known:   t=1, clean condition, no velocity loss
        unknown: t in [0,1), sometimes exact 0, with velocity loss
        """
        t_modal = self._sample_flow_time_modal(batch_size, seq_len, device, dtype)
        known = self._sample_known_mask_modal(batch_size, seq_len, device)

        use_policy_inference = (
            torch.rand(batch_size, 1, 1, device=device) < self.policy_inference_schedule_prob
        )
        if use_policy_inference.any():
            policy_known = self._policy_known_mask_modal(batch_size, seq_len, device)
            policy_t = self._sample_interior_time((batch_size, 1, 1), device, dtype).expand_as(t_modal)
            known = torch.where(use_policy_inference, policy_known, known)
            t_modal = torch.where(use_policy_inference, policy_t, t_modal)

        random_zero_start = (
            (~use_policy_inference)
            & (~known)
            & (torch.rand_like(t_modal) < self.zero_start_prob)
        )
        policy_zero_start = (
            use_policy_inference
            & (~known)
            & (torch.rand(batch_size, 1, 1, device=device) < self.policy_inference_zero_start_prob)
        )
        zero_start = random_zero_start | policy_zero_start

        t_modal = t_modal.masked_fill(zero_start, 0.0).masked_fill(known, 1.0)
        loss_mask_modal = (~known).to(dtype)

        return FlowTrainingBatch(
            t=self._expand_modal_to_dim(t_modal),
            loss_mask=self._expand_modal_to_dim(loss_mask_modal),
        )

    def sample_time_joint(self, batch_size, seq_len, dim, device, dtype, return_loss_mask: bool = False):
        """Backward-compatible wrapper used by tests and diagnostics."""
        if dim != self.total_dim:
            raise ValueError(f"Expected joint dim {self.total_dim}, got {dim}.")
        schedule = self.sample_training_schedule(batch_size, seq_len, device=device, dtype=dtype)
        return (schedule.t, schedule.loss_mask) if return_loss_mask else schedule.t

    @staticmethod
    def _masked_mse(pred: Tensor, target: Tensor, mask: Tensor):
        loss = F.mse_loss(pred, target, reduction="none") * mask
        return loss / mask.mean().clamp_min(1e-6)

    def _modal_losses(self, pred_velocity: Tensor, target_velocity: Tensor, loss_mask: Tensor):
        pred_splits = torch.split(pred_velocity, self.modal_sizes, dim=-1)
        target_splits = torch.split(target_velocity, self.modal_sizes, dim=-1)
        mask_splits = torch.split(loss_mask, self.modal_sizes, dim=-1)
        return {
            name: self._masked_mse(pred, target, mask)
            for name, pred, target, mask in zip(self.modal_names, pred_splits, target_splits, mask_splits)
        }

    def compute_loss(self, velocity_net: nn.Module, z1: Tensor, global_cond: Tensor = None):
        device, dtype = z1.device, z1.dtype
        batch_size, seq_len, _ = z1.shape

        z0 = self.sample_noise(z1.shape, device=device, dtype=dtype)
        # Optional OT pairing can be inserted here by reordering z0 against z1.

        schedule = self.sample_training_schedule(batch_size, seq_len, device=device, dtype=dtype)
        z_t = schedule.t * z1 + (1.0 - schedule.t) * z0
        target_velocity = z1 - z0

        pred_velocity = velocity_net(noisy_joint=z_t, t_joint=schedule.t, global_cond=global_cond)
        return self._modal_losses(pred_velocity, target_velocity, schedule.loss_mask)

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

        known:   t_start=1 -> dt=0, frozen
        unknown: t_start<1 -> integrated toward t=1
        """
        dt = (torch.ones_like(t_start) - t_start) / num_steps
        z = z_start.clone()

        for i in range(num_steps):
            cur_t = t_start + i * dt
            velocity = velocity_net(noisy_joint=z, t_joint=cur_t, global_cond=global_cond)
            z = z + velocity * dt
        return z


class DynamicsTaskSolver:
    """Build concrete completion masks for policy, forward, and inverse dynamics tasks."""

    REQUIRED_MODALITIES = ("VISUAL", "STATE", "ACTION")

    def __init__(
        self,
        fm_algo: FlowMatching,
        modal_sizes_dict: dict,
        history_len: int = 1,
        action_steps: int | None = None,
    ):
        self.fm = fm_algo
        self.history_len = history_len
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
        assert self.history_len >= 0, "history_len must be non-negative"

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

    def _mark_obs(self, t_start, time_slice, value=1.0):
        t_start[:, time_slice, self.v_slice] = value
        t_start[:, time_slice, self.s_slice] = value

    def predict_future(self, velocity_net, clean_seq, num_steps=20, global_cond=None):
        """
        Given current/history visual-state observations, complete the future trajectory.

        This is the generic rollout task: observed visual/state tokens are conditions;
        future visual/state/action tokens are unknown and solved by completion.
        """
        t_start = self._empty_mask(clean_seq)
        self._mark_obs(t_start, slice(0, self.history_len + 1))
        return self._solve(velocity_net, clean_seq, t_start, global_cond, num_steps), t_start

    def generate_action(self, velocity_net, clean_seq, num_steps=20, global_cond=None):
        """
        Given observed visual/state history, complete the future action trajectory.
        Returns predicted actions and the completion mask.
        """
        pred_seq, t_start = self.predict_future(velocity_net, clean_seq, num_steps, global_cond)
        start = self.history_len
        end = None if self.action_steps is None else start + self.action_steps
        pred_action = pred_seq[:, start:end, self.a_slice]
        return pred_action, t_start

    def forward_dynamics(self, velocity_net, clean_seq, action_clean, num_steps=20, global_cond=None):
        """Given history and all actions, complete future visual/state trajectory."""
        t_start = self._empty_mask(clean_seq)
        self._mark_obs(t_start, slice(0, self.history_len + 1))
        t_start[:, :, self.a_slice] = 1.0

        clean_seq = clean_seq.clone()
        clean_seq[..., self.a_slice] = action_clean
        return self._solve(velocity_net, clean_seq, t_start, global_cond, num_steps), t_start

    def inverse_dynamics(self, velocity_net, clean_seq, history_obs=None, num_steps=20, global_cond=None):
        """Given history and final visual/state target, complete the action trajectory."""
        t_start = self._empty_mask(clean_seq)
        self._mark_obs(t_start, slice(0, self.history_len + 1))
        self._mark_obs(t_start, -1)
        return self._solve(velocity_net, clean_seq, t_start, global_cond, num_steps), t_start


if __name__ == "__main__":
    class DummyVelocityNet(nn.Module):
        def forward(self, noisy_joint, t_joint, global_cond=None):
            return torch.zeros_like(noisy_joint)

    modal_dict = {"VISUAL": 324, "STATE": 7, "ACTION": 7}
    B, T = 4, 16
    total_dim = sum(modal_dict.values())

    fm = FlowMatching(time_sampling="uniform", modal_sizes_dict=modal_dict)
    solver = DynamicsTaskSolver(fm_algo=fm, modal_sizes_dict=modal_dict, history_len=4)
    net = DummyVelocityNet()

    z1 = torch.randn(B, T, total_dim)
    condition = torch.randn(B, 10)

    modal_losses = fm.compute_loss(velocity_net=net, z1=z1, global_cond=condition)
    total_loss = sum(loss.mean() for loss in modal_losses.values())
    print("--- Training smoke test ---")
    print(f"Total loss: {total_loss.item():.4f}")
    print({name: round(loss.mean().item(), 4) for name, loss in modal_losses.items()})

    t, loss_mask = fm.sample_time_joint(B, T, total_dim, z1.device, z1.dtype, return_loss_mask=True)
    print(f"t range: [{t.min().item():.1f}, {t.max().item():.1f}]")
    print(f"has t=0: {bool((t == 0).any())}, has t=1: {bool((t == 1).any())}")
    print(f"unknown ratio: {loss_mask.mean().item():.3f}")

    pred_seq, t_start_forward = solver.forward_dynamics(
        velocity_net=net,
        clean_seq=z1,
        action_clean=torch.randn(B, T, modal_dict["ACTION"]),
        num_steps=10,
        global_cond=condition,
    )
    pred_future, t_start_future = solver.predict_future(velocity_net=net, clean_seq=z1, num_steps=10)
    _, t_start_inverse = solver.inverse_dynamics(velocity_net=net, clean_seq=z1, num_steps=10)
    _, t_start_action = solver.generate_action(velocity_net=net, clean_seq=z1, num_steps=10)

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
