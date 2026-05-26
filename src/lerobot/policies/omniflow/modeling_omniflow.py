# modeling_omniflow.py (精简版)
# ============================================================
# OmniFlow with frozen DINO patch-space completion
# ============================================================

import torch
import torch.nn as nn
import torch.nn.functional as F
import einops
import timm

from collections import deque

from lerobot.utils.constants import ACTION
from lerobot.policies.pretrained import PreTrainedPolicy
from lerobot.policies.utils import populate_queues

from .configuration_omniflow import OmniFlowConfig
from .dit import DiTOmniFlow
from .flow_matching import FlowMatching, DynamicsTaskSolver


# ============================================================
# 1. Vision Encoder
# ============================================================

class VisionEncoder(nn.Module):
    def __init__(self, backbone_name: str, output_mode: str = "pooled"):
        super().__init__()
        if output_mode not in ("pooled", "patch"):
            raise ValueError(f"Unknown vision output mode: {output_mode}")
        self.output_mode = output_mode

        self.backbone = timm.create_model(backbone_name, pretrained=True, num_classes=0)
        self.feature_dim = self.backbone.num_features
        data_config = timm.data.resolve_model_data_config(self.backbone)
        self.input_size = tuple(data_config.get("input_size", (3, 224, 224))[-2:])
        mean = torch.tensor(data_config.get("mean", (0.485, 0.456, 0.406)), dtype=torch.float32)
        std = torch.tensor(data_config.get("std", (0.229, 0.224, 0.225)), dtype=torch.float32)
        self.register_buffer("image_mean", mean.view(1, 3, 1, 1), persistent=False)
        self.register_buffer("image_std", std.view(1, 3, 1, 1), persistent=False)

        # Freeze backbone
        for p in self.backbone.parameters():
            p.requires_grad = False
        self.backbone.eval()

        self.patch_size = self.backbone.patch_embed.patch_size[0]
        self.orig_h = self.input_size[0] // self.patch_size
        self.orig_w = self.input_size[1] // self.patch_size
        self.orig_num_patches = self.orig_h * self.orig_w
        self.num_patches = self.orig_num_patches if output_mode == "patch" else 1

    def train(self, mode: bool = True):
        super().train(mode)
        self.backbone.eval()
        return self

    def _preprocess(self, x):
        x = x.float()
        if x.numel() > 0 and x.detach().amax() > 2.0:
            x = x / 255.0
        x = F.interpolate(x, size=self.input_size, mode="bicubic", align_corners=False, antialias=True)
        return (x - self.image_mean) / self.image_std

    @torch.no_grad()
    def forward(self, x):
        self.backbone.eval()
        x = self._preprocess(x)
        feat = self.backbone.forward_features(x)
        if self.output_mode == "patch":
            return feat[:, self.backbone.num_prefix_tokens:, :]
        return self.backbone.forward_head(feat, pre_logits=True).unsqueeze(1)


# ============================================================
# 2. MultiModal Encoder
# ============================================================

class MultiModalEncoder(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.horizon = config.horizon
        self.n_obs = config.n_obs_steps
        self.image_keys = list(getattr(config, "image_features", {}).keys())
        self.use_image = len(self.image_keys) > 0

        if self.use_image:
            self.rgb = VisionEncoder(
                config.vision_backbone,
                output_mode=getattr(config, "vision_feature_mode", "pooled"),
            )
            self.vis_dim_single = self.rgb.feature_dim
            self.num_patches = self.rgb.num_patches
            self.num_cam = len(self.image_keys)
            self.v_dim = self.vis_dim_single * self.num_patches * self.num_cam
        else:
            self.vis_dim_single = 0
            self.num_patches = 0
            self.num_cam = 0
            self.v_dim = 0

        self.s_dim = 0
        rs = getattr(config, "robot_state_feature", None)
        es = getattr(config, "env_state_feature", None)
        if rs is not None:
            self.s_dim += rs.shape[0]
        if es is not None:
            self.s_dim += es.shape[0]

        self.a_dim = config.action_feature.shape[0]

    def _pad_or_truncate(self, x, target_len):
        T = x.shape[1]
        if T > target_len:
            return x[:, :target_len]
        elif T < target_len:
            pad_shape = list(x.shape)
            pad_shape[1] = target_len - T
            pad = torch.randn(pad_shape, device=x.device, dtype=x.dtype)
            return torch.cat([x, pad], dim=1)
        return x

    def _stack_images(self, batch):
        imgs = []
        for key in self.image_keys:
            x = batch[key]
            if x.ndim == 4:
                x = x.unsqueeze(1)
            imgs.append(x)
        T_max = max(v.shape[1] for v in imgs)
        aligned = []
        for x in imgs:
            if x.shape[1] != T_max:
                pad_shape = list(x.shape)
                pad_shape[1] = T_max
                out = torch.zeros(*pad_shape, device=x.device, dtype=x.dtype)
                out[:, :x.shape[1]] = x
                x = out
            aligned.append(x)
        return torch.stack(aligned, dim=2)

    def _encode_images(self, images):
        B, T, N = images.shape[:3]
        flat = einops.rearrange(images, "b t n c h w -> (b t n) c h w")
        feat = self.rgb(flat)
        feat = F.layer_norm(feat, feat.shape[-1:])
        feat = einops.rearrange(feat, "(b t n) p d -> b t n p d", b=B, t=T, n=N)
        feat = einops.rearrange(feat, "b t n p d -> b t (n p d)")
        return feat

    def forward(self, batch):
        ref = batch.get("observation.state", batch.get("action", next(iter(batch.values()))))
        device, dtype, B = ref.device, ref.dtype, ref.shape[0]
        horizon = self.horizon

        if self.use_image:
            images = self._stack_images(batch)
            images = self._pad_or_truncate(images, horizon)
            x_vis = self._encode_images(images)
        else:
            x_vis = torch.zeros(B, horizon, 0, device=device, dtype=dtype)

        state_parts = []
        if "observation.state" in batch:
            state_parts.append(self._pad_or_truncate(batch["observation.state"], horizon))
        if "observation.environment_state" in batch:
            state_parts.append(self._pad_or_truncate(batch["observation.environment_state"], horizon))
        if state_parts:
            x_state = torch.cat(state_parts, dim=-1)
        else:
            x_state = torch.zeros(B, horizon, self.s_dim, device=device, dtype=dtype)

        if "action" in batch:
            x_act = batch["action"]
        else:
            x_act = torch.zeros(B, horizon, self.a_dim, device=device, dtype=dtype)
        x_act = self._pad_or_truncate(x_act, horizon)

        return torch.cat([x_vis, x_state, x_act], dim=-1)


# ============================================================
# 3. OmniFlow Model
# ============================================================

class OmniFlowModel(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.encoder = MultiModalEncoder(config)

        joint_dim = self.encoder.v_dim + self.encoder.s_dim + self.encoder.a_dim
        modal_sizes = {
            "VISUAL": self.encoder.v_dim,
            "STATE": self.encoder.s_dim,
            "ACTION": self.encoder.a_dim,
        }

        self.velocity_net = DiTOmniFlow(
            joint_dim=joint_dim,
            seq_len=config.horizon,
            time_dim=getattr(config, "frequency_embedding_dim", 256),
            hidden_dim=getattr(config, "hidden_dim", 512),
            num_blocks=getattr(config, "num_blocks", 4),
            dropout=getattr(config, "dropout", 0.1),
            nhead=getattr(config, "num_heads", 8),
            modal_sizes=list(modal_sizes.values()),
        )

        self.flow = FlowMatching(modal_sizes_dict=modal_sizes)
        self.solver = DynamicsTaskSolver(
            fm_algo=self.flow,
            modal_sizes_dict=modal_sizes,
            action_steps=config.n_action_steps,
        )
        self.steps = getattr(config, "num_inference_steps", 10)

    def compute_loss(self, batch):
        z = self.encoder(batch)

        valid_mask = None
        if self.config.do_mask_loss_for_padding and "action_is_pad" in batch:
            pad_flag = batch["action_is_pad"]
            pad_flag = self.encoder._pad_or_truncate(
                pad_flag.unsqueeze(-1),
                self.encoder.horizon,
            ).squeeze(-1).bool()
            valid_mask = ~pad_flag

        losses = self.flow.compute_loss(self.velocity_net, z1=z)

        def reduce(v):
            if valid_mask is None:
                return v.mean()

            mask = valid_mask.unsqueeze(-1).expand_as(v)
            return v[mask].mean() if mask.any() else v.sum() * 0.0

        reduced = {k: reduce(v) for k, v in losses.items()}

        weights = {
            "ACTION": getattr(self.config, "action_loss_weight", 1.0),
            "STATE": getattr(self.config, "state_loss_weight", 0.0),
            "VISUAL": getattr(self.config, "visual_loss_weight", 0.0),
        }

        total = sum(
            weights.get(k, 0.0) * reduced[k]
            for k in reduced
        )

        logs = {}
        for k, v in reduced.items():
            w = weights.get(k, 0.0)
            logs[f"loss_{k.lower()}"] = v.detach().item()
            logs[f"loss_{k.lower()}_weighted"] = (w * v).detach().item()

        logs["total_loss"] = total.detach().item()

        return total, logs



    @torch.no_grad()
    def complete(self, batch, task: str):
        z = self.encoder(batch)
        pred, _ = self.solver.generate_action(
            self.velocity_net,
            clean_seq=z,
            num_steps=self.steps,
            n_obs_steps=self.config.n_obs_steps
        )

        return pred, z


# ============================================================
# 4. Policy Wrapper
# ============================================================

class OmniFlowPolicy(PreTrainedPolicy):
    config_class = OmniFlowConfig
    name = "OmniFlowPolicy"

    def __init__(self, config, **kwargs):
        super().__init__(config)
        config.validate_features()
        self.config = config
        self.model = OmniFlowModel(config)
        self.reset()

    def get_optim_params(self):
        return self.model.parameters()

    def reset(self):
        self._queues = {
            "observation.state": deque(maxlen=self.config.n_obs_steps),
            "action": deque(maxlen=self.config.n_action_steps),
        }
        for k in getattr(self.config, "image_features", {}).keys():
            self._queues[k] = deque(maxlen=self.config.n_obs_steps)
        if getattr(self.config, "env_state_feature", None) is not None:
            self._queues["observation.environment_state"] = deque(maxlen=self.config.n_obs_steps)

    @torch.no_grad()
    def predict_action_chunk(self, batch):
        if ACTION in batch:
            batch = dict(batch)
            batch.pop(ACTION)
        queue_batch = {
            k: torch.stack(list(v), dim=1)
            for k, v in self._queues.items()
            if k in batch and len(v) > 0
        }
        actions, _ = self.model.complete(queue_batch, task="action")
        return actions

    @torch.no_grad()
    def select_action(self, batch):
        self.eval()
        if ACTION in batch:
            batch = dict(batch)
            batch.pop(ACTION)
        self._queues = populate_queues(self._queues, batch)

        if len(self._queues["action"]) == 0:
            actions = self.predict_action_chunk(batch)
            self._queues["action"].extend(actions.transpose(0, 1))
        return self._queues["action"].popleft()

    def forward(self, batch):
        return self.model.compute_loss(batch)
