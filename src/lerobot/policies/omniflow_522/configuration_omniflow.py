#!/usr/bin/env python

# Copyright 2025 Nur Muhammad Mahi Shafiullah,
# and The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
from dataclasses import dataclass, field

from lerobot.optim.optimizers import AdamConfig
from lerobot.optim.schedulers import DiffuserSchedulerConfig
from lerobot.configs.policies import PreTrainedConfig
from lerobot.configs.types import NormalizationMode


@PreTrainedConfig.register_subclass("omniflow")
@dataclass
class OmniFlowConfig(PreTrainedConfig):
    """Configuration class for OmniFlowPolicy.
    
    This policy uses a Flow Matching / DiT architecture with a Transformer Vision Backbone 
    (e.g., DinoV2) by default.
    """

    # Inputs / output structure
    n_obs_steps: int = 2
    # 预测步数
    horizon: int = 16
    # 实际执行步数
    n_action_steps: int = 8

    delay: int = 8

    # Inference
    num_inference_steps: int | None = 10

    use_proprioceptive: bool = True

    normalization_mapping: dict[str, NormalizationMode] = field(
        default_factory=lambda: {
            "VISUAL": NormalizationMode.IDENTITY,
            "STATE": NormalizationMode.MEAN_STD,
            "ACTION": NormalizationMode.MEAN_STD,
        }
    )

    drop_n_last_frames: int = 7

    # Architecture / modeling
    # Vision Backbone: HuggingFace model id (not a raw .pth filename).
    vision_backbone: str = "vit_small_patch16_dinov3.lvd1689m"
    # "pooled" models one compact DINO feature per frame/camera.
    # "patch" keeps the full spatial patch map for ablations/debugging.
    vision_feature_mode: str = "pooled"
    
    # Kept for compatibility; VisionEncoder now uses timm's model data config.
    crop_shape: tuple[int, int] | None = (224, 224) 
    crop_is_random: bool = True
    
    # Vision settings
    use_separate_rgb_encoder_per_camera: bool = False
    freeze_vision_backbone: bool = True

    # Diffusion Transformer (DiT) parameters
    frequency_embedding_dim: int = 256
    hidden_dim: int = 512
    num_blocks: int = 6
    num_heads: int = 16
    dropout: float = 0.1
    dim_feedforward: int = 2048
    activation: str = "gelu"

    clip_sample: bool = True
    clip_sample_range: float = 1.0



    # Loss computation
    do_mask_loss_for_padding: bool = False

    # Training presets
    optimizer_lr: float = 1e-4
    optimizer_betas: tuple = (0.95, 0.999)
    optimizer_eps: float = 1e-8
    optimizer_weight_decay: float = 1e-6
    scheduler_name: str = "cosine"
    scheduler_warmup_steps: int = 500
    
    training_steps: int = 100000

    def __post_init__(self):
        super().__post_init__()

        if self.vision_feature_mode not in ("pooled", "patch"):
            raise ValueError(
                f"`vision_feature_mode` must be 'pooled' or 'patch'. "
                f"Got {self.vision_feature_mode}."
            )

    def get_optimizer_preset(self) -> AdamConfig:
        return AdamConfig(
            lr=self.optimizer_lr,
            betas=self.optimizer_betas,
            eps=self.optimizer_eps,
            weight_decay=self.optimizer_weight_decay,
        )

    def get_scheduler_preset(self) -> DiffuserSchedulerConfig:
        return DiffuserSchedulerConfig(
            name=self.scheduler_name,
            num_warmup_steps=self.scheduler_warmup_steps,
        )

    def validate_features(self) -> None:
        # 这个方法需要在PreTrainedConfig的上下文中调用，
        # 确保image_features、env_state_feature和robot_state_feature属性存在
        pass

    @property
    def observation_delta_indices(self) -> list:
        return list(range(1 - self.n_obs_steps, 1 - self.n_obs_steps + self.horizon))

    @property
    def action_delta_indices(self) -> list:
        return list(range(1 - self.n_obs_steps, 1 - self.n_obs_steps + self.horizon))

    @property
    def reward_delta_indices(self) -> list | None:
        return None
