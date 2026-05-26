"""
Spatial Query Encoder for RADIO v4 spatial_features

用少量 learnable query tokens 做 Cross-Attention 查询 RADIO 密集空间特征，
替代原来只用 summary (CLS token) 的方案，大幅提升空间感知能力。
"""

import torch
import torch.nn as nn
from torch import Tensor


class SpatialQueryEncoder(nn.Module):
    """
    用 N 个 learnable query tokens 查询 RADIO spatial_features (B, T_patches, D)。

    RADIO 的 spatial_features 形状: (B, H*W, D)，其中 H=W=input_size/16。
    例如 224×224 输入 → 14×14=196 个 patch tokens，每个 D=1280 维。

    本模块通过 cross-attention 将 196×1280 压缩到 num_queries×query_dim，
    在保留空间信息的同时控制维度。
    """

    def __init__(
        self,
        embed_dim: int = 1280,        # RADIO spatial feature 维度
        num_queries: int = 16,        # learnable query 数量
        query_dim: int = 256,         # query 内部维度
        num_heads: int = 4,           # cross-attention 头数
        dropout: float = 0.0,
    ):
        super().__init__()
        self.num_queries = num_queries
        self.query_dim = query_dim
        self.embed_dim = embed_dim

        # Learnable query tokens
        self.query = nn.Parameter(torch.randn(1, num_queries, query_dim) * 0.02)

        # Cross-attention: queries attend to spatial features
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=query_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )

        # Project RADIO spatial features to query dimension
        self.proj_kv = nn.Sequential(
            nn.LayerNorm(embed_dim),
            nn.Linear(embed_dim, query_dim),
            nn.GELU(),
        )

        # Project queries
        self.proj_q = nn.Linear(query_dim, query_dim)

        # Output dimension
        self.output_dim = num_queries * query_dim

    def forward(self, spatial_features: Tensor) -> Tensor:
        """
        Args:
            spatial_features: (B, T_patches, D)  RADIO 展平的空间 token
                              T_patches = H×W (如 14×14=196)
                              D = embed_dim (如 1280)
        Returns:
            pooled: (B, num_queries * query_dim)  扁平化的查询结果
        """
        B = spatial_features.shape[0]

        # Project key/value: (B, T_patches, query_dim)
        kv = self.proj_kv(spatial_features)

        # Expand learnable query: (1, N, query_dim) → (B, N, query_dim)
        q = self.proj_q(self.query).expand(B, -1, -1)

        # Cross-attention: queries attend to spatial features
        out, _ = self.cross_attn(q, kv, kv)  # (B, N, query_dim)

        # Flatten to conditioning vector
        return out.flatten(start_dim=1)  # (B, N * query_dim)

    def get_output_dim(self) -> int:
        return self.num_queries * self.query_dim
