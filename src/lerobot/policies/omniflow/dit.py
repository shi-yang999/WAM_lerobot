import math
import torch
from torch import nn
import torch.nn.functional as F
from diffusers import ConfigMixin, ModelMixin
from diffusers.configuration_utils import register_to_config
import einops

# ==========================================
# 工具函数：安全的模态合并 (修复原 utils.py 的潜在形状问题)
# ==========================================
def safe_merge_modalities(expert_outputs, modality_masks, total_len, dim):
    """确保 merge 后的 tensor 具备完整的 (B * seq_len, dim) 形状"""
    device = expert_outputs[0].device
    dtype = expert_outputs[0].dtype
    merged = torch.empty((total_len, dim), device=device, dtype=dtype)
    for out, mask in zip(expert_outputs, modality_masks):
        merged[mask] = out
    return merged

# ==========================================
# 1. 支持并行时间步的复数域 RoPE
# ==========================================
class MultimodalRoPE(nn.Module):
    def __init__(self, dim: int, base: float = 10000.0):
        super().__init__()
        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2).float() / dim))
        self.register_buffer("inv_freq", inv_freq)

    def forward(self, T: int, num_modals: int, num_registers: int) -> torch.Tensor:
        device = self.inv_freq.device
        # 核心：不同模态的同一个时间步共享相同的绝对位置。
        # Register token 位于物理时间线之外，并彼此共享位置以保持无序性。
        # 例如 3 个模态，T=4，则 pos 为: [0,1,2,3, 0,1,2,3, 0,1,2,3, 4,4]
        pos_time = torch.arange(T, device=device).repeat(num_modals)
        pos_reg = torch.full((num_registers,), T, device=device, dtype=pos_time.dtype)
        pos = torch.cat([pos_time, pos_reg], dim=0)
        
        freqs = torch.einsum('i,j->ij', pos.type_as(self.inv_freq), self.inv_freq)
        freqs_float = freqs.to(torch.float32)
        return torch.polar(torch.ones_like(freqs_float), freqs_float)

def apply_rope_complex(x: torch.Tensor, freqs_cis: torch.Tensor) -> torch.Tensor:
    x_complex = torch.view_as_complex(x.float().reshape(*x.shape[:-1], -1, 2))
    freqs_cis = freqs_cis.unsqueeze(0).unsqueeze(0)
    x_rotated = torch.view_as_real(x_complex * freqs_cis).flatten(-2)
    return x_rotated.type_as(x)

# ==========================================
# 2. MOT 解耦架构核心组件
# ==========================================
class MOTFlashSelfAttention(nn.Module):
    """结合了 MOT 机制与 FlashAttention 加速的多头注意力"""
    def __init__(self, dim: int, heads: int, dim_head: int, dropout: float, n_modalities: int):
        super().__init__()
        self.heads = heads
        self.dim_head = dim_head
        self.n_modalities = n_modalities
        self.dropout = dropout

        # 为每个模态分配独立的 Q, K, V 和 O 投影矩阵
        self.wq = nn.ModuleList([nn.Linear(dim, heads * dim_head, bias=False) for _ in range(n_modalities)])
        self.wk = nn.ModuleList([nn.Linear(dim, heads * dim_head, bias=False) for _ in range(n_modalities)])
        self.wv = nn.ModuleList([nn.Linear(dim, heads * dim_head, bias=False) for _ in range(n_modalities)])
        self.wo = nn.ModuleList([nn.Linear(heads * dim_head, dim, bias=True) for _ in range(n_modalities)])
        
    def forward(self, x_flat, freqs_cis, modality_masks, B, S):
        out_q, out_k, out_v = [], [], []
        
        # 1. 模态独立投影 QKV
        for i in range(self.n_modalities):
            xi = x_flat[modality_masks[i]]
            out_q.append(self.wq[i](xi))
            out_k.append(self.wk[i](xi))
            out_v.append(self.wv[i](xi))

        total_len = B * S
        dim_qkv = self.heads * self.dim_head
        
        # 合并后形状转为 (B, S, H, D_head)
        q = safe_merge_modalities(out_q, modality_masks, total_len, dim_qkv).view(B, S, self.heads, self.dim_head)
        k = safe_merge_modalities(out_k, modality_masks, total_len, dim_qkv).view(B, S, self.heads, self.dim_head)
        v = safe_merge_modalities(out_v, modality_masks, total_len, dim_qkv).view(B, S, self.heads, self.dim_head)

        # 2. 轴转置并应用 RoPE (形状 -> B, H, S, D_head)
        q = apply_rope_complex(q.transpose(1, 2), freqs_cis)
        k = apply_rope_complex(k.transpose(1, 2), freqs_cis)
        v = v.transpose(1, 2)

        # 3. 统一的高效注意力计算 (跨模态交互发生在这里)
        out = F.scaled_dot_product_attention(q, k, v, dropout_p=self.dropout if self.training else 0.0)
        
        # 转回 (B * S, D)
        out_flat = out.transpose(1, 2).reshape(total_len, -1)

        # 4. 模态独立的 Output 投影；不做末端归一化，保留 token 级残差幅度。
        expert_outs = []
        for i in range(self.n_modalities):
            xi = out_flat[modality_masks[i]]
            xo = self.wo[i](xi)
            expert_outs.append(xo)

        dim = x_flat.shape[-1]
        return safe_merge_modalities(expert_outs, modality_masks, total_len, dim).view(B, S, -1)

class MOTSwiGLUFeedForward(nn.Module):
    """MOT 机制的前馈神经网络"""
    def __init__(self, dim: int, hidden_dim: int, dropout: float, n_modalities: int):
        super().__init__()
        self.n_modalities = n_modalities
        
        self.projs = nn.ModuleList([nn.Linear(dim, hidden_dim * 2) for _ in range(n_modalities)])
        self.outs = nn.ModuleList([nn.Linear(hidden_dim, dim) for _ in range(n_modalities)])
        self.dropout = nn.Dropout(dropout)

    def forward(self, x_flat, modality_masks, B, S):
        expert_outs = []
        for i in range(self.n_modalities):
            xi = x_flat[modality_masks[i]]
            gate_out, val_out = self.projs[i](xi).chunk(2, dim=-1)
            xo = self.outs[i](val_out * F.silu(gate_out))
            xo = self.dropout(xo)
            expert_outs.append(xo)
            
        total_len = B * S
        dim = x_flat.shape[-1]
        return safe_merge_modalities(expert_outs, modality_masks, total_len, dim).view(B, S, -1)

class JointDiTMOTBlock(nn.Module):
    def __init__(self, dim: int, heads: int, dim_head: int, dropout: float, n_modalities: int):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.attn = MOTFlashSelfAttention(dim, heads, dim_head, dropout, n_modalities)
        
        self.norm2 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.mlp = MOTSwiGLUFeedForward(dim, dim * 4, dropout, n_modalities)
        
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(dim, 6 * dim, bias=True)
        )

    def forward(self, x: torch.Tensor, temb: torch.Tensor, freqs_cis: torch.Tensor, modality_masks: list) -> torch.Tensor:
        B, S, D = x.shape
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.adaLN_modulation(temb).chunk(6, dim=-1)

        # Attention block
        x_mod = self.norm1(x) * (1 + scale_msa) + shift_msa
        x_mod_flat = x_mod.view(-1, D)
        attn_out = self.attn(x_mod_flat, freqs_cis, modality_masks, B, S)
        x = x + gate_msa * attn_out

        # FFN block
        x_mod2 = self.norm2(x) * (1 + scale_mlp) + shift_mlp
        x_mod2_flat = x_mod2.view(-1, D)
        mlp_out = self.mlp(x_mod2_flat, modality_masks, B, S)
        x = x + gate_mlp * mlp_out
        
        return x

# ==========================================
# 3. 顶层网络与时间编码器
# ==========================================
class SinusoidalTimeEmbedding(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim
        half_dim = dim // 2
        freqs = torch.exp(-math.log(10000) * torch.arange(half_dim).float() / half_dim)
        self.register_buffer('freqs', freqs)

    def forward(self, t):
        #  放大时间 t，使 Sinusoidal 编码对 Flow Matching 的 [0,1] 小数域生效
        t = t * 1000.0
        t = t.unsqueeze(-1)  
        args = t * self.freqs  
        emb = torch.cat([args.sin(), args.cos()], dim=-1)
        return emb

class TimestepEncoder(nn.Module):
    def __init__(self, hidden_dim, embed_dim=16):
        super().__init__()
        self.sin_emb = SinusoidalTimeEmbedding(embed_dim)
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

    def forward(self, t_scalar):
        # 期望 t_scalar 形状: (B, T) 或更复杂，我们单独对标量编码
        emb = self.sin_emb(t_scalar)
        return self.mlp(emb)

class DiTOmniFlow(ModelMixin, ConfigMixin):
    @register_to_config
    def __init__(
        self, joint_dim: int, seq_len: int, modal_sizes: list,
        time_dim: int = 256, hidden_dim: int = 512, num_blocks: int = 4,
        dropout: float = 0.1, nhead: int = 8, num_registers: int = 2,
    ):
        super().__init__()
        self.joint_dim = joint_dim
        self.seq_len = seq_len
        self.num_registers = num_registers
        self.modal_sizes = modal_sizes
        self.num_modals = len(modal_sizes)
        
        # 加上寄存器模态，总专家数为 num_modals + 1
        self.n_experts = self.num_modals + 1
        head_dim = hidden_dim // nhead

        # 核心改造点 1：取代单一大线性层，使用独立 Input 投影矩阵拉平鸿沟
        self.input_projs = nn.ModuleList([
            nn.Sequential(nn.Linear(dim * 2, hidden_dim * 2), nn.Mish(), nn.Linear(hidden_dim * 2, hidden_dim))
            for dim in self.modal_sizes
        ])
        
        self.registers = nn.Parameter(torch.empty(1, num_registers, hidden_dim).normal_(std=0.02))
        self.rope = MultimodalRoPE(dim=head_dim)
        self.time_encoder = TimestepEncoder(hidden_dim=hidden_dim, embed_dim=time_dim)

        self.blocks = nn.ModuleList([
            JointDiTMOTBlock(hidden_dim, nhead, head_dim, dropout, self.n_experts) 
            for _ in range(num_blocks)
        ])

        self.norm_out = nn.LayerNorm(hidden_dim, elementwise_affine=False, eps=1e-6)
        self.adaLN_out = nn.Linear(hidden_dim, 2 * hidden_dim, bias=True)
        
        # 核心改造点 2：输出同样也是独立的
        self.output_projs = nn.ModuleList([
            nn.Sequential(nn.Linear(hidden_dim, hidden_dim * 2), nn.Mish(), nn.Linear(hidden_dim * 2, dim))
            for dim in self.modal_sizes
        ])

        self.initialize_weights()

    def initialize_weights(self):
        for block in self.blocks:
            nn.init.constant_(block.adaLN_modulation[-1].weight, 0)
            nn.init.constant_(block.adaLN_modulation[-1].bias, 0)
        nn.init.constant_(self.adaLN_out.weight, 0)
        nn.init.constant_(self.adaLN_out.bias, 0)
        for proj in self.output_projs:
            nn.init.constant_(proj[-1].weight, 0)
            nn.init.constant_(proj[-1].bias, 0)

    def forward(self, noisy_joint: torch.Tensor, t_joint: torch.Tensor, **kwargs) -> torch.Tensor:
        B, T = noisy_joint.shape[:2]
        R = self.num_registers
        device = noisy_joint.device

        # 1. 拆分原始特征并独立投影
        noisy_splits = torch.split(noisy_joint, self.modal_sizes, dim=-1)
        t_splits = torch.split(t_joint, self.modal_sizes, dim=-1)
        
        # 为了获得每个模态干净的标量 t，选取该模态特征块的第一个值
        t_scalars = [t_split[:, :, 0] for t_split in t_splits]

        tokens = []
        tembs = []
        for i in range(self.num_modals):
            zt = torch.cat([noisy_splits[i], t_splits[i]], dim=-1)
            temb_i = self.time_encoder(t_scalars[i])
            tokens.append(self.input_projs[i](zt) + temb_i)
            tembs.append(temb_i)

        # 2. 序列展开：将 [B, T, D] * N 变为 [B, N*T, H]
        x = torch.cat(tokens, dim=1) 
        x = torch.cat([x, self.registers.expand(B, -1, -1)], dim=1) # (B, num_modals * T + R, H)
        
        # 时间嵌入与序列对齐
        temb_all = torch.cat(tembs, dim=1)
        temb_reg = torch.zeros(B, R, tembs[0].shape[-1], device=device)
        temb = torch.cat([temb_all, temb_reg], dim=1)

        # 3. 动态生成 MOT 掩码 (Flattened for batch)
        total_len = self.num_modals * T + R
        idx = torch.arange(total_len, device=device).unsqueeze(0).expand(B, -1).flatten()
        
        modality_masks = []
        for i in range(self.num_modals):
            mask = (idx >= i * T) & (idx < (i + 1) * T)
            modality_masks.append(mask)
        # 寄存器作为独立的第 N+1 个专家
        reg_mask = (idx >= self.num_modals * T)
        modality_masks.append(reg_mask)

        freqs_cis = self.rope(T, self.num_modals, R)

        # 4. 前向传播
        for block in self.blocks:
            x = block(x, temb, freqs_cis, modality_masks)

        # 5. 输出处理
        scale, shift = self.adaLN_out(F.silu(temb)).chunk(2, dim=-1)
        x = self.norm_out(x) * (1 + scale) + shift
        
        # 抛弃寄存器，将长序列按照 T 切分回各个模态
        x_valid = x[:, :self.num_modals * T, :]
        out_splits = torch.split(x_valid, T, dim=1)

        final_preds = []
        for i in range(self.num_modals):
            final_preds.append(self.output_projs[i](out_splits[i]))

        # 拼装回 (B, T, D_total) 以完美适配你的 FlowMatching 逻辑
        return torch.cat(final_preds, dim=-1)
