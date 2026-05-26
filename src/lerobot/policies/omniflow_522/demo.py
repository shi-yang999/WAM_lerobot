import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import matplotlib.pyplot as plt

# ================== 正弦时间嵌入 ==================
class SinusoidalTimeEmbedding(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim
        half_dim = dim // 2
        freqs = torch.exp(-math.log(10000) * torch.arange(half_dim).float() / half_dim)
        self.register_buffer('freqs', freqs)

    def forward(self, t):
        t = t.unsqueeze(-1)  # (B,T,D,1)
        args = t * self.freqs  # (B,T,D,half_dim)
        emb = torch.cat([args.sin(), args.cos()], dim=-1)
        if emb.size(-1) < self.dim:
            emb = F.pad(emb, (0, 1))
        return emb

# ====================== RoPE 相对位置编码 ======================
class RotaryPositionalEmbedding(nn.Module):
    def __init__(self, head_dim, max_seq_len=2048):
        super().__init__()
        inv_freq = 1.0 / (10000 ** (torch.arange(0, head_dim, 2).float() / head_dim))
        self.register_buffer('inv_freq', inv_freq)
        self.max_seq_len = max_seq_len

        pos = torch.arange(max_seq_len).float()
        freqs = torch.einsum('i,j->ij', pos, self.inv_freq)  # (max_len, head_dim/2)
        emb = torch.cat((freqs, freqs), dim=-1)
        self.register_buffer('cos_cached', emb.cos())
        self.register_buffer('sin_cached', emb.sin())

    def rotate_half(self, x):
        x1, x2 = x.chunk(2, dim=-1)
        return torch.cat((-x2, x1), dim=-1)

    def forward(self, q, k, positions=None):
        L = q.size(2)
        if positions is None:
            positions = torch.arange(L, device=q.device)
        cos = self.cos_cached[positions].unsqueeze(0).unsqueeze(0)  # (1,1,L,head_dim)
        sin = self.sin_cached[positions].unsqueeze(0).unsqueeze(0)
        q_rot = q * cos + self.rotate_half(q) * sin
        k_rot = k * cos + self.rotate_half(k) * sin
        return q_rot, k_rot

class RoPEMultiheadAttention(nn.Module):
    def __init__(self, d_model, nhead, max_seq_len, dropout=0.1):
        super().__init__()
        assert d_model % nhead == 0
        self.d_model = d_model
        self.nhead = nhead
        self.head_dim = d_model // nhead
        self.scale = self.head_dim ** -0.5

        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)
        self.rope = RotaryPositionalEmbedding(self.head_dim, max_seq_len)

    def forward(self, x, attn_mask=None, key_padding_mask=None):
        B, L, _ = x.shape
        q = self.q_proj(x).view(B, L, self.nhead, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, L, self.nhead, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, L, self.nhead, self.head_dim).transpose(1, 2)

        q, k = self.rope(q, k)

        attn_weights = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        if attn_mask is not None:
            attn_weights = attn_weights + attn_mask
        if key_padding_mask is not None:
            attn_weights = attn_weights.masked_fill(key_padding_mask.unsqueeze(1).unsqueeze(2), float('-inf'))

        attn_weights = F.softmax(attn_weights, dim=-1)
        attn_weights = self.dropout(attn_weights)
        attn_output = torch.matmul(attn_weights, v)
        attn_output = attn_output.transpose(1, 2).contiguous().view(B, L, self.d_model)
        return self.out_proj(attn_output)

class RoPETransformerEncoderLayer(nn.Module):
    def __init__(self, d_model, nhead, max_seq_len, dim_feedforward=512, dropout=0.1, activation='gelu'):
        super().__init__()
        self.self_attn = RoPEMultiheadAttention(d_model, nhead, max_seq_len, dropout)
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.dropout_ff1 = nn.Dropout(dropout)  # 改用清晰的命名
        self.linear2 = nn.Linear(dim_feedforward, d_model)
        self.dropout_ff2 = nn.Dropout(dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.activation = F.gelu if activation == 'gelu' else F.relu

    def forward(self, src, src_mask=None, src_key_padding_mask=None):
        attn_out = self.self_attn(src, src_mask, src_key_padding_mask)
        src = self.norm1(src + self.dropout_ff1(attn_out))
        ff_out = self.linear2(self.dropout_ff2(self.activation(self.linear1(src))))
        src = self.norm2(src + ff_out)
        return src

class TimeEmbedding(nn.Module):
    def __init__(self, input_dim,output_dim):
        super().__init__()

        self.mlp = nn.Sequential(
            SinusoidalTimeEmbedding(input_dim),
            nn.Linear(input_dim, output_dim),
            nn.SiLU(),
            nn.Linear(output_dim, output_dim),
        )

    def forward(self, t):
        return self.mlp(t)
# ================== 全新的时间-模态解耦速度场网络 ==================
class TransformerVelocityNet(nn.Module):
    def __init__(self, seq_len, dim, hidden_dim=128, num_layers=3, nhead=4,embed_dim = 16):
        super().__init__()
        self.seq_len = seq_len
        self.dim = dim

        # 对每个时间步独立投影：2*dim -> hidden_dim
        self.in_proj = nn.Linear(2 * dim, hidden_dim)

        # 时间编码器：将 (B,T,D) -> (B,T,hidden_dim)
        
        self.time_encoder = nn.Sequential(
            SinusoidalTimeEmbedding(embed_dim),
            nn.Flatten(start_dim=-2),
            nn.Linear(dim * embed_dim, hidden_dim // 2),
            nn.SiLU(),
            nn.Linear(hidden_dim // 2, hidden_dim),
        )

        self.rope_layer = RoPETransformerEncoderLayer(
            d_model=hidden_dim, nhead=nhead, max_seq_len=seq_len,
            dim_feedforward=hidden_dim * 4, dropout=0.1, activation='gelu'
        )
        self.transformer = nn.Sequential(*[self.rope_layer for _ in range(num_layers)])
        self.out_proj = nn.Linear(hidden_dim, dim)

    def forward(self, z, t):
        """
        z: (B, T, D)
        t: (B, T, D)   每个模态的扩散时间
        """
        # 1. 拼接值和对应的精确时间
        zt = torch.cat([z, t], dim=-1)                    # (B, T, 2D)
        x = self.in_proj(zt)                              # (B, T, hidden_dim)
        
        t_enc = self.time_encoder(t)                      # (B, T, hidden_dim)

        x = x + t_enc                                     # (B, T, hidden_dim)

        # 3. Transformer
        x = self.transformer(x)                           # (B, T, hidden_dim)

        # 4. 输出速度场
        return self.out_proj(x)                           # (B, T, D)

# ================== 以下部分保持不变 ==================
class FlowMatching(nn.Module):
    def __init__(self, velocity_model):
        super().__init__()
        self.model = velocity_model

    @property
    def device(self):
        return next(self.model.parameters()).device

    def sample_noise(self, z1):
        return torch.randn_like(z1)

    def sample_time(self, batch_size, seq_len, dim):
        # 基本模式全随机
        t_base = torch.rand(batch_size, seq_len, dim, device=self.device)
        return t_base

    def train_loss(self, z1):
        # 原始噪声、时间、插值
        z0 = self.sample_noise(z1)
        t = self.sample_time(z1.shape[0], z1.shape[1], z1.shape[2])
        z_t = t * z1 + (1.0 - t) * z0
        target = z1 - z0
        velocity = self.model(z_t, t)   # (B, D)

        # 动态拆分：self.modal_sizes = [v_dim, a_dim, s_dim, ...] 
        # 定义在 __init__ 中，支持任意数量模态
        vel_splits = torch.split(velocity, self.modal_sizes, dim=-1)
        tgt_splits = torch.split(target,   self.modal_sizes, dim=-1)

        # 并行计算每个模态的 MSE（列表推导，内部 F.mse_loss 已向量化）
        modal_losses = [F.mse_loss(vel, tgt) for vel, tgt in zip(vel_splits, tgt_splits)]

        # 总损失 = 各模态损失之和（或加权和，可按需扩展）
        total_loss = torch.stack(modal_losses).sum()   # 或 sum(modal_losses)

        # 若需要返回各损失值供记录（如 loss_v, loss_a, loss_s），建议返回字典或列表
        # 这里保持与原接口一致，返回四个值（前三个为各模态，第四个为总损失）
        # 注意当模态数 >3 时，需调整外部接收代码
        return total_loss, *modal_losses

    # 通过对应dt=0实现推理时候冻结已知模态，完全依赖模型推导未知模态
    @torch.no_grad()
    def sample_ode(self, z_start, t_start, num_steps=50):
        t_end = torch.ones_like(t_start)
        dt = (t_end - t_start) / num_steps
        z = z_start.clone()
        for i in range(num_steps):
            cur_t = t_start + i * dt
            velocity = self.model(z, cur_t)
            z = z + velocity * dt
        return z

class DynamicsTaskSolver:
    def __init__(self, fm_model, v_idx=0, a_idx=1, s_idx=2):
        self.fm = fm_model
        self.v_idx = v_idx
        self.a_idx = a_idx
        self.s_idx = s_idx

    def _solve(self, clean_seq, t_start, num_steps=50):
        z_start = torch.where(t_start == 1.0, clean_seq, torch.randn_like(clean_seq))
        return self.fm.sample_ode(z_start, t_start, num_steps)

    def forward_dynamics(self, clean_seq, history_len=4, num_steps=50):
        t_start = torch.zeros_like(clean_seq)
        t_start[:, :history_len, :] = 1.0
        t_start[:, history_len:, self.a_idx] = 1.0
        return self._solve(clean_seq, t_start, num_steps), t_start

    def inverse_dynamics(self, clean_seq, history_len=4, num_steps=50):
        t_start = torch.zeros_like(clean_seq)
        t_start[:, :history_len, :] = 1.0
        t_start[:, -1, self.v_idx] = 1.0
        t_start[:, -1, self.s_idx] = 1.0
        return self._solve(clean_seq, t_start, num_steps), t_start

def generate_dynamic_data(batch_size, num_steps, noise=0.02):
    t = torch.linspace(0, 2 * math.pi, num_steps).unsqueeze(0)
    phases = torch.rand(batch_size, 1) * 2 * math.pi
    t = t + phases
    v = torch.sin(t).unsqueeze(-1)
    a = (t * torch.sin(2 * t)).unsqueeze(-1)
    s = torch.cos(t).unsqueeze(-1)
    seq = torch.cat([v, a, s], dim=-1)
    data = seq + noise * torch.randn_like(seq)
    return data, seq

def plot_results(true_seq, pred_seq, t_mask, title_prefix=""):
    true_np = true_seq.cpu().squeeze(0).numpy()
    pred_np = pred_seq.cpu().squeeze(0).numpy()
    mask_np = t_mask.cpu().squeeze(0).numpy()
    unknown_mask = (mask_np == 0.0)
    mse = ((true_np[unknown_mask] - pred_np[unknown_mask]) ** 2).mean() if unknown_mask.sum() > 0 else 0.0

    T = true_np.shape[0]
    time_axis = torch.linspace(0, 2 * math.pi, T).numpy()
    titles = ['v (Vision)', 'a (Action)', 's (State)']

    plt.figure(figsize=(14, 4.5))
    plt.suptitle(f"{title_prefix} | Prediction MSE: {mse:.4f}", fontsize=15, fontweight='bold')
    for i in range(3):
        plt.subplot(1, 3, i + 1)
        plt.plot(time_axis, true_np[:, i], 'r--', label='Ground Truth', alpha=0.6, linewidth=2)
        plt.plot(time_axis, pred_np[:, i], 'b.-', label='Predicted', markersize=8)
        known_idx = mask_np[:, i] == 1.0
        if known_idx.any():
            plt.scatter(time_axis[known_idx], true_np[known_idx, i],
                        color='orange', s=100, zorder=5, edgecolors='black',
                        label='Condition (t=1)')
        plt.title(titles[i], fontsize=13)
        plt.grid(True, alpha=0.3)
        plt.legend(fontsize=9)
    plt.tight_layout(rect=[0, 0, 1, 0.92])
    plt.show()

if __name__ == "__main__":
    B, T, DIM = 1024, 12, 3
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    vel_net = TransformerVelocityNet(seq_len=T, dim=DIM).to(device)
    fm = FlowMatching(vel_net)

    EPOCHS = 3000
    optimizer = torch.optim.AdamW(vel_net.parameters(), lr=2e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=1e-5)

    print(f"🚀 开始训练 (Device: {device}, Epochs: {EPOCHS})...")
    for epoch in range(1, EPOCHS + 1):
        train_data, _ = generate_dynamic_data(B, T, noise=0.02)
        train_data = train_data.to(device)
        optimizer.zero_grad()
        loss = fm.train_loss(train_data)
        loss.backward()
        optimizer.step()
        scheduler.step()
        if epoch % 500 == 0 or epoch == 1:
            lr = scheduler.get_last_lr()[0]
            print(f"Epoch {epoch:4d} | Loss: {loss.item():.6f} | LR: {lr:.6f}")

    print("\n🔍 开始测试两种推断模式...")
    solver = DynamicsTaskSolver(fm, v_idx=0, a_idx=1, s_idx=2)
    _, test_seqs = generate_dynamic_data(1, T, noise=0.0)
    target_seq = test_seqs.to(device)

    pred_forward, mask_forward = solver.forward_dynamics(target_seq, num_steps=50)
    plot_results(target_seq, pred_forward, mask_forward, title_prefix="Mode 1: Forward Dynamics")

    pred_inverse, mask_inverse = solver.inverse_dynamics(target_seq, num_steps=50)
    plot_results(target_seq, pred_inverse, mask_inverse, title_prefix="Mode 2: Inverse Dynamics")