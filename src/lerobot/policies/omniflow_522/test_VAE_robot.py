import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from typing import Optional, Tuple
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA

# ==========================================
# 0. 通用组件: 正弦位置编码 (Sinusoidal PE)
# ==========================================
class PositionalEncoding(nn.Module):
    """标准的正弦/余弦位置编码，具备更好的长度泛化能力和相对位置先验"""
    def __init__(self, d_model: int, max_len: int = 5000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe)

    def forward(self, seq_len: int) -> torch.Tensor:
        """返回形状: [seq_len, d_model]"""
        return self.pe[:seq_len, :]

# ==========================================
# 1. 核心架构: 进阶版变长序列编解码器
# ==========================================
class ActionEncoder(nn.Module):
    """
    进阶动作编码器：MLP投影 + Sinusoidal PE + [CLS] Token 路由
    """
    def __init__(self, action_dim: int, latent_dim: int, max_len: int = 64, 
                 n_layers: int = 4, nhead: int = 8, dropout: float = 0.1):
        super().__init__()
        self.max_len = max_len
        
        # 优化1: 使用两层 MLP 替代单层 Linear，提升非线性特征提取能力
        self.embed = nn.Sequential(
            nn.Linear(action_dim, latent_dim),
            nn.GELU(),
            nn.Linear(latent_dim, latent_dim)
        )
        # 优化2: 使用正弦位置编码
        self.pos_embed = PositionalEncoding(latent_dim, max_len=max_len*2) 
        
        # 优化3: 引入可学习的 [CLS] Token，作为全局特征的汇聚点
        self.cls_token = nn.Parameter(torch.randn(1, 1, latent_dim))
        
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=latent_dim, nhead=nhead, dropout=dropout,
            batch_first=True, norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)

    def forward(self, x: torch.Tensor, padding_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        B, T, _ = x.shape
        
        # 1. 投影与位置编码注入
        pos = self.pos_embed(T).unsqueeze(0)        # [1, T, D]
        x_emb = self.embed(x) + pos                 # [B, T, D]

        # 2. 拼接 [CLS] Token 到序列最前面 -> [B, T+1, D]
        cls_tokens = self.cls_token.expand(B, -1, -1)
        x_emb = torch.cat((cls_tokens, x_emb), dim=1)

        # 3. 处理 Padding Mask (为 CLS Token 补充一个 False 掩码)
        if padding_mask is not None:
            cls_mask = torch.zeros(B, 1, dtype=torch.bool, device=x.device)
            padding_mask = torch.cat((cls_mask, padding_mask), dim=1)

        # 4. Transformer 编码
        out = self.transformer(x_emb, src_key_padding_mask=padding_mask)

        # 5. 直接提取第一个 Token ([CLS]) 作为整个序列的潜在表示，告别均值池化
        latent = out[:, 0, :] 
        return latent

class EfficientActionDecoder(nn.Module):
    """
    进阶动作解码器：纯自注意力架构（条件注入），抛弃笨重的 Cross-Attention
    """
    def __init__(self, latent_dim: int, action_dim: int, max_len: int = 64, 
                 n_layers: int = 4, nhead: int = 8, dropout: float = 0.1):
        super().__init__()
        self.max_len = max_len
        self.pos_embed = PositionalEncoding(latent_dim, max_len=max_len*2)
        
        # 优化4: 直接使用 EncoderLayer 进行纯自注意力计算
        layer = nn.TransformerEncoderLayer(
            d_model=latent_dim, nhead=nhead, dropout=dropout,
            batch_first=True, norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(layer, num_layers=n_layers)
        self.out_proj = nn.Linear(latent_dim, action_dim)

    def forward(self, z: torch.Tensor, seq_len: int) -> torch.Tensor:
        B = z.shape[0]
        
        # 1. 获取目标长度的位置编码 [1, seq_len, D]
        pos = self.pos_embed(seq_len).unsqueeze(0) 
        
        # 2. 核心操作：条件注入。利用广播机制将全局潜在向量 z 加到每个位置上
        # z.unsqueeze(1): [B, 1, D] -> 广播后实际上为每个 token 提供了 z 的全局信息
        query = pos + z.unsqueeze(1) # [B, seq_len, D]
        
        # 3. 自注意力解码
        out = self.transformer(query)
        
        # 4. 映射回动作空间
        return self.out_proj(out)

class ActionAutoencoder(nn.Module):
    """完整的动作自编码器整合类"""
    def __init__(self, action_dim: int, latent_dim: int, max_len: int = 64, 
                 n_layers: int = 4, nhead: int = 8, dropout: float = 0.1):
        super().__init__()
        self.encoder = ActionEncoder(action_dim, latent_dim, max_len, n_layers, nhead, dropout)
        self.decoder = EfficientActionDecoder(latent_dim, action_dim, max_len, n_layers, nhead, dropout)

    def forward(self, x: torch.Tensor, padding_mask: Optional[torch.Tensor] = None, 
                decode_len: Optional[int] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        latent = self.encoder(x, padding_mask=padding_mask)
        if decode_len is None:
            decode_len = x.shape[1]
        recon = self.decoder(latent, seq_len=decode_len)
        return latent, recon

# ==========================================
# 2. 损失函数定义 (极简、稳定版 MemorySIGReg)
# ==========================================
class MemorySIGReg(nn.Module):
    def __init__(self, latent_dim: int, queue_size: int = 4096, knots: int = 17, num_proj: int = 1024):
        super().__init__()
        self.queue_size = queue_size
        self.num_proj = num_proj

        t = torch.linspace(0, 3, knots)
        dt = 3 / (knots - 1)
        weights = torch.full((knots,), 2 * dt)
        weights[[0, -1]] = dt
        window = torch.exp(-t.square() / 2.0)

        self.register_buffer("t", t)
        self.register_buffer("phi", window)
        self.register_buffer("weights", weights * window)
        self.register_buffer("queue", torch.randn(queue_size, latent_dim))

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        if z.ndim == 3: z = z.flatten(0, 1)

        if self.training:
            with torch.no_grad():
                new_queue = torch.cat([z.detach(), self.queue], dim=0)[:self.queue_size]
                self.queue.copy_(new_queue)

        z_combined = torch.cat([z, self.queue[z.size(0):]], dim=0)

        A = torch.randn(z_combined.size(-1), self.num_proj, device=z.device)
        A = F.normalize(A, p=2, dim=0)

        h = z_combined @ A                  
        x_t = h.unsqueeze(-1) * self.t      
        err = (x_t.cos().mean(0) - self.phi).square() + x_t.sin().mean(0).square()
        
        return (err @ self.weights).mean()

# ==========================================
# 3. 数据集与生成逻辑
# ==========================================
class TSinTDataset(Dataset):
    def __init__(self, num_samples=1000, max_len=64):
        self.data, self.masks, self.valid_lengths = [], [], []
        for _ in range(num_samples):
            seq_len = torch.randint(20, max_len + 1, (1,)).item()
            t_start = torch.rand(1) * 5 
            t = torch.linspace(t_start.item(), t_start.item() + 10, seq_len)
            
            y = t * torch.sin(t)
            y = y.unsqueeze(-1) 
            
            pad_len = max_len - seq_len
            y_padded = torch.cat([y, torch.zeros(pad_len, 1)])
            
            mask = torch.cat([
                torch.zeros(seq_len, dtype=torch.bool),
                torch.ones(pad_len, dtype=torch.bool)
            ])
            
            self.data.append(y_padded)
            self.masks.append(mask)
            self.valid_lengths.append(seq_len)
            
    def __len__(self): return len(self.data)
    def __getitem__(self, idx): return self.data[idx], self.masks[idx], self.valid_lengths[idx]

# ==========================================
# 4. 训练与测试流水线
# ==========================================
def train_and_test():
    action_dim = 1      
    latent_dim = 32     
    max_len = 64        
    batch_size = 128
    epochs = 40         
    lr = 2e-3
    sigreg_weight = 25.0 
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"🚀 正在使用的设备: {device}")
    
    model = ActionAutoencoder(action_dim, latent_dim, max_len).to(device)
    sigreg_fn = MemorySIGReg(latent_dim).to(device)
    mse_fn = nn.MSELoss(reduction='none') 
    
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    
    train_loader = DataLoader(TSinTDataset(num_samples=4000, max_len=max_len), 
                              batch_size=batch_size, shuffle=True, drop_last=True)
    
    print("⏳ 开始训练模型...")
    for epoch in range(epochs):
        model.train()
        total_loss, total_mse, total_sig = 0.0, 0.0, 0.0
        
        for batch_x, batch_mask, _ in train_loader:
            batch_x, batch_mask = batch_x.to(device), batch_mask.to(device)
            
            optimizer.zero_grad()
            latent, recon = model(batch_x, padding_mask=batch_mask)
            
            valid_mask = ~batch_mask
            loss_mse_raw = mse_fn(recon, batch_x) 
            loss_mse = loss_mse_raw[valid_mask.unsqueeze(-1)].mean()
            
            loss_sigreg = sigreg_fn(latent)
            
            loss = loss_mse + sigreg_weight * loss_sigreg
            loss.backward()
            
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            
            total_loss += loss.item()
            total_mse += loss_mse.item()
            total_sig += loss_sigreg.item()
            
        scheduler.step()
            
        if (epoch + 1) % 10 == 0 or epoch == 0:
            print(f"Epoch [{epoch+1:03d}/{epochs}] | "
                  f"Total Loss: {total_loss/len(train_loader):.4f} | "
                  f"MSE: {total_mse/len(train_loader):.4f} | "
                  f"SIGReg: {total_sig/len(train_loader):.4f} | "
                  f"LR: {scheduler.get_last_lr()[0]:.6f}")

    # ==========================================
    # 5. 测试与可视化
    # ==========================================
    print("\n📊 开始推理并生成可视化图表...")
    model.eval()
    with torch.no_grad():
        test_dataset = TSinTDataset(num_samples=1, max_len=max_len)
        test_x, test_mask, valid_len = test_dataset[0]
        
        test_x = test_x.unsqueeze(0).to(device)
        test_mask = test_mask.unsqueeze(0).to(device)
        
        _, recon = model(test_x, padding_mask=test_mask)
        
        true_seq = test_x[0, :valid_len, 0].cpu().numpy()
        recon_seq = recon[0, :valid_len, 0].cpu().numpy()
        
        plt.figure(figsize=(10, 5), dpi=120)
        plt.plot(true_seq, label="Ground Truth ($y = t \sin(t)$)", linestyle='-', linewidth=2, marker='o', markersize=4)
        plt.plot(recon_seq, label="Reconstructed", linestyle='--', linewidth=2, marker='x', markersize=4)
        plt.title(f"Sequence Reconstruction Validation (Valid Length: {valid_len}/{max_len})", fontsize=14)
        plt.xlabel("Time Step", fontsize=12)
        plt.ylabel("Value", fontsize=12)
        plt.legend(fontsize=12)
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.show()

        print("🌌 提取大规模特征进行潜在空间 PCA 降维...")
        latent_vectors, seq_lengths = [], []
        pca_loader = DataLoader(TSinTDataset(num_samples=1500, max_len=max_len), batch_size=100)
        
        for batch_x, batch_mask, batch_len in pca_loader:
            batch_x, batch_mask = batch_x.to(device), batch_mask.to(device)
            latent = model.encoder(batch_x, padding_mask=batch_mask)
            latent_vectors.append(latent.cpu())
            seq_lengths.extend(batch_len.numpy())
            
        latent_vectors = torch.cat(latent_vectors, dim=0).numpy()
        
        pca = PCA(n_components=2)
        latent_2d = pca.fit_transform(latent_vectors)
        var_ratio = pca.explained_variance_ratio_
        
        plt.figure(figsize=(9, 7), dpi=120)
        scatter = plt.scatter(latent_2d[:, 0], latent_2d[:, 1], 
                              c=seq_lengths, cmap='viridis', 
                              alpha=0.7, s=25, edgecolors='none')
        cbar = plt.colorbar(scatter)
        cbar.set_label("Actual Sequence Length", fontsize=12)
        
        plt.title("PCA Visualization of Latent Space\n(Colors represent sequence lengths)", fontsize=14)
        plt.xlabel(f"Principal Component 1 (Explains {var_ratio[0]:.1%} variance)", fontsize=12)
        plt.ylabel(f"Principal Component 2 (Explains {var_ratio[1]:.1%} variance)", fontsize=12)
        plt.grid(True, alpha=0.3)
        plt.axhline(0, color='gray', linestyle='--', alpha=0.5)
        plt.axvline(0, color='gray', linestyle='--', alpha=0.5)
        
        plt.tight_layout()
        plt.show()

if __name__ == "__main__":
    train_and_test()