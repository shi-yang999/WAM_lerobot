import torch
import torch.nn as nn
import math
import matplotlib.pyplot as plt

# =====================================================================
# 导入核心模块
# 请确保同一目录下有你修改后的 dit.py 和 flow_matching.py
# =====================================================================
from dit import DiTOmniFlow
from flow_matching import FlowMatching, DynamicsTaskSolver

# =====================================================================
# 1. 全局常量配置 (严禁在 main 中重复定义)
# =====================================================================
V_DIM = 10240  # 视觉特征维度 (为了快速验证，保持小维度)
S_DIM = 40   # 状态维度
A_DIM = 40   # 动作维度
TOTAL_DIM = V_DIM + S_DIM + A_DIM

# 全局物理定律：固定各维度的频率，保证数学上完全可解
GLOBAL_V_FREQS = torch.linspace(0.5, 3.0, V_DIM)
GLOBAL_S_FREQS = torch.linspace(0.2, 1.5, S_DIM)

def generate_fixed_rule_toy_data(batch_size, seq_len, v_dim, s_dim, a_dim, noise_std=0.01):
    """固定物理规律生成器：频率固定，起始相位随机，动作由状态+视觉决定"""
    # 唯一随机变量：初始相位 t0
    t0 = torch.rand(batch_size, 1) * 2 * math.pi
    t = torch.linspace(0, 4 * math.pi, seq_len).unsqueeze(0) + t0
    t_exp = t.unsqueeze(-1)  # (B, T, 1)

    v_freqs = GLOBAL_V_FREQS.view(1, 1, v_dim).to(t.device)
    s_freqs = GLOBAL_S_FREQS.view(1, 1, s_dim).to(t.device)
    
    v_data = torch.sin(t_exp * v_freqs)
    s_data = torch.cos(t_exp * s_freqs)

    a_data = torch.zeros(batch_size, seq_len, a_dim, device=t.device)
    for i in range(a_dim):
        s_idx = i % s_dim
        v_idx = i % v_dim
        a_data[..., i] = 0.7 * s_data[..., s_idx] + 0.3 * v_data[..., v_idx]

    clean_seq = torch.cat([v_data, s_data, a_data], dim=-1)
    noisy_seq = clean_seq + noise_std * torch.randn_like(clean_seq)
    return noisy_seq, clean_seq

# =====================================================================
# 2. 画图辅助函数
# =====================================================================
def plot_toy_results(true_seq, pred_seq, t_mask, v_dim, s_dim, title="Result", save_name="result.png"):
    true_np = true_seq.cpu().squeeze(0).numpy()
    pred_np = pred_seq.cpu().squeeze(0).numpy()
    mask_np = t_mask.cpu().squeeze(0).numpy()

    T = true_np.shape[0]
    time_axis = range(T)
    
    # 动态计算真实索引，防止画图错位
    v_idx = 0                
    s_idx = v_dim            
    a_idx = v_dim + s_dim    

    plt.figure(figsize=(15, 4))
    plt.suptitle(title, fontsize=14, fontweight='bold')
    titles = [f'Visual (Global Dim {v_idx})', f'State (Global Dim {s_idx})', f'Action (Global Dim {a_idx})']
    
    for i, idx in enumerate([v_idx, s_idx, a_idx]):
        plt.subplot(1, 3, i + 1)
        plt.plot(time_axis, true_np[:, idx], 'r--', label='Ground Truth', linewidth=2, alpha=0.7)
        plt.plot(time_axis, pred_np[:, idx], 'b.-', label='Predicted', markersize=10)
        
        known_idx = mask_np[:, idx] == 1.0
        if known_idx.any():
            plt.scatter(torch.tensor(time_axis)[known_idx].numpy(), 
                        true_np[known_idx, idx], 
                        color='orange', s=80, zorder=5, label='Given Condition')
            
        plt.title(titles[i])
        plt.grid(True, alpha=0.3)
        plt.legend()

    plt.tight_layout()
    plt.savefig(save_name, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"📸 图像已保存至: {save_name}")

# =====================================================================
# 3. 主训练流
# =====================================================================
if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"🔥 使用计算设备: {device}")

    SEQ_LEN = 16
    BATCH_SIZE = 128
    EPOCHS = 1000
    n_obs_steps=2

    modal_sizes = {"VISUAL": V_DIM, "STATE": S_DIM, "ACTION": A_DIM}

    print("📦 初始化 DiTOmniFlow 与 FlowMatching...")
    velocity_net = DiTOmniFlow(
        joint_dim=TOTAL_DIM, 
        seq_len=SEQ_LEN, 
        modal_sizes=list(modal_sizes.values()), # <--- 传入维度，供网络抽样 t_modal
        hidden_dim=256, 
        num_blocks=4, 
        nhead=4
    ).to(device)

    fm_algo = FlowMatching(modal_sizes_dict=modal_sizes)
    solver = DynamicsTaskSolver(fm_algo, modal_sizes_dict=modal_sizes)

    optimizer = torch.optim.AdamW(velocity_net.parameters(), lr=5e-4, weight_decay=1e-4)

    print("🚀 开始训练...")
    velocity_net.train()
    for epoch in range(1, EPOCHS + 1):
        train_data, _ = generate_fixed_rule_toy_data(BATCH_SIZE, SEQ_LEN, V_DIM, S_DIM, A_DIM)
        train_data = train_data.to(device)
        dummy_cond = torch.zeros(BATCH_SIZE, 8, device=device)

        optimizer.zero_grad()
        modal_losses_dict = fm_algo.compute_loss(velocity_net, train_data, dummy_cond)
        
        total_loss = sum(loss.mean() for loss in modal_losses_dict.values())
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(velocity_net.parameters(), max_norm=1.0)
        optimizer.step()

        if epoch % 100 == 0 or epoch == 1:
            print(f"Epoch {epoch:4d} | Total Loss: {total_loss.item():.6f}")

    print("\n🧪 开始推理测试...")
    velocity_net.eval()
    _, test_seq = generate_fixed_rule_toy_data(1, SEQ_LEN, V_DIM, S_DIM, A_DIM, noise_std=0.0)
    test_seq = test_seq.to(device)

    # 任务 A: Forward Dynamics
    pred_forward, mask_forward = solver.forward_dynamics(
        velocity_net, test_seq, test_seq[..., solver.a_slice], num_steps=30
    )
    plot_toy_results(
        test_seq, pred_forward, mask_forward, V_DIM, S_DIM,
        title="Task: Forward Dynamics", save_name="task_forward_dynamics.png"
    )

    # 任务 B: Generate Action
    pred_action, mask_action = solver.generate_action(
        velocity_net, test_seq, num_steps=30,n_obs_steps=n_obs_steps
    )
    pred_full_action_seq = test_seq.clone()
    pred_full_action_seq[:, :, solver.a_slice] = pred_action
    plot_toy_results(
        test_seq, pred_full_action_seq, mask_action, V_DIM, S_DIM,
        title="Task: Generate Action", save_name="task_generate_action.png"
    )