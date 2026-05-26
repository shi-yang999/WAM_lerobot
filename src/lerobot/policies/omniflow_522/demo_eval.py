import torch
import math
import numpy as np
import matplotlib.pyplot as plt
from collections import deque

from dit import DiTOmniFlow
from flow_matching import FlowMatching, DynamicsTaskSolver

# =====================================================================
# 1. 模拟交互式物理仿真环境 (Mimic Gym / LIBERO Environment)
# =====================================================================
class ToyPhysicsEnv:
    def __init__(self, s_dim=16, v_dim=256, a_dim=16, dt=0.1, kp=0.6, device='cuda'):
        self.s_dim, self.v_dim, self.a_dim = s_dim, v_dim, a_dim
        self.dt, self.kp, self.device = dt, kp, device
        
        # 固定的高维随机投影矩阵（模拟 DINO 对物理状态的映射）
        torch.manual_seed(42)
        self.proj_w = torch.randn(s_dim, v_dim, device=device) / math.sqrt(s_dim)
        self.proj_b = torch.randn(v_dim, device=device)
        self.state = None
        self.goal = None

    def reset(self):
        self.state = torch.randn(self.s_dim, device=self.device) * 1.5
        self.goal = torch.randn(self.s_dim, device=self.device) * 2.0
        return self._get_obs()

    def _get_obs(self):
        with torch.no_grad():
            vision_feat = torch.tanh(self.state @ self.proj_w + self.proj_b)
        return vision_feat.clone(), self.state.clone()

    def step(self, action):
        process_noise = torch.randn_like(self.state) * 0.02
        self.state = self.state + action * self.dt + process_noise
        return self._get_obs()

    def get_expert_action(self):
        return self.kp * (self.goal - self.state) + torch.randn(self.a_dim, device=self.device) * 0.05

    def generate_trajectory_dataset(self, batch_size, seq_len):
        s_batch = torch.zeros(batch_size, seq_len, self.s_dim, device=self.device)
        a_batch = torch.zeros(batch_size, seq_len, self.a_dim, device=self.device)
        v_batch = torch.zeros(batch_size, seq_len, self.v_dim, device=self.device)

        for b in range(batch_size):
            v, s = self.reset()
            for t in range(seq_len):
                a = self.get_expert_action()
                s_batch[b, t], a_batch[b, t], v_batch[b, t] = s, a, v
                v, s = self.step(a)
                
        return torch.cat([v_batch, s_batch, a_batch], dim=-1)

# =====================================================================
# 2. 全方位指标评估图表绘制
# =====================================================================
def plot_comprehensive_evaluation(eval_results, save_name="omni_evaluation_dash.png"):
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    
    # 图 1：累积误差漂移
    ax1 = axes[0, 0]
    steps = range(1, len(eval_results['open_loop_drift']) + 1)
    ax1.plot(steps, eval_results['open_loop_drift'], 'r-o', label='State Predict Error')
    ax1.plot(steps, eval_results['action_drift'], 'b-s', label='Action Gen Error')
    ax1.set_title("Multi-Step Prediction Error Drift", fontweight='bold')
    ax1.legend(); ax1.grid(alpha=0.3)

    # 图 2：闭环相空间轨迹 (位置追踪)
    ax2 = axes[0, 1]
    ax2.plot(eval_results['gt_pos'][:, 0], eval_results['gt_pos'][:, 1], 'g--', label='Expert GT', linewidth=2)
    ax2.plot(eval_results['cl_pos'][:, 0], eval_results['cl_pos'][:, 1], 'b-x', label='Closed-Loop', markersize=6)
    ax2.scatter(eval_results['gt_pos'][0, 0], eval_results['gt_pos'][0, 1], color='red', s=100, label='Start')
    ax2.set_title("Phase Space Trajectory Rollout", fontweight='bold')
    ax2.legend(); ax2.grid(alpha=0.3)

    # 图 3：动作生成曲线
    ax3 = axes[1, 0]
    time_axis = range(len(eval_results['gt_act']))
    ax3.plot(time_axis, eval_results['gt_act'][:, 0], 'g--', label='Expert Action [0]', linewidth=2)
    ax3.plot(time_axis, eval_results['cl_act'][:, 0], 'b.-', label='Model Action [0]', markersize=8)
    ax3.set_title("Action Profile Over Time", fontweight='bold')
    ax3.legend(); ax3.grid(alpha=0.3)

    # 图 4：开放回路轨迹对齐
    ax4 = axes[1, 1]
    ax4.plot(time_axis, eval_results['true_full_seq'][:, eval_results['s_start']], 'r--', label='True State [0]', linewidth=2)
    ax4.plot(time_axis, eval_results['pred_full_seq'][:, eval_results['s_start']], 'cornflowerblue', label='Pred State [0]', linewidth=2)
    ax4.axvline(x=eval_results['history_len'], color='orange', linestyle=':', label='Obs Cutoff', linewidth=2)
    ax4.set_title("Open-Loop Trajectory Completion", fontweight='bold')
    ax4.legend(); ax4.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_name, dpi=300, bbox_inches='tight')
    print(f"📸 全方位评估大盘已保存至: {save_name}")

# =====================================================================
# 3. 主控制与评估流
# =====================================================================
if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"🔥 使用计算设备: {device}")

    V_DIM, S_DIM, A_DIM = 256, 16, 16
    TOTAL_DIM = V_DIM + S_DIM + A_DIM
    SEQ_LEN = 16
    BATCH_SIZE = 128
    EPOCHS = 1000
    HISTORY_LEN = 2 
    
    env = ToyPhysicsEnv(s_dim=S_DIM, v_dim=V_DIM, a_dim=A_DIM, device=device)
    modal_sizes = {"VISUAL": V_DIM, "STATE": S_DIM, "ACTION": A_DIM}
    
    velocity_net = DiTOmniFlow(
        joint_dim=TOTAL_DIM, seq_len=SEQ_LEN, modal_sizes=list(modal_sizes.values()), 
        hidden_dim=256, num_blocks=4, nhead=4
    ).to(device)

    fm_algo = FlowMatching(modal_sizes_dict=modal_sizes)
    solver = DynamicsTaskSolver(fm_algo, modal_sizes_dict=modal_sizes)
    optimizer = torch.optim.AdamW(velocity_net.parameters(), lr=5e-4, weight_decay=1e-4)

    print("🚀 开始多模态流匹配物理训练...")
    velocity_net.train()
    for epoch in range(1, EPOCHS + 1):
        train_data = env.generate_trajectory_dataset(BATCH_SIZE, SEQ_LEN)
        optimizer.zero_grad()
        losses = fm_algo.compute_loss(velocity_net, train_data, None)
        total_loss = sum(l.mean() for l in losses.values())
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(velocity_net.parameters(), 1.0)
        optimizer.step()

        if epoch % 100 == 0 or epoch == 1:
            print(f"Epoch {epoch:4d} | Loss: {total_loss.item():.5f} | "
                  f"V: {losses['VISUAL'].mean().item():.4f} | S: {losses['STATE'].mean().item():.4f} | A: {losses['ACTION'].mean().item():.4f}")

    print("\n🧪 启动闭环推演与物理评估...")
    velocity_net.eval()
    
    gt_trajectory = env.generate_trajectory_dataset(1, SEQ_LEN)
    with torch.no_grad():
        pred_seq, _ = solver.predict_future(velocity_net, gt_trajectory, num_steps=20)
    
    open_drift, action_drift = [], []
    for t in range(HISTORY_LEN, SEQ_LEN):
        open_drift.append(F.mse_loss(pred_seq[:, t, solver.s_slice], gt_trajectory[:, t, solver.s_slice]).item())
        action_drift.append(F.mse_loss(pred_seq[:, t, solver.a_slice], gt_trajectory[:, t, solver.a_slice]).item())

    v_obs, s_obs = env.reset()
    obs_v_queue, obs_s_queue = deque(maxlen=HISTORY_LEN), deque(maxlen=HISTORY_LEN)
    obs_a_queue = deque(maxlen=HISTORY_LEN)  # 添加历史动作队列

    cl_states, cl_actions, gt_states, gt_actions = [], [], [], []

    # 填充历史组块
    for _ in range(HISTORY_LEN):
        a_expert = env.get_expert_action()
        obs_v_queue.append(v_obs)
        obs_s_queue.append(s_obs)
        obs_a_queue.append(a_expert) # 记录专家动作
        
        cl_states.append(s_obs.cpu().numpy())
        gt_states.append(s_obs.cpu().numpy())
        cl_actions.append(a_expert.cpu().numpy())
        gt_actions.append(a_expert.cpu().numpy())
        v_obs, s_obs = env.step(a_expert)

    # 闭环推理接管
    for step in range(HISTORY_LEN, SEQ_LEN):
        v_seq = torch.stack(list(obs_v_queue), dim=0) 
        s_seq = torch.stack(list(obs_s_queue), dim=0) 
        a_seq = torch.stack(list(obs_a_queue), dim=0) # 提取过去执行的动作
        
        pad_len = SEQ_LEN - HISTORY_LEN
        v_pad = torch.zeros(pad_len, V_DIM, device=device)
        s_pad = torch.zeros(pad_len, S_DIM, device=device)
        a_pad = torch.zeros(pad_len, A_DIM, device=device)
        
        v_input = torch.cat([v_seq, v_pad], dim=0).unsqueeze(0)
        s_input = torch.cat([s_seq, s_pad], dim=0).unsqueeze(0)
        a_input = torch.cat([a_seq, a_pad], dim=0).unsqueeze(0) # 喂入历史动作
        
        eval_batch = torch.cat([v_input, s_input, a_input], dim=-1)
        
        with torch.no_grad():
            pred_action_chunk, _ = solver.generate_action(velocity_net, eval_batch, num_steps=20)
        
        # 提取第一帧预测动作执行
        model_action = pred_action_chunk[0, 0]
        v_next, s_next = env.step(model_action)
        
        obs_v_queue.append(v_next)
        obs_s_queue.append(s_next)
        obs_a_queue.append(model_action) # 将刚执行的模型动作推入队列
        
        cl_states.append(s_next.cpu().numpy())
        cl_actions.append(model_action.cpu().numpy())
        
        a_expert = env.get_expert_action()
        gt_actions.append(a_expert.cpu().numpy())
        gt_states.append((env.state.clone() if step==HISTORY_LEN else torch.tensor(cl_states[-1], device=device)).cpu().numpy())

    eval_dash_data = {
        'open_loop_drift': open_drift, 'action_drift': action_drift,
        'gt_pos': np.array(gt_states), 'cl_pos': np.array(cl_states),
        'gt_act': np.array(gt_actions), 'cl_act': np.array(cl_actions),
        'true_full_seq': gt_trajectory.squeeze(0).cpu().numpy(),
        'pred_full_seq': pred_seq.squeeze(0).cpu().numpy(),
        'v_start': solver.v_slice.start, 's_start': solver.s_slice.start,
        'history_len': HISTORY_LEN
    }

    plot_comprehensive_evaluation(eval_dash_data, save_name="task_comprehensive_eval.png")