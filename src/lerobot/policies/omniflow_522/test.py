import os
import decord
import numpy as np
import torch
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from sklearn.decomposition import PCA
from transformers import VideoMAEImageProcessor, AutoModel, AutoConfig

# ========== 获取当前脚本所在目录 ==========
script_dir = os.path.dirname(os.path.abspath(__file__))

# ========== 1. 加载模型和处理器 ==========
print("加载 processor...")
processor = VideoMAEImageProcessor.from_pretrained("revliter/internvideo_next_base_p14_res224_f16")

print("加载 config...")
config = AutoConfig.from_pretrained("revliter/internvideo_next_base_p14_res224_f16", trust_remote_code=True)
# 根据你的设置禁用 Flash Attention（如果显存不够可以保持 False，但 16 帧通常不会 OOM）
config.model_config['use_flash_attn'] = False
config.model_config['use_fused_rmsnorm'] = False
config.model_config['use_fused_mlp'] = False

print("加载模型...")
model = AutoModel.from_pretrained('revliter/internvideo_next_base_p14_res224_f16', config=config, trust_remote_code=True)
model = model.cuda().half()
model.eval()  # 设置为评估模式
torch.cuda.empty_cache()

# ========== 2. 读取视频并采样固定帧数 ==========
video_path = "/home/haichao/feng/lerobot/UniVideo-main/demo/video_edit/eval_episode_0.mp4"
print(f"读取视频: {video_path}")
vr = decord.VideoReader(video_path)
total_frames = len(vr)
print(f"视频总帧数: {total_frames}")

# 采样 32 帧（可根据需要修改）
num_frames_needed = 32
indices = np.linspace(0, total_frames - 1, num_frames_needed, dtype=int)
frames = vr.get_batch(indices).asnumpy()  # shape: (32, H, W, 3)
print(f"采样帧形状: {frames.shape}")

# ========== 3. 预处理并提取特征 ==========
print("预处理视频帧...")
inputs = processor(list(frames), return_tensors="pt")  # 需要传入 list of numpy arrays
pixel_values = inputs['pixel_values'].permute(0, 2, 1, 3, 4).half().cuda()
print(f"输入 tensor 形状: {pixel_values.shape}")

print("提取特征...")
with torch.no_grad():
    output_embedding = model.extract_features(pixel_values)  # shape: (1, N, D)
print(f"输出特征形状: {output_embedding.shape}")

# 释放部分显存
torch.cuda.empty_cache()

# ========== 4. PCA 降维到 3 维并可视化 ==========
# 将 token 特征转换为 numpy: (N, D)
tokens = output_embedding[0].cpu().float().numpy()  # (N, D)
print(f"Token 数量: {tokens.shape[0]}, 特征维度: {tokens.shape[1]}")

# PCA 降维
print("计算 PCA (降到3维)...")
pca = PCA(n_components=3)
tokens_pca = pca.fit_transform(tokens)  # (N, 3)

print(f"解释方差比: {pca.explained_variance_ratio_}")
print(f"累计解释方差: {np.sum(pca.explained_variance_ratio_):.4f}")

# 3D 可视化
fig = plt.figure(figsize=(10, 8))
ax = fig.add_subplot(111, projection='3d')
sc = ax.scatter(tokens_pca[:, 0], tokens_pca[:, 1], tokens_pca[:, 2],
                c=np.arange(tokens.shape[0]), cmap='viridis', s=10, alpha=0.7)
ax.set_xlabel('Principal Component 1')
ax.set_ylabel('Principal Component 2')
ax.set_zlabel('Principal Component 3')
ax.set_title(f'3D PCA of Video Tokens ({num_frames_needed} frames, {tokens.shape[0]} tokens)\n'
             f'Explained var: PC1={pca.explained_variance_ratio_[0]:.3f}, '
             f'PC2={pca.explained_variance_ratio_[1]:.3f}, PC3={pca.explained_variance_ratio_[2]:.3f}')
plt.colorbar(sc, label='Token index')
plt.show()

# 保存图片到脚本所在目录
png_path = os.path.join(script_dir, "tokens_pca_3d.png")
plt.savefig(png_path)
print(f"3D PCA 可视化已保存到 {png_path}")

# 保存 PCA 结果到脚本所在目录
npy_path = os.path.join(script_dir, "tokens_pca.npy")
np.save(npy_path, tokens_pca)
print(f"PCA 结果已保存到 {npy_path}")