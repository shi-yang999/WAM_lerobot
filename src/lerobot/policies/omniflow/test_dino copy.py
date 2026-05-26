import os
import numpy as np
import cv2
import torch
from PIL import Image
from transformers import AutoModel, CLIPImageProcessor
from einops import rearrange
from sklearn.decomposition import PCA
import timm
import matplotlib
import matplotlib.pyplot as plt
from urllib.request import urlopen

# ---------- 工具函数：PCA 可视化 ----------
def visualize_patch_features(features, orig_w, orig_h, save_path):
    """
    features: np.ndarray, shape (H_p, W_p, D)  空间化的 patch 特征
    orig_w, orig_h: 原始图像宽高，用于上采样
    """
    H, W, D = features.shape
    patch_flat = features.reshape(-1, D)

    pca = PCA(n_components=3)
    patch_pca = pca.fit_transform(patch_flat)

    # 归一化到 [0,1]
    patch_pca -= patch_pca.min()
    patch_pca /= (patch_pca.max() - patch_pca.min())

    pca_image = patch_pca.reshape(H, W, 3)

    # 上采样至原图尺寸
    pca_image = cv2.resize(pca_image, (orig_w, orig_h),
                           interpolation=cv2.INTER_LINEAR)
    pca_image = (np.clip(pca_image, 0, 1) * 255).astype(np.uint8)

    img = Image.fromarray(pca_image)
    img.save(save_path)
    print(f"Saved visualization: {save_path}")
    return pca_image


# ---------- 准备图片 ----------
# 这里使用用户提供的在线图片，也可以换成自己的本地图片
# image_url = 'https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/beignets-task-guide.png'
# img = Image.open(urlopen(image_url)).convert('RGB')
img = Image.open('/home/haichao/feng/lerobot/src/lerobot/policies/omniflow/env.png').convert('RGB')
orig_w, orig_h = img.size

# ---------- 模型1: C-RADIOv4 ----------
print("Loading C-RADIOv4 ...")
cradio_repo = "nvidia/C-RADIOv4-H"
cradio_processor = CLIPImageProcessor.from_pretrained(cradio_repo)
cradio_model = AutoModel.from_pretrained(cradio_repo, trust_remote_code=True)
cradio_model.eval().cuda()

# 预处理
cradio_inputs = cradio_processor(images=img, return_tensors='pt', do_resize=True)
cradio_pixels = cradio_inputs['pixel_values'].cuda()

# 前向传播（关闭梯度）
# 前向传播
with torch.no_grad():
    _, cradio_features = cradio_model(cradio_pixels)   # (1, N, D)

# ---------- 修正：直接从 token 数反推网格尺寸 ----------
num_patches = cradio_features.shape[1]          # 1024
H_cr = W_cr = int(num_patches ** 0.5)          # 32
# 可选：如果非方形，可捕获乘积错误，但这里显然是方形

# 重整为空间张量
cradio_features = rearrange(cradio_features, 'b (h w) d -> b h w d',
                            h=H_cr, w=W_cr)   # 现在 (1, 32, 32, D)
cradio_features = cradio_features.squeeze(0).cpu().numpy()

# ---------- 模型2: DINOv3 (ViT-S/16) ----------
print("Loading DINOv3 ...")
dinov3_model = timm.create_model(
    'vit_large_patch16_dinov3.lvd1689m',
    pretrained=True,
    num_classes=0,  # 去除分类头
)
dinov3_model.eval().cuda()

# 获取模型专属 transforms（包括 resize, 归一化）
data_config = timm.data.resolve_model_data_config(dinov3_model)
transforms = timm.data.create_transform(**data_config, is_training=False)

# 预处理
dinov3_input = transforms(img).unsqueeze(0).cuda()  # (1, 3, H_dino, W_dino)

with torch.no_grad():
    dinov3_patches = dinov3_model.forward_features(dinov3_input)  # (1, num_tokens, dim)
# 去掉 prefix tokens（cls token + register tokens 等）
dinov3_patches = dinov3_patches[:, dinov3_model.num_prefix_tokens:, :]  # (1, num_patches, dim)

# 根据输入尺寸和 patch size 计算 patch 网格（兼容非方形输入）
patch_size = dinov3_model.patch_embed.patch_size
if isinstance(patch_size, (tuple, list)):
    patch_h, patch_w = patch_size
else:
    patch_h = patch_w = patch_size
_, _, input_h, input_w = dinov3_input.shape
H_dino = input_h // patch_h
W_dino = input_w // patch_w

# 安全检查：确保 token 数与网格匹配
assert dinov3_patches.shape[1] == H_dino * W_dino, \
    f"Patch count mismatch: {dinov3_patches.shape[1]} != {H_dino} * {W_dino}"

dinov3_features = rearrange(dinov3_patches, 'b (h w) d -> b h w d',
                            h=H_dino, w=W_dino)
dinov3_features = dinov3_features.squeeze(0).cpu().numpy()  # (H, W, D)

# ---------- 保存结果与可视化对比 ----------
script_dir = os.path.dirname(os.path.abspath(__file__))

save_cr = os.path.join(script_dir, "cradio_pca.png")
save_dino = os.path.join(script_dir, "dinov3_pca.png")
cradio_img = visualize_patch_features(cradio_features, orig_w, orig_h, save_cr)
dino_img = visualize_patch_features(dinov3_features, orig_w, orig_h, save_dino)

# 配置中文字体支持（使用系统实际可用的 CJK 字体）
matplotlib.rcParams['font.sans-serif'] = [
    'Noto Sans CJK JP', 'AR PL UKai CN', 'AR PL UMing CN', 'DejaVu Sans'
]
matplotlib.rcParams['axes.unicode_minus'] = False

orig_img = np.array(img)  # PIL -> numpy (H, W, 3)

images = [orig_img, cradio_img, dino_img]
titles = ["原始图像", "C-RADIOv4 Patch 特征 (PCA)", "DINOv3 Patch 特征 (PCA)"]

n_imgs = len(images)
fig, axes = plt.subplots(
    1, n_imgs,
    figsize=(orig_w * n_imgs / 150, orig_h / 150 + 1.2),
    dpi=150
)

for ax, im, title in zip(axes, images, titles):
    ax.imshow(im)
    ax.set_title(title, fontsize=14, fontweight='bold', pad=12)
    ax.axis('off')

fig.suptitle("Patch 特征可视化对比", fontsize=16, fontweight='bold', y=0.98)
plt.tight_layout(rect=[0, 0, 1, 0.94])

save_path = os.path.join(script_dir, "comparison.png")
fig.savefig(save_path, bbox_inches='tight', pad_inches=0.15)
plt.close(fig)
print(f"Comparison figure saved: {save_path}")