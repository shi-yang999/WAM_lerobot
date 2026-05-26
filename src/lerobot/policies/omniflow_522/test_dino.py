import os
import numpy as np
import cv2
import torch
from PIL import Image
from transformers import (
    AutoModel,
    AutoProcessor,
    CLIPImageProcessor,
    CLIPVisionModel,
    Sam2Model,
    Sam2Processor,
    SiglipImageProcessor,
    SiglipVisionModel,
)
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

    # L2 归一化：消除模长差异，让 PCA 更关注方向/结构信息
    # 对 CLIP 等对比学习模型尤为重要，否则方差会被单一主导分量淹没
    norms = np.linalg.norm(patch_flat, axis=1, keepdims=True)
    patch_flat = patch_flat / (norms + 1e-8)

    pca = PCA(n_components=3)
    patch_pca = pca.fit_transform(patch_flat)

    # 归一化到 [0,1]
    patch_pca -= patch_pca.min()
    patch_pca /= patch_pca.max() + 1e-8

    pca_image = patch_pca.reshape(H, W, 3)

    # 上采样至原图尺寸
    pca_image = cv2.resize(pca_image, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)
    pca_image = (np.clip(pca_image, 0, 1) * 255).astype(np.uint8)

    img = Image.fromarray(pca_image)
    img.save(save_path)
    print(f"Saved visualization: {save_path}")
    return pca_image


# ---------- 准备图片 ----------
img = Image.open('/home/haichao/feng/lerobot/src/lerobot/policies/omniflow/env.png').convert('RGB')
orig_w, orig_h = img.size

# ---------- 模型1: C-RADIOv4 ----------
print("Loading C-RADIOv4 ...")
cradio_repo = "nvidia/C-RADIOv4-H"
cradio_processor = CLIPImageProcessor.from_pretrained(cradio_repo)
cradio_model = AutoModel.from_pretrained(cradio_repo, trust_remote_code=True)
cradio_model.eval().cuda()

cradio_inputs = cradio_processor(images=img, return_tensors='pt', do_resize=True)
cradio_pixels = cradio_inputs['pixel_values'].cuda()

with torch.no_grad():
    _, cradio_features = cradio_model(cradio_pixels)   # (1, N, D)

num_patches = cradio_features.shape[1]          # e.g. 1024
H_cr = W_cr = int(num_patches ** 0.5)

cradio_features = rearrange(cradio_features, 'b (h w) d -> b h w d',
                            h=H_cr, w=W_cr)
cradio_features = cradio_features.squeeze(0).cpu().numpy()

# ---------- 模型2: DINOv3 (ViT-S/16) ----------
print("Loading DINOv3 ...")
dinov3_model = timm.create_model(
    'vit_small_patch16_dinov3.lvd1689m',
    pretrained=True,
    num_classes=0,
)
dinov3_model.eval().cuda()

data_config = timm.data.resolve_model_data_config(dinov3_model)
transforms = timm.data.create_transform(**data_config, is_training=False)

dinov3_input = transforms(img).unsqueeze(0).cuda()

with torch.no_grad():
    dinov3_patches = dinov3_model.forward_features(dinov3_input)
# 去掉 prefix tokens（cls + registers）
dinov3_patches = dinov3_patches[:, dinov3_model.num_prefix_tokens:, :]

patch_size = dinov3_model.patch_embed.patch_size
if isinstance(patch_size, (tuple, list)):
    patch_h, patch_w = patch_size
else:
    patch_h = patch_w = patch_size
_, _, input_h, input_w = dinov3_input.shape
H_dino = input_h // patch_h
W_dino = input_w // patch_w

assert dinov3_patches.shape[1] == H_dino * W_dino, \
    f"Patch count mismatch: {dinov3_patches.shape[1]} != {H_dino} * {W_dino}"

dinov3_features = rearrange(dinov3_patches, 'b (h w) d -> b h w d',
                            h=H_dino, w=W_dino)
dinov3_features = dinov3_features.squeeze(0).cpu().numpy()

# ---------- 模型3: CLIP Base ----------
print("Loading CLIP Base ...")
clip_processor = CLIPImageProcessor.from_pretrained("openai/clip-vit-base-patch16")
clip_model = CLIPVisionModel.from_pretrained("openai/clip-vit-base-patch16")
clip_model.eval().cuda()

clip_inputs = clip_processor(images=img, return_tensors='pt')
clip_pixels = clip_inputs['pixel_values'].cuda()

with torch.no_grad():
    clip_output = clip_model(clip_pixels)
# CLIP 输出包含 cls token（第 0 位），需去掉
clip_features = clip_output.last_hidden_state[:, 1:, :]

clip_patch_size = clip_model.config.patch_size
_, _, clip_h, clip_w = clip_pixels.shape
H_clip = clip_h // clip_patch_size
W_clip = clip_w // clip_patch_size

assert clip_features.shape[1] == H_clip * W_clip, \
    f"CLIP patch count mismatch: {clip_features.shape[1]} != {H_clip} * {W_clip}"

clip_features = rearrange(clip_features, 'b (h w) d -> b h w d', h=H_clip, w=W_clip)
clip_features = clip_features.squeeze(0).cpu().numpy()

# ---------- 模型4: SigLIP ----------
print("Loading SigLIP ...")
siglip_processor = SiglipImageProcessor.from_pretrained("google/siglip-base-patch16-224")
siglip_model = SiglipVisionModel.from_pretrained("google/siglip-base-patch16-224")
siglip_model.eval().cuda()

siglip_inputs = siglip_processor(images=img, return_tensors='pt')
siglip_pixels = siglip_inputs['pixel_values'].cuda()

with torch.no_grad():
    siglip_output = siglip_model(siglip_pixels)
# SigLIP 的 last_hidden_state 不包含 cls token，可直接使用
siglip_features = siglip_output.last_hidden_state

siglip_patch_size = siglip_model.config.patch_size
_, _, siglip_h, siglip_w = siglip_pixels.shape
H_siglip = siglip_h // siglip_patch_size
W_siglip = siglip_w // siglip_patch_size

assert siglip_features.shape[1] == H_siglip * W_siglip, \
    f"SigLIP patch count mismatch: {siglip_features.shape[1]} != {H_siglip} * {W_siglip}"

siglip_features = rearrange(siglip_features, 'b (h w) d -> b h w d', h=H_siglip, w=W_siglip)
siglip_features = siglip_features.squeeze(0).cpu().numpy()

# ---------- 模型5: SAM 2 ----------
print("Loading SAM2 ...")
sam2_processor = Sam2Processor.from_pretrained("facebook/sam2-hiera-large")
sam2_model = Sam2Model.from_pretrained("facebook/sam2-hiera-large")
sam2_model.eval().cuda()

sam2_inputs = sam2_processor(images=img, return_tensors='pt')
sam2_pixels = sam2_inputs['pixel_values'].cuda()

with torch.no_grad():
    sam2_output = sam2_model.vision_encoder(sam2_pixels)
# SAM2 的 last_hidden_state 已经是空间张量 (B, H, W, D)
sam2_features = sam2_output.last_hidden_state.squeeze(0).cpu().numpy()  # (32, 32, 1152)

# ---------- 保存结果与可视化对比 ----------
script_dir = os.path.dirname(os.path.abspath(__file__))

save_cr = os.path.join(script_dir, "cradio_pca.png")
save_dino = os.path.join(script_dir, "dinov3_pca.png")
save_clip = os.path.join(script_dir, "clip_pca.png")
save_siglip = os.path.join(script_dir, "siglip_pca.png")
save_sam2 = os.path.join(script_dir, "sam2_pca.png")

cradio_img = visualize_patch_features(cradio_features, orig_w, orig_h, save_cr)
dino_img = visualize_patch_features(dinov3_features, orig_w, orig_h, save_dino)
clip_img = visualize_patch_features(clip_features, orig_w, orig_h, save_clip)
siglip_img = visualize_patch_features(siglip_features, orig_w, orig_h, save_siglip)
sam2_img = visualize_patch_features(sam2_features, orig_w, orig_h, save_sam2)

# 配置中文字体支持（使用系统实际可用的 CJK 字体）
matplotlib.rcParams['font.sans-serif'] = [
    'Noto Sans CJK JP', 'AR PL UKai CN', 'AR PL UMing CN', 'DejaVu Sans'
]
matplotlib.rcParams['axes.unicode_minus'] = False

orig_img = np.array(img)

images = [orig_img, cradio_img, dino_img, clip_img, siglip_img, sam2_img]
titles = [
    "原始图像",
    "C-RADIOv4 Patch 特征 (PCA)",
    "DINOv3 Patch 特征 (PCA)",
    "CLIP Base Patch 特征 (PCA)",
    "SigLIP Patch 特征 (PCA)",
    "SAM2 Patch 特征 (PCA)",
]

# 使用 2x3 网格，正好 6 张图
fig, axes = plt.subplots(2, 3, figsize=(orig_w * 3 / 150, orig_h * 2 / 150 + 1.5), dpi=150)

for ax, im, title in zip(axes.flat, images, titles):
    ax.imshow(im)
    ax.set_title(title, fontsize=12, fontweight='bold', pad=10)
    ax.axis('off')

fig.suptitle("Patch 特征可视化对比", fontsize=16, fontweight='bold', y=0.98)
plt.tight_layout(rect=[0, 0, 1, 0.94])

save_path = os.path.join(script_dir, "comparison.png")
fig.savefig(save_path, bbox_inches='tight', pad_inches=0.15)
plt.close(fig)
print(f"Comparison figure saved: {save_path}")
