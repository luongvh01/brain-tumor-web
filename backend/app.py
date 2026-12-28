from fastapi import FastAPI, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware
import os
import re
import tensorflow as tf
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input as mobilenet_preprocess
import numpy as np
import cv2
from PIL import Image
import io
import base64
import torch
import segmentation_models_pytorch as smp
from transformers import ViTConfig, ViTForImageClassification

# Import module khử nhiễu SwinIR (chạy GPU GTX 1650 Ti)
from swinir_denoiser import denoise_mri, DEVICE as SWINIR_DEVICE

app = FastAPI()

# Cho phép trang web (GitHub Pages / Cloudflare Pages) gọi API mà không bị chặn CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

CLASSES = ['glioma', 'meningioma', 'notumor', 'pituitary']
LABELS_VI = {
    'glioma': 'U thần kinh đệm (Glioma)',
    'meningioma': 'U màng não (Meningioma)',
    'notumor': 'Không có khối u (No Tumor)',
    'pituitary': 'U tuyến yên (Pituitary)'
}

# Load mô hình MobileNetV2 mới (đã train với Auto-Crop + CLAHE)
model = tf.keras.models.load_model("mobilenetv2_brain_tumor.keras", compile=False)

# Load mô hình U-Net 2D (best_unet_2d.pt)
UNET_DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
unet_model = smp.Unet(
    encoder_name="resnet34",
    encoder_weights=None,
    in_channels=3,
    classes=1,
).to(UNET_DEVICE)
unet_model.load_state_dict(torch.load("best_unet_2d.pt", map_location=UNET_DEVICE))
unet_model.eval()

# Load mô hình ViT-MAE (vit_mae_brain_tumor.pth) theo cờ MODEL_BACKEND ("mae" | "mobilenet")
MODEL_BACKEND = os.getenv("MODEL_BACKEND", "mae").lower()
MAE_PATH = "vit_mae_brain_tumor.pth"
MAE_DEVICE = os.getenv("MAE_DEVICE", UNET_DEVICE)
MAE_STRICT_CHECK = os.getenv("MAE_STRICT_CHECK", "0") == "1"
MAE_USE_CLAHE = os.getenv("MAE_USE_CLAHE", "1") == "1"

mae_model = None
mae_classes = CLASSES
mae_id2label = None
mae_img_size = 224
mae_patch_size = 16
mae_mean = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
mae_std = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)
mae_missing_count = 0
mae_unexpected_count = 0


def _normalize_class_name(name: str) -> str:
    return str(name).strip().lower().replace("-", "").replace("_", "").replace(" ", "")


def _align_probs_to_classes(probs: np.ndarray, source_classes: list[str]) -> tuple[np.ndarray, list[str]]:
    if len(source_classes) != len(probs):
        return probs, CLASSES
    src_norm = [_normalize_class_name(c) for c in source_classes]
    dst_norm = [_normalize_class_name(c) for c in CLASSES]
    if src_norm == dst_norm:
        return probs, CLASSES
    if set(src_norm) == set(dst_norm):
        aligned = np.zeros(len(CLASSES), dtype=np.float32)
        for i, k in enumerate(src_norm):
            aligned[dst_norm.index(k)] = probs[i]
        return aligned, CLASSES
    return probs, list(source_classes)


if os.path.exists(MAE_PATH):
    ckpt = torch.load(MAE_PATH, map_location="cpu", weights_only=False)
    state_dict = (
        ckpt["model_state_dict"]
        if isinstance(ckpt, dict) and "model_state_dict" in ckpt
        else ckpt
    )

    if isinstance(ckpt, dict):
        if isinstance(ckpt.get("id2label"), dict):
            mae_id2label = {int(k): str(v) for k, v in ckpt["id2label"].items()}
            mae_classes = [mae_id2label[i] for i in sorted(mae_id2label)]
        elif ckpt.get("class_names"):
            mae_classes = list(ckpt["class_names"])
        if ckpt.get("image_size"):
            img_sz = ckpt["image_size"]
            mae_img_size = int(img_sz[0] if isinstance(img_sz, (tuple, list)) else img_sz)
        if ckpt.get("mean") is not None:
            mae_mean = np.array(ckpt["mean"], dtype=np.float32).reshape(3, 1, 1)
        if ckpt.get("std") is not None:
            mae_std = np.array(ckpt["std"], dtype=np.float32).reshape(3, 1, 1)

    num_labels = (
        state_dict["classifier.weight"].shape[0]
        if "classifier.weight" in state_dict
        else len(mae_classes)
    )
    hidden_size = (
        state_dict["classifier.weight"].shape[1]
        if "classifier.weight" in state_dict
        else 768
    )
    mae_patch_size = (
        state_dict["vit.embeddings.patch_embeddings.projection.weight"].shape[-1]
        if "vit.embeddings.patch_embeddings.projection.weight" in state_dict
        else 16
    )

    mae_cfg = ViTConfig(
        image_size=mae_img_size,
        patch_size=mae_patch_size,
        hidden_size=hidden_size,
        num_hidden_layers=12,
        num_attention_heads=12 if hidden_size == 768 else max(1, hidden_size // 64),
        intermediate_size=hidden_size * 4,
        num_labels=num_labels,
        attn_implementation="eager",
    )
    mae_model = ViTForImageClassification(mae_cfg)
    def _remap_mae_state_dict(sd: dict) -> dict:
        out = {}
        qkv = {"q_proj": "query", "k_proj": "key", "v_proj": "value"}
        for k, v in sd.items():
            nk = k
            if m := re.match(r"^vit\.layers\.(\d+)\.attention\.(q_proj|k_proj|v_proj)\.(weight|bias)$", nk):
                nk = f"vit.encoder.layer.{m.group(1)}.attention.attention.{qkv[m.group(2)]}.{m.group(3)}"
            elif m := re.match(r"^vit\.layers\.(\d+)\.attention\.o_proj\.(weight|bias)$", nk):
                nk = f"vit.encoder.layer.{m.group(1)}.attention.output.dense.{m.group(2)}"
            elif m := re.match(r"^vit\.layers\.(\d+)\.layernorm_before\.(weight|bias)$", nk):
                nk = f"vit.encoder.layer.{m.group(1)}.layernorm_before.{m.group(2)}"
            elif m := re.match(r"^vit\.layers\.(\d+)\.layernorm_after\.(weight|bias)$", nk):
                nk = f"vit.encoder.layer.{m.group(1)}.layernorm_after.{m.group(2)}"
            elif m := re.match(r"^vit\.layers\.(\d+)\.mlp\.fc1\.(weight|bias)$", nk):
                nk = f"vit.encoder.layer.{m.group(1)}.intermediate.dense.{m.group(2)}"
            elif m := re.match(r"^vit\.layers\.(\d+)\.mlp\.fc2\.(weight|bias)$", nk):
                nk = f"vit.encoder.layer.{m.group(1)}.output.dense.{m.group(2)}"
            out[nk] = v
        return out

    state_dict = _remap_mae_state_dict(state_dict)
    state_dict = _remap_mae_state_dict(state_dict)
    missing, unexpected = mae_model.load_state_dict(state_dict, strict=False)
    mae_missing_count = len(missing)
    mae_unexpected_count = len(unexpected)

    if MAE_STRICT_CHECK and (mae_missing_count > 0 or mae_unexpected_count > 0):
        raise RuntimeError(
            f"[MAE] Checkpoint mismatch: missing={mae_missing_count}, unexpected={mae_unexpected_count}"
        )

    try:
        mae_model = mae_model.to(MAE_DEVICE, dtype=torch.float32).eval()
    except RuntimeError:
        MAE_DEVICE = "cpu"
        mae_model = mae_model.to(MAE_DEVICE, dtype=torch.float32).eval()

    print(
        f"[MAE] Loaded {MAE_PATH} on {MAE_DEVICE} | classes={mae_classes} | "
        f"missing={mae_missing_count} unexpected={mae_unexpected_count} | use_clahe={MAE_USE_CLAHE}"
    )


def find_last_conv_layer(keras_model):
    """Ưu tiên lấy lớp out_relu của MobileNetV2 để Grad-CAM sắc nét và đúng vùng u hơn."""
    for layer in reversed(keras_model.layers):
        if layer.name == "out_relu":
            return layer.name
    for layer in reversed(keras_model.layers):
        if hasattr(layer, "layers"):
            for sub_layer in reversed(layer.layers):
                if sub_layer.name == "out_relu":
                    return (layer.name, sub_layer.name)
    # Fallback nếu không tìm thấy out_relu
    for layer in reversed(keras_model.layers):
        if isinstance(layer, (tf.keras.layers.Conv2D, tf.keras.layers.DepthwiseConv2D)):
            return layer.name
    for layer in reversed(keras_model.layers):
        if hasattr(layer, "layers"):
            for sub_layer in reversed(layer.layers):
                if isinstance(sub_layer, (tf.keras.layers.Conv2D, tf.keras.layers.DepthwiseConv2D)):
                    return (layer.name, sub_layer.name)
    return None


LAST_CONV = find_last_conv_layer(model)


def auto_crop_and_clahe(img_rgb: np.ndarray, target_size=(224, 224)):
    """Cắt sát hộp sọ và cân bằng sáng cục bộ CLAHE - khớp 100% với lúc train trên Kaggle."""
    img = img_rgb.astype(np.uint8)
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)

    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    thresh = cv2.threshold(blurred, 45, 255, cv2.THRESH_BINARY)[1]
    thresh = cv2.erode(thresh, None, iterations=2)
    thresh = cv2.dilate(thresh, None, iterations=2)

    contours, _ = cv2.findContours(thresh.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        c = max(contours, key=cv2.contourArea)
        x, y, w, h = cv2.boundingRect(c)
        if w > img.shape[1] * 0.25 and h > img.shape[0] * 0.25:
            img = img[y:y+h, x:x+w]

    cropped_preview = img.copy()

    lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    cl = clahe.apply(l)
    merged = cv2.merge((cl, a, b))
    img_clahe = cv2.cvtColor(merged, cv2.COLOR_LAB2RGB)

    img_resized = cv2.resize(img_clahe, target_size, interpolation=cv2.INTER_AREA)
    return img_resized.astype(np.float32), cropped_preview


def rgb_to_base64_png(rgb_img: np.ndarray) -> str:
    bgr = cv2.cvtColor(rgb_img, cv2.COLOR_RGB2BGR)
    _, buffer = cv2.imencode('.png', bgr)
    return "data:image/png;base64," + base64.b64encode(buffer).decode('utf-8')


def to_base64_png(gray_img: np.ndarray) -> str:
    norm = cv2.normalize(gray_img, None, 0, 255, cv2.NORM_MINMAX)
    norm = norm.astype(np.uint8)
    _, buffer = cv2.imencode('.png', norm)
    return "data:image/png;base64," + base64.b64encode(buffer).decode('utf-8')


def _overlay_heatmap_smooth(
    cropped_rgb: np.ndarray,
    heatmap_01: np.ndarray,
    alpha: float = 0.50,
    threshold: float = 0.40,
    fallback_threshold: float = 0.25,
    colormap: int = cv2.COLORMAP_INFERNO,
) -> str:
    h, w = cropped_rgb.shape[:2]
    heatmap_resized = cv2.resize(heatmap_01.astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
    heatmap_resized = np.clip(heatmap_resized, 0.0, 1.0)

    def _build_strength(thresh_val: float) -> np.ndarray:
        denom = max(1.0 - thresh_val, 1e-8)
        s = np.clip((heatmap_resized - thresh_val) / denom, 0.0, 1.0)
        return cv2.GaussianBlur(s, (9, 9), 0)

    strength = _build_strength(threshold)
    if float(strength.max()) < 0.08 and fallback_threshold < threshold:
        strength = _build_strength(fallback_threshold)

    if float(strength.max()) < 1e-4:
        return rgb_to_base64_png(cropped_rgb)

    heatmap_uint8 = np.uint8(255.0 * strength)
    heatmap_color_bgr = cv2.applyColorMap(heatmap_uint8, colormap)
    heatmap_color_rgb = cv2.cvtColor(heatmap_color_bgr, cv2.COLOR_BGR2RGB).astype(np.float32)

    alpha_map = (strength * alpha)[..., np.newaxis]
    base_rgb = cropped_rgb.astype(np.float32)
    overlay = base_rgb * (1.0 - alpha_map) + heatmap_color_rgb * alpha_map
    overlay_uint8 = np.clip(overlay, 0, 255).astype(np.uint8)
    return rgb_to_base64_png(overlay_uint8)


def generate_gradcam(
    img_array: np.ndarray,
    cropped_rgb: np.ndarray,
    pred_index: int,
    alpha: float = 0.50,
    threshold: float = 0.40,
    fallback_threshold: float = 0.25,
    colormap: int = cv2.COLORMAP_INFERNO,
):
    if LAST_CONV is None:
        return None

    img_tensor = tf.cast(img_array, tf.float32)

    if isinstance(LAST_CONV, tuple):
        base_name, conv_name = LAST_CONV
        base_model = model.get_layer(base_name)
        grad_base = tf.keras.models.Model(
            inputs=base_model.inputs,
            outputs=[base_model.get_layer(conv_name).output, base_model.output]
        )
        base_idx = [l.name for l in model.layers].index(base_name)
        tail_layers = model.layers[base_idx + 1:]

        with tf.GradientTape() as tape:
            conv_outputs, x = grad_base(img_tensor, training=False)
            tape.watch(conv_outputs)
            for layer in tail_layers:
                x = layer(x, training=False)
            class_channel = x[:, pred_index]
    else:
        grad_model = tf.keras.models.Model(
            inputs=model.inputs,
            outputs=[model.get_layer(LAST_CONV).output, model.output]
        )
        with tf.GradientTape() as tape:
            conv_outputs, predictions = grad_model(img_tensor, training=False)
            class_channel = predictions[:, pred_index]

    grads = tape.gradient(class_channel, conv_outputs)
    if grads is None:
        return None

    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    conv_outputs = conv_outputs[0]
    heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)
    heatmap = tf.maximum(heatmap, 0)
    max_val = tf.math.reduce_max(heatmap)
    if float(max_val) < 1e-8:
        return rgb_to_base64_png(cropped_rgb)
    heatmap = (heatmap / max_val).numpy().astype(np.float32)

    return _overlay_heatmap_smooth(
        cropped_rgb,
        heatmap,
        alpha=alpha,
        threshold=threshold,
        fallback_threshold=fallback_threshold,
        colormap=colormap,
    )


def generate_mae_attention_rollout(
    mae_tensor: torch.Tensor,
    cropped_rgb: np.ndarray,
    discard_ratio: float = 0.65,
    alpha: float = 0.45,
    threshold: float = 0.45,
    fallback_threshold: float = 0.25,
    colormap: int = cv2.COLORMAP_INFERNO,
) -> str:
    """Tính Attention Rollout cho ViT-MAE để đồng bộ bản đồ chú ý với nhánh phân loại MAE."""
    if mae_model is None:
        return rgb_to_base64_png(cropped_rgb)

    with torch.inference_mode():
        outputs = mae_model(mae_tensor.float(), output_attentions=True)
        attentions = outputs.attentions

    if not attentions:
        return rgb_to_base64_png(cropped_rgb)

    # attentions: tuple of (B, heads, N, N) -> trung bình theo heads
    result = torch.eye(attentions[0].size(-1), device=attentions[0].device)
    for attn in attentions:
        attn_heads_fused = attn.mean(dim=1)[0]  # (N, N)
        if discard_ratio > 0:
            flat = attn_heads_fused.view(-1)
            k = int(flat.numel() * discard_ratio)
            if k > 0:
                thresh_val = torch.topk(flat, k, largest=False).values.max()
                attn_heads_fused = torch.where(
                    attn_heads_fused < thresh_val,
                    torch.zeros_like(attn_heads_fused),
                    attn_heads_fused,
                )
        attn_aug = attn_heads_fused + torch.eye(attn_heads_fused.size(-1), device=attn_heads_fused.device)
        attn_aug = attn_aug / attn_aug.sum(dim=-1, keepdim=True).clamp(min=1e-8)
        result = torch.matmul(attn_aug, result)

    # Lấy attention từ CLS token (0) tới các patch (1:)
    mask = result[0, 1:].detach().cpu().numpy().astype(np.float32)
    grid_size = mae_img_size // max(mae_patch_size, 1)
    if mask.size != grid_size * grid_size:
        side = int(np.sqrt(mask.size))
        if side * side == mask.size:
            grid_size = side
        else:
            return rgb_to_base64_png(cropped_rgb)

    heatmap = mask.reshape(grid_size, grid_size)
    heatmap = np.maximum(heatmap, 0.0)
    max_val = float(heatmap.max())
    if max_val < 1e-8:
        return rgb_to_base64_png(cropped_rgb)
    heatmap = heatmap / max_val

    return _overlay_heatmap_smooth(
        cropped_rgb,
        heatmap,
        alpha=alpha,
        threshold=threshold,
        fallback_threshold=fallback_threshold,
        colormap=colormap,
    )


def generate_unet_heatmap_base64(cropped_rgb: np.ndarray, alpha: float = 0.45) -> str:
    """Tạo bản đồ nhiệt vùng nghi ngờ khối u bằng mô hình U-Net 2D (best_unet_2d.pt)."""
    gray = cv2.cvtColor(cropped_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    orig_h, orig_w = gray.shape

    mask = gray > 0
    if mask.any():
        mean, std = gray[mask].mean(), gray[mask].std() + 1e-6
        norm = (gray - mean) / std
    else:
        norm = gray
    norm = np.clip(norm, -5, 5)

    resized = cv2.resize(norm, (224, 224), interpolation=cv2.INTER_LINEAR)
    inp = np.stack([resized, resized, resized], axis=0)  # (3, 224, 224)
    tensor = torch.from_numpy(inp).unsqueeze(0).float().to(UNET_DEVICE)

    with torch.inference_mode():
        logits = unet_model(tensor)
        prob = torch.sigmoid(logits)[0, 0].cpu().numpy()

    prob_resized = cv2.resize(prob, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)
    heatmap_uint8 = np.uint8(255 * prob_resized)
    heatmap_color_bgr = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
    heatmap_color_rgb = cv2.cvtColor(heatmap_color_bgr, cv2.COLOR_BGR2RGB)

    overlay = cv2.addWeighted(cropped_rgb, 1.0 - alpha, heatmap_color_rgb, alpha, 0)
    return rgb_to_base64_png(overlay)


def generate_fft_analysis(cropped_rgb: np.ndarray, cutoff: int = 25) -> dict:
    gray = cv2.cvtColor(cropped_rgb, cv2.COLOR_RGB2GRAY)
    gray = cv2.resize(gray, (224, 224))

    f = np.fft.fft2(gray)
    fshift = np.fft.fftshift(f)
    magnitude = np.log1p(np.abs(fshift))

    rows, cols = gray.shape
    crow, ccol = rows // 2, cols // 2
    y, x = np.ogrid[:rows, :cols]
    mask_area = (x - ccol) ** 2 + (y - crow) ** 2 <= cutoff ** 2

    lpf_mask = np.zeros((rows, cols), np.float32)
    lpf_mask[mask_area] = 1
    hpf_mask = 1 - lpf_mask

    img_lpf = np.abs(np.fft.ifft2(np.fft.ifftshift(fshift * lpf_mask)))
    img_hpf = np.abs(np.fft.ifft2(np.fft.ifftshift(fshift * hpf_mask)))

    return {
        "lpf": to_base64_png(img_lpf),
        "hpf": to_base64_png(img_hpf),
        "magnitude": to_base64_png(magnitude)
    }


def preprocess_mri_image(image_bytes: bytes, target_size=(224, 224)):
    img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    img_np = np.array(img)
    img_clahe, cropped = auto_crop_and_clahe(img_np, target_size=target_size)
    img_array = mobilenet_preprocess(img_clahe)
    img_array = np.expand_dims(img_array, axis=0)
    return img_array, cropped, img_clahe


def build_mae_tensor(cropped_rgb: np.ndarray, clahe_rgb: np.ndarray | None = None) -> torch.Tensor:
    source_rgb = clahe_rgb if (MAE_USE_CLAHE and clahe_rgb is not None) else cropped_rgb
    mae_rgb = cv2.resize(
        source_rgb,
        (mae_img_size, mae_img_size),
        interpolation=cv2.INTER_AREA,
    ).astype(np.float32) / 255.0
    mae_chw = np.transpose(mae_rgb, (2, 0, 1))
    mae_norm = (mae_chw - mae_mean) / mae_std
    return torch.from_numpy(mae_norm).unsqueeze(0).to(MAE_DEVICE, dtype=torch.float32)


def predict_with_mae(mae_tensor: torch.Tensor):
    if mae_model is None:
        raise RuntimeError("ViT-MAE model is not loaded")
    with torch.inference_mode():
        logits = mae_model(mae_tensor.float()).logits
        probs = torch.softmax(logits.float(), dim=-1)[0].cpu().numpy()

    return _align_probs_to_classes(probs, mae_classes)


@app.get("/")
def home():
    return {
        "status": "API Phan loai u nao MRI (MobileNetV2 / ViT-MAE + Auto-Crop + CLAHE + Grad-CAM/Rollout + U-Net + FFT + SwinIR) dang hoat dong!",
        "model_backend": MODEL_BACKEND,
        "mae_loaded": mae_model is not None,
        "mae_device": MAE_DEVICE if mae_model is not None else None,
        "mae_missing_keys": mae_missing_count,
        "mae_unexpected_keys": mae_unexpected_count,
        "mae_strict_check": MAE_STRICT_CHECK,
        "mae_use_clahe": MAE_USE_CLAHE,
        "gradcam_layer": str(LAST_CONV),
        "swinir_device": str(SWINIR_DEVICE),
        "unet_device": str(UNET_DEVICE),
    }


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    contents = await file.read()
    img_array, cropped, img_clahe = preprocess_mri_image(contents, target_size=(224, 224))

    use_mae = MODEL_BACKEND == "mae" and mae_model is not None
    mae_tensor = None

    if use_mae:
        mae_tensor = build_mae_tensor(cropped, clahe_rgb=img_clahe)
        preds, active_classes = predict_with_mae(mae_tensor)
        idx = int(np.argmax(preds))
        class_name = active_classes[idx]
        gradcam_image = generate_mae_attention_rollout(
            mae_tensor,
            cropped,
            discard_ratio=0.65,
            alpha=0.45,
            threshold=0.45,
            fallback_threshold=0.25,
            colormap=cv2.COLORMAP_INFERNO,
        )
        vis_method = "Attention Rollout (ViT-MAE)"
    else:
        preds = model(img_array, training=False).numpy()[0]
        active_classes = CLASSES
        idx = int(np.argmax(preds))
        class_name = active_classes[idx]
        gradcam_image = generate_gradcam(
            img_array,
            cropped,
            idx,
            alpha=0.50,
            threshold=0.40,
            fallback_threshold=0.25,
            colormap=cv2.COLORMAP_INFERNO,
        )
        vis_method = "Grad-CAM (MobileNetV2)"

    # Tạo ảnh bản đồ nhiệt U-Net 2D (best_unet_2d.pt)
    unet_heatmap = generate_unet_heatmap_base64(cropped, alpha=0.45)

    # Tạo ảnh phân tích FFT
    fft_images = generate_fft_analysis(cropped, cutoff=25)

    # Khử nhiễu ảnh MRI bằng SwinIR trên GPU (GTX 1650 Ti)
    cropped_bgr = cv2.cvtColor(cropped, cv2.COLOR_RGB2BGR)
    denoised_bgr = denoise_mri(cropped_bgr, max_size=256)
    denoised_rgb = cv2.cvtColor(denoised_bgr, cv2.COLOR_BGR2RGB)
    denoised_image = rgb_to_base64_png(denoised_rgb)

    cropped_preview_b64 = rgb_to_base64_png(cropped)
    if gradcam_image is None:
        gradcam_image = cropped_preview_b64

    probs_list = [float(p) if np.isfinite(p) else 0.0 for p in preds]
    best_conf = probs_list[idx] if idx < len(probs_list) else 0.0

    return {
        "class_name": class_name,
        "label_vi": LABELS_VI.get(class_name, class_name),
        "confidence": best_conf,
        "probabilities": {cls: val for cls, val in zip(active_classes, probs_list)},
        "model_backend": "mae" if use_mae else "mobilenet",
        "vis_method": vis_method,
        "cropped_preview": cropped_preview_b64,
        "denoised": denoised_image,
        "gradcam": gradcam_image,
        "heatmap": unet_heatmap,
        "fft": fft_images,
    }