from fastapi import FastAPI, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware
import tensorflow as tf
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input as mobilenet_preprocess
import numpy as np
import cv2
from PIL import Image
import io
import base64
import torch
import segmentation_models_pytorch as smp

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


def generate_gradcam(img_array: np.ndarray, cropped_rgb: np.ndarray, pred_index: int, alpha: float = 0.45):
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
    heatmap = tf.maximum(heatmap, 0) / (tf.math.reduce_max(heatmap) + 1e-8)
    heatmap_np = heatmap.numpy()
    heatmap_np = np.where(heatmap_np > 0.3, heatmap_np, 0)  # Bỏ nền mờ, chỉ tô vùng tập trung cao

    h, w = cropped_rgb.shape[:2]
    heatmap_resized = cv2.resize(heatmap_np, (w, h))
    heatmap_uint8 = np.uint8(255 * heatmap_resized)
    heatmap_color_bgr = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
    heatmap_color_rgb = cv2.cvtColor(heatmap_color_bgr, cv2.COLOR_BGR2RGB)

    overlay = cv2.addWeighted(cropped_rgb, 1.0 - alpha, heatmap_color_rgb, alpha, 0)
    return rgb_to_base64_png(overlay)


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

    with torch.no_grad():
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
    return img_array, cropped


@app.get("/")
def home():
    return {
        "status": "API Phan loai u nao MRI (MobileNetV2 + Auto-Crop + CLAHE + Grad-CAM + U-Net + FFT + SwinIR) dang hoat dong!",
        "gradcam_layer": str(LAST_CONV),
        "swinir_device": str(SWINIR_DEVICE),
        "unet_device": str(UNET_DEVICE)
    }


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    contents = await file.read()
    img_array, cropped = preprocess_mri_image(contents, target_size=(224, 224))

    preds = model.predict(img_array)[0]
    idx = int(np.argmax(preds))
    class_name = CLASSES[idx]

    # Tạo ảnh bản đồ nhiệt Grad-CAM
    gradcam_image = generate_gradcam(img_array, cropped, idx)

    # Tạo ảnh bản đồ nhiệt U-Net 2D (best_unet_2d.pt)
    unet_heatmap = generate_unet_heatmap_base64(cropped, alpha=0.45)

    # Tạo ảnh phân tích FFT
    fft_images = generate_fft_analysis(cropped, cutoff=25)

    # Khử nhiễu ảnh MRI bằng SwinIR trên GPU (GTX 1650 Ti)
    cropped_bgr = cv2.cvtColor(cropped, cv2.COLOR_RGB2BGR)
    denoised_bgr = denoise_mri(cropped_bgr, max_size=256)
    denoised_rgb = cv2.cvtColor(denoised_bgr, cv2.COLOR_BGR2RGB)
    denoised_image = rgb_to_base64_png(denoised_rgb)

    return {
        "class_name": class_name,
        "label_vi": LABELS_VI[class_name],
        "confidence": float(preds[idx]),
        "probabilities": {cls: float(p) for cls, p in zip(CLASSES, preds)},
        "cropped_preview": rgb_to_base64_png(cropped),
        "denoised": denoised_image,
        "gradcam": gradcam_image,
        "heatmap": unet_heatmap,
        "fft": fft_images
    }