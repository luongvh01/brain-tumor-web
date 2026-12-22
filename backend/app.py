from fastapi import FastAPI, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware
import tensorflow as tf
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input as mobilenet_preprocess
import numpy as np
import cv2
from PIL import Image
import io
import base64

app = FastAPI()

# Cho phép trang web (Cloudflare Pages/Workers) gọi API mà không bị chặn CORS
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


def auto_crop_and_clahe(img_rgb: np.ndarray, target_size=(224, 224)):
    """Cắt sát hộp sọ và cân bằng sáng cục bộ CLAHE - khớp 100% với lúc train trên Kaggle."""
    img = img_rgb.astype(np.uint8)
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)

    # Làm mờ nhẹ để lọc nhiễu trước khi tìm contour hộp sọ
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    thresh = cv2.threshold(blurred, 45, 255, cv2.THRESH_BINARY)[1]
    thresh = cv2.erode(thresh, None, iterations=2)
    thresh = cv2.dilate(thresh, None, iterations=2)

    contours, _ = cv2.findContours(thresh.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        c = max(contours, key=cv2.contourArea)
        x, y, w, h = cv2.boundingRect(c)
        # Chỉ cắt nếu vùng não đủ lớn (tránh cắt nhầm vào logo)
        if w > img.shape[1] * 0.25 and h > img.shape[0] * 0.25:
            img = img[y:y+h, x:x+w]

    # Lưu bản cropped gốc để hiển thị preview và phân tích FFT
    cropped_preview = img.copy()

    # Cân bằng sáng cục bộ (CLAHE) trên kênh L
    lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    cl = clahe.apply(l)
    merged = cv2.merge((cl, a, b))
    img_clahe = cv2.cvtColor(merged, cv2.COLOR_LAB2RGB)

    img_resized = cv2.resize(img_clahe, target_size, interpolation=cv2.INTER_AREA)
    return img_resized.astype(np.float32), cropped_preview


def to_base64_png(gray_img: np.ndarray) -> str:
    """Chuẩn hóa ảnh xám về 0..255 và encode thành chuỗi base64 để hiển thị lên web"""
    norm = cv2.normalize(gray_img, None, 0, 255, cv2.NORM_MINMAX)
    norm = norm.astype(np.uint8)
    _, buffer = cv2.imencode('.png', norm)
    return "data:image/png;base64," + base64.b64encode(buffer).decode('utf-8')


def generate_fft_analysis(cropped_rgb: np.ndarray, cutoff: int = 25) -> dict:
    """Tạo 3 ảnh phân tích miền tần số FFT (LPF, HPF, Log-Magnitude)"""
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
    # 1. Đọc ảnh từ bytes gửi lên
    img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    img_np = np.array(img)

    # 2. Auto-Crop sát hộp sọ + CLAHE + Resize 224x224
    img_clahe, cropped = auto_crop_and_clahe(img_np, target_size=target_size)

    # 3. Chuẩn hóa theo MobileNetV2 ([-1, 1])
    img_array = mobilenet_preprocess(img_clahe)
    img_array = np.expand_dims(img_array, axis=0)

    return img_array, cropped


@app.get("/")
def home():
    return {"status": "API Phan loai u nao MRI (MobileNetV2 + Auto-Crop + CLAHE + FFT) dang hoat dong!"}


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    contents = await file.read()
    img_array, cropped = preprocess_mri_image(contents, target_size=(224, 224))

    preds = model.predict(img_array)[0]
    idx = int(np.argmax(preds))
    class_name = CLASSES[idx]

    # Tạo ảnh phân tích FFT để hiển thị thêm trên giao diện
    fft_images = generate_fft_analysis(cropped, cutoff=25)

    return {
        "class_name": class_name,
        "label_vi": LABELS_VI[class_name],
        "confidence": float(preds[idx]),
        "probabilities": {cls: float(p) for cls, p in zip(CLASSES, preds)},
        "cropped_preview": "data:image/png;base64," + base64.b64encode(
            cv2.imencode('.png', cv2.cvtColor(cropped, cv2.COLOR_RGB2BGR))[1]
        ).decode('utf-8'),
        "fft": fft_images
    }