from fastapi import FastAPI, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware
import tensorflow as tf
import numpy as np
import cv2
from PIL import Image
import io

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

# Load mô hình
model = tf.keras.models.load_model("mobilenetv2_brain_tumor.keras")


def preprocess_mri_image(image_bytes: bytes, target_size=(224, 224)):
    # 1. Đọc ảnh từ bytes gửi lên
    img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    img_np = np.array(img)
    orig_h, orig_w = img_np.shape[:2]

    # 2. Chuyển ảnh xám & làm mượt để loại bỏ nhiễu hạt, nét mảnh
    gray = cv2.cvtColor(img_np, cv2.COLOR_RGB2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)

    # Hạ ngưỡng xuống 25 để bắt trọn phần hộp sọ kể cả vùng hơi tối
    thresh = cv2.threshold(gray, 25, 255, cv2.THRESH_BINARY)[1]

    # Mở (erode -> dilate) mạnh hơn để xóa sạch các khung vuông/chữ mảnh ở góc ảnh
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel, iterations=2)
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel, iterations=2)

    # 3. Tìm contour lớn nhất (chính là hộp sọ / vùng não)
    contours, _ = cv2.findContours(thresh.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        c = max(contours, key=cv2.contourArea)
        area = cv2.contourArea(c)
        # Chỉ cắt khi vùng não chiếm diện tích hợp lý (> 5% diện tích ảnh)
        if area > (orig_h * orig_w * 0.05):
            x, y, w, h = cv2.boundingRect(c)
            # Nới nhẹ 2% viền xung quanh để không bị cắt sát quá mất chi tiết sọ
            pad_x = int(w * 0.02)
            pad_y = int(h * 0.02)
            x1 = max(0, x - pad_x)
            y1 = max(0, y - pad_y)
            x2 = min(orig_w, x + w + pad_x)
            y2 = min(orig_h, y + h + pad_y)
            img_np = img_np[y1:y2, x1:x2]

    # 4. Pad thêm viền đen thành hình vuông giữ đúng tỉ lệ
    h, w = img_np.shape[:2]
    max_side = max(h, w)
    square_img = np.zeros((max_side, max_side, 3), dtype=np.uint8)
    y_offset = (max_side - h) // 2
    x_offset = (max_side - w) // 2
    square_img[y_offset:y_offset+h, x_offset:x_offset+w] = img_np

    # 5. Resize về đúng 224x224 và chuẩn hóa pixel giống lúc train
    resized = cv2.resize(square_img, target_size, interpolation=cv2.INTER_AREA)
    img_array = resized.astype(np.float32) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    return img_array


@app.get("/")
def home():
    return {"status": "API Phan loai u nao MRI dang hoat dong!"}


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    contents = await file.read()
    img_array = preprocess_mri_image(contents, target_size=(224, 224))

    preds = model.predict(img_array)[0]
    idx = int(np.argmax(preds))
    class_name = CLASSES[idx]

    return {
        "class_name": class_name,
        "label_vi": LABELS_VI[class_name],
        "confidence": float(preds[idx]),
        "probabilities": {cls: float(p) for cls, p in zip(CLASSES, preds)}
    }