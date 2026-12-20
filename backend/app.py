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

    # 2. Chuyển sang ảnh xám để tìm và cắt bỏ viền đen xung quanh hộp sọ
    gray = cv2.cvtColor(img_np, cv2.COLOR_RGB2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)

    thresh = cv2.threshold(gray, 45, 255, cv2.THRESH_BINARY)[1]
    thresh = cv2.erode(thresh, None, iterations=2)
    thresh = cv2.dilate(thresh, None, iterations=2)

    contours, _ = cv2.findContours(thresh.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        c = max(contours, key=cv2.contourArea)
        x, y, w, h = cv2.boundingRect(c)
        # Chỉ cắt khi vùng tìm được đủ lớn để tránh cắt nhầm nhiễu
        if w > 50 and h > 50:
            img_np = img_np[y:y+h, x:x+w]

    # 3. Pad thêm viền đen thành hình vuông để không bị méo ảnh khi resize
    h, w = img_np.shape[:2]
    max_side = max(h, w)
    square_img = np.zeros((max_side, max_side, 3), dtype=np.uint8)
    y_offset = (max_side - h) // 2
    x_offset = (max_side - w) // 2
    square_img[y_offset:y_offset+h, x_offset:x_offset+w] = img_np

    # 4. Resize về đúng 224x224 và chuẩn hóa giống lúc train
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