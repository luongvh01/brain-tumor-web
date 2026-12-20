from fastapi import FastAPI, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware
import tensorflow as tf
import numpy as np
from PIL import Image
import io

app = FastAPI()

# Cho phép trang web (Cloudflare Pages) gọi API mà không bị chặn CORS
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

@app.get("/")
def home():
    return {"status": "API Phan loai u nao MRI dang hoat dong!"}

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    contents = await file.read()
    image = Image.open(io.BytesIO(contents)).convert("RGB").resize((224, 224))
    img_array = np.expand_dims(np.array(image, dtype=np.float32) / 255.0, axis=0)

    preds = model.predict(img_array)[0]
    idx = int(np.argmax(preds))
    class_name = CLASSES[idx]

    return {
        "class_name": class_name,
        "label_vi": LABELS_VI[class_name],
        "confidence": float(preds[idx]),
        "probabilities": {cls: float(p) for cls, p in zip(CLASSES, preds)}
    }