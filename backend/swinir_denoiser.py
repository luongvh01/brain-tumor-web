import cv2
import numpy as np
import torch
from network_swinir import SwinIR

# Khởi tạo thiết bị (ưu tiên GPU GTX 1650 Ti)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MODEL_PATH = "swinir_gray_dn.pth"
_swinir_model = None


def load_swinir():
  """Load model SwinIR một lần duy nhất."""
  global _swinir_model
  if _swinir_model is not None:
    return _swinir_model

  model = SwinIR(
      upscale=1,
      in_chans=1,
      img_size=128,
      window_size=8,
      img_range=1.0,
      depths=[6, 6, 6, 6, 6, 6],
      embed_dim=180,
      num_heads=[6, 6, 6, 6, 6, 6],
      mlp_ratio=2,
      upsampler="",
      resi_connection="1conv",
  )

  pretrained = torch.load(MODEL_PATH, map_location="cpu")
  param_key = "params" if "params" in pretrained else None
  model.load_state_dict(
      pretrained[param_key] if param_key else pretrained, strict=True
  )
  model.eval()
  model = model.to(DEVICE)

  _swinir_model = model
  return _swinir_model


def denoise_mri(img_bgr: np.ndarray, max_size: int = 256) -> np.ndarray:
  """
  Nhận ảnh MRI (BGR/Grayscale), khử nhiễu bằng SwinIR (FP32) và trả về ảnh BGR.
  Không dùng autocast (FP16) để tránh tràn số NaN gây ảnh đen trên GTX 1650 Ti.
  """
  model = load_swinir()

  if len(img_bgr.shape) == 3:
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
  else:
    gray = img_bgr.copy()

  orig_h, orig_w = gray.shape

  scale = 1.0
  if max(orig_h, orig_w) > max_size:
    scale = max_size / float(max(orig_h, orig_w))
    new_w = int(orig_w * scale)
    new_h = int(orig_h * scale)
    gray_small = cv2.resize(
        gray, (new_w, new_h), interpolation=cv2.INTER_AREA
    )
  else:
    gray_small = gray

  h, w = gray_small.shape
  window_size = 8
  pad_h = (window_size - h % window_size) % window_size
  pad_w = (window_size - w % window_size) % window_size
  gray_pad = cv2.copyMakeBorder(
      gray_small, 0, pad_h, 0, pad_w, cv2.BORDER_REFLECT
  )

  tensor = (
      torch.from_numpy(gray_pad.astype(np.float32) / 255.0)
      .unsqueeze(0)
      .unsqueeze(0)
      .to(DEVICE)
  )

  # Chạy thẳng FP32, không dùng autocast để tránh NaN
  with torch.no_grad():
    output = model(tensor)

  # Đảm bảo an toàn tuyệt đối: loại bỏ NaN/Inf và giới hạn [0, 1]
  out_np = output.squeeze().float().cpu().numpy()
  out_np = np.nan_to_num(out_np, nan=0.0, posinf=1.0, neginf=0.0)
  out_np = np.clip(out_np, 0.0, 1.0)
  out_np = (out_np * 255.0).round().astype(np.uint8)
  out_np = out_np[:h, :w]

  if scale != 1.0:
    out_np = cv2.resize(
        out_np, (orig_w, orig_h), interpolation=cv2.INTER_CUBIC
    )

  if DEVICE.type == "cuda":
    torch.cuda.empty_cache()

  return cv2.cvtColor(out_np, cv2.COLOR_GRAY2BGR)