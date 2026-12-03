# Preprocess / postprocess (embedding service)

## Engine: `mobilefacenet` (default)

Must match Android `FaceEmbedder` / `FaceDetector` and the conversion release.

### Pipeline

1. Decode image bytes (JPEG/PNG) with **EXIF orientation** applied (`Pillow` `ImageOps.exif_transpose`).
2. Face detect (MediaPipe Face Detection, `model_selection=1`) — single face only.
3. Clamp box; reject if width or height < **40** px (`FACE_TOO_SMALL`).
4. Expand box by **margin 0.25** on each side (same as Android `expandBox`), clamp to image.
5. Crop → resize **112 × 112** RGB (`PIL` `BILINEAR`).
6. Normalize: `(pixel - 127.5) / 128.0` → ≈ `[-1, 1]`, layout **NHWC** `[1,112,112,3]` float32.
7. TFLite `mobilefacenet.tflite` → **192-D** float.
8. **L2-normalize** before JSON.

### Detector difference vs Android

| Side | Detector |
|------|----------|
| Android | ML Kit Face Detection |
| This service (MFNet) | MediaPipe Face Detection |

Crop **margin policy is identical** (25%). For maximum parity, call with `detectFace=false` and send an already-cropped face.

### `detectFace=false` (MFNet)

Treats the whole image as the face crop (skip MediaPipe).

---

## Engine: `insightface` (`buffalo_s`)

Uses the **locked** pack under `models/buffalo_s` (no auto-download).

### Pipeline (`detectFace=true`)

1. Decode + EXIF (same as above).
2. InsightFace `FaceAnalysis` — SCRFD detection + landmark alignment from the pack.
3. Single face only; reject `NO_FACE` / `MULTIPLE_FACES` / `FACE_TOO_SMALL`.
4. Recognition embedding from pack (`w600k_mbf.onnx`) → **~512-D**.
5. **L2-normalize** before JSON (idempotent if pack already normalized).

**Do not** feed MediaPipe crops into InsightFace — pack detect/align is required for phone↔server parity when Android uses the same InsightFace path.

### `detectFace=false` (InsightFace)

Treats the whole image as an aligned face crop: resize **112×112** BGR → recognition ONNX only (parity / pre-crop experiments).

### License

Pretrained `buffalo_*` weights: research / evaluation terms per InsightFace README; commercial use requires a license. See `NOTICE`.
