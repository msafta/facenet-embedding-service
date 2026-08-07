# Preprocess / postprocess (embedding service)

Must match Android `FaceEmbedder` / `FaceDetector` and the conversion release
[`PREPROCESS.md`](../AsphaltOS-app-model-conversion/release/PREPROCESS.md).

## Pipeline

1. Decode image bytes (JPEG/PNG) with **EXIF orientation** applied (`Pillow` `ImageOps.exif_transpose`).
2. Face detect (MediaPipe Face Detection, `model_selection=1`) — single face only.
3. Clamp box; reject if width or height &lt; **40** px (`FACE_TOO_SMALL` / treated as no usable face).
4. Expand box by **margin 0.25** on each side (same as Android `expandBox(..., marginRatio = 0.25f)`), clamp to image.
5. Crop → resize **112 × 112** RGB (`PIL` `BILINEAR`, same as conversion verifier).
6. Normalize: `(pixel - 127.5) / 128.0` → ≈ `[-1, 1]`, layout **NHWC** `[1,112,112,3]` float32.
7. TFLite `mobilefacenet.tflite` → **192-D** float.
8. **L2-normalize** again before JSON (idempotent; model output is already near unit L2).

## Detector difference vs Android

| Side | Detector |
|------|----------|
| Android | ML Kit Face Detection (`PERFORMANCE_MODE_FAST`, `minFaceSize=0.15`) |
| This service | MediaPipe Face Detection (`model_selection=1`, conf 0.5) |

Crop **margin policy is identical** (25%). Box coordinates can still differ slightly between ML Kit and MediaPipe on the same photo. For maximum parity, call with `detectFace=false` and send an already-cropped face that matches the phone crop, or validate cosine on shared fixtures (see `VERIFY.md`).

## `detectFace=false`

Treats the whole image as the face crop (skip MediaPipe). Use for pre-cropped enrollment or parity experiments.
