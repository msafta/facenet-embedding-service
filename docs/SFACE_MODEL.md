# SFace v1 model and preprocessing contract

The enrollment engine is `sface` with `modelVersion=1` and `embeddingDim=128`. The prototype informed the choice of detector and thresholds. This document defines the service preprocessing for Android parity testing.

## Model manifest

| Role | OpenCV Zoo file | SHA-256 | Bundled terms |
| --- | --- | --- | --- |
| Detection and five landmarks | `face_detection_yunet_2023mar.onnx` | `8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4` | [YuNet MIT license](../models/sface/LICENSE-YUNET) |
| Embedding | `face_recognition_sface_2021dec.onnx` | `0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79` | [SFace Apache 2.0 license](../models/sface/LICENSE-SFACE) |

Sources are the OpenCV Zoo [YuNet directory](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet) and [SFace directory](https://github.com/opencv/opencv_zoo/tree/main/models/face_recognition_sface). Verify the file bytes against the table. The service loads from `models/sface` by default, with `SFACE_ROOT` as an override. The Dockerfile copies the models directory. Hydrate the ONNX files with Git LFS before building from a checkout.

## Image and feature pipeline

1. Apply EXIF orientation to the decoded photo and convert to 8-bit RGB. Convert RGB to BGR for OpenCV. For camera frames, apply the camera rotation and supply equivalent upright 8-bit BGR pixels.
2. Resize to exactly 320×320 with OpenCV `INTER_LINEAR`. The resize stretches to a square and uses the full frame. Run `FaceDetectorYN` with input size 320×320, score threshold 0.85, NMS threshold 0.30 and top-K 5000. Require exactly one detection.
3. Scale YuNet's x coordinates and box width by oriented width / 320. Scale y coordinates and box height by oriented height / 320. Preserve the float landmark values and the YuNet row ordering. The row contains x, y, width, height, then right eye, left eye, nose, right mouth corner, left mouth corner as x/y pairs, then confidence.
4. For the size check and API metadata, floor the left and top edges, ceil the right and bottom edges, and clip to the oriented image. Require both clipped dimensions to be at least `MIN_FACE_SIZE` pixels (default 40). Return the clipped box in oriented-image pixels and `detector=yunet`.
5. Pass the original upright BGR image and the scaled detection row to `FaceRecognizerSF.alignCrop`. Pass the aligned crop directly to `FaceRecognizerSF.feature`. OpenCV handles its alignment and model input preprocessing. Flatten the result to 128 values and divide by its L2 norm. Reject zero or non-finite results.

Python service dependency is `opencv-python-headless==4.10.0.84`. The referenced Android prototype declares OpenCV 4.14.0 and uses a dynamic detector input on live frames. For parity tests, replicate the service path above with the same image bytes before validating live camera behavior. Compare same-image vectors by cosine and investigate differences in decoding, detector coordinates and alignment. Treat asset or preprocessing changes that affect embeddings as compatibility changes and validate them across consumers before rollout.

