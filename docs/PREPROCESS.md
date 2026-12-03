# Preprocess / postprocess (embedding service)

See root [`PREPROCESS.md`](../PREPROCESS.md) (canonical copy for Docker image).

Summary:

- **`mobilefacenet`:** MediaPipe + 25% pad + TFLite 192-D, RGB `(x-127.5)/128`.
- **`insightface`:** buffalo_s SCRFD + landmark align + `w600k_mbf` ~512-D (do not reuse MediaPipe crops).
