# VERIFY — Android parity notes

## Locked models

### MobileFaceNet (default engine)

| Item | Value |
|------|--------|
| File | `models/mobilefacenet.tflite` |
| SHA-256 | `8005cc62938e041dc2dc2e766e594ca3ce844fca4f4907bc996ad9177015a143` |
| Dim | **192** |
| Preprocess | RGB 112×112, `(x - 127.5) / 128.0`, NHWC |
| Postprocess | L2-normalize |

```bash
sha256sum -c models/mobilefacenet.tflite.sha256
```

### InsightFace `buffalo_s`

| Item | Value |
|------|--------|
| Dir | `models/buffalo_s/` |
| Recognition | `w600k_mbf.onnx` |
| SHA-256 | `9cc6e4a75f0e2bf0b1aed94578f144d15175f357bdc05e815e5c4a02b319eb4f` |
| Dim | **~512** |
| Detect/align | Pack SCRFD + landmarks (not MediaPipe) |

```bash
cd models/buffalo_s && sha256sum -c SHA256SUMS.txt
```

## Service self-checks (automated)

```bash
pytest -q
```

| Check | Target |
|-------|--------|
| Health default `embeddingDim` | 192 |
| Health `engines.mobilefacenet.ok` | true |
| MFNet same crop ×2 | cosine ≥ **0.99** |
| InsightFace same crop ×2 (`detectFace=false`) | cosine ≥ **0.99** (skip if pack missing) |
| Returned vector L2 | ≈ **1.0** |

## recognitionThreshold

| Engine | Guidance |
|--------|----------|
| MobileFaceNet | Live same-person often ~**0.20–0.35**; do **not** use 0.85 |
| InsightFace | Measure on real enroll+live pairs after Android dual embedder; typically a higher usable band |

## Smoke curl (local / Hetzner)

```bash
export EMBEDDING_AUTH_TOKEN='…'

curl -sS http://127.0.0.1:8080/health | jq .

# MobileFaceNet (default)
curl -sS -X POST "http://127.0.0.1:8080/v1/embeddings" \
  -H "Authorization: Bearer $EMBEDDING_AUTH_TOKEN" \
  -F "image=@./images/your_face.jpg" \
  -F "detectFace=true" | jq '.data|{engine,embeddingDim,modelVersion}'

# InsightFace
curl -sS -X POST "http://127.0.0.1:8080/v1/embeddings" \
  -H "Authorization: Bearer $EMBEDDING_AUTH_TOKEN" \
  -F "image=@./images/your_face.jpg" \
  -F "engine=insightface" \
  -F "detectFace=true" | jq '.data|{engine,embeddingDim,modelVersion}'
```

## Hetzner redeploy checklist

1. `git pull` (+ LFS for ONNX if needed)
2. `.env`: `DEFAULT_ENGINE=mobilefacenet`, `INSIGHTFACE_ROOT=/app/models/buffalo_s`
3. `docker compose build && docker compose up -d`
4. `/health` shows both engines; MFNet `ok` must stay true
5. Website can keep omitting `engine` until Phase 2 (defaults to MobileFaceNet)

## Android vs server (InsightFace)

After Android InsightFace embedder exists: same aligned crop on both sides → cosine ≥ **0.99**. Full-image paths must share the same detect/align policy.
