# AsphaltOS Face Embedding Service

Internal FastAPI service: enrollment photo → **embedding vector** (L2-normalized).

**Enrollment engines**

| `engine` | Model | Dim | Default |
|----------|--------|-----|---------|
| `mobilefacenet` | Locked `mobilefacenet.tflite` | 192 | **yes** |
| `insightface` | Locked `models/buffalo_s` (`w600k_mbf.onnx`) | 512 | no |
| `sface` | OpenCV YuNet and SFace | 128 | no |

Recognition stays on-device; this service only **enrolls**.

## Quick start (local)

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # set EMBEDDING_AUTH_TOKEN

uvicorn app.main:app --host 0.0.0.0 --port 8080
```

OpenAPI: [http://127.0.0.1:8080/docs](http://127.0.0.1:8080/docs)

## Docker

```bash
cp .env.example .env
# edit EMBEDDING_AUTH_TOKEN
docker compose up -d --build
curl -sS http://127.0.0.1:8080/health
```

## API

### `GET /health`

Legacy top-level fields describe the **default** engine. Per-engine status is under `engines`.

```json
{
  "ok": true,
  "modelVersion": 1,
  "modelSha256": "8005cc62…",
  "embeddingDim": 192,
  "defaultEngine": "mobilefacenet",
  "engines": {
    "mobilefacenet": { "ok": true, "embeddingDim": 192, "modelVersion": 1, "modelSha256": "8005…" },
    "insightface": { "ok": true, "embeddingDim": 512, "modelVersion": 2, "modelSha256": "9cc6…" },
    "sface": { "ok": true, "embeddingDim": 128, "modelVersion": 1, "modelSha256": "0ba9…" }
  }
}
```

No auth required.

### `POST /v1/embeddings`

`multipart/form-data` + `Authorization: Bearer <EMBEDDING_AUTH_TOKEN>` (or `X-Embedding-Token`).

| Field | Notes |
|-------|--------|
| `image` | JPEG/PNG |
| `employeeId` | optional echo |
| `detectFace` | default `true`; SFace requires `true`; other engines accept pre-cropped input with `false` |
| `engine` | `mobilefacenet` (default) \| `insightface` \| `sface` |

```bash
# Default = MobileFaceNet 192-D
curl -sS -X POST "http://127.0.0.1:8080/v1/embeddings" \
  -H "Authorization: Bearer $EMBEDDING_AUTH_TOKEN" \
  -F "image=@photo.jpg" \
  -F "employeeId=uuid" \
  -F "detectFace=true"

# InsightFace buffalo_s ~512-D
curl -sS -X POST "http://127.0.0.1:8080/v1/embeddings" \
  -H "Authorization: Bearer $EMBEDDING_AUTH_TOKEN" \
  -F "image=@photo.jpg" \
  -F "engine=insightface" \
  -F "detectFace=true"
```

**Errors:** `400` `NO_FACE` / `MULTIPLE_FACES` / `INVALID_IMAGE` / `INVALID_ENGINE` / `INVALID_REQUEST` (SFace with detection disabled); `422` `FACE_TOO_SMALL`; `503` `MODEL_UNAVAILABLE`; `401` unauthorized.

## Models

| Engine | Path | SHA-256 (recognition) | Version env |
|--------|------|------------------------|-------------|
| MobileFaceNet | `models/mobilefacenet.tflite` | `8005cc62938e041dc2dc2e766e594ca3ce844fca4f4907bc996ad9177015a143` | `EMBEDDING_MODEL_VERSION` |
| InsightFace | `models/buffalo_s/*.onnx` | `w600k_mbf.onnx` → `9cc6e4a7…` (see `SHA256SUMS.txt`) | `INSIGHTFACE_MODEL_VERSION` (default 2) |

Env: `DEFAULT_ENGINE=mobilefacenet`, `INSIGHTFACE_ROOT=/app/models/buffalo_s` (Docker).

See `NOTICE`, `PREPROCESS.md`, `VERIFY.md`, and the [SFace model and preprocessing contract](docs/SFACE_MODEL.md). The [Lovable handoff](docs/LOVABLE_SFACE_HANDOFF.md) covers SFace enrollment and backfill.

## Tests

```bash
pytest -q
```

InsightFace tests skip if the pack or ONNX Runtime stack is unavailable.

## Deploy

Hetzner runbook: **[deploy/DEPLOY_HETZNER.md](deploy/DEPLOY_HETZNER.md)** (short summary: `deploy/hetzner.md`).

For a local Docker validation:

1. Hydrate Git LFS assets and verify the checksums in `models/buffalo_s` and `models/sface`.
2. Add to `.env` if missing: `DEFAULT_ENGINE=mobilefacenet`, `INSIGHTFACE_ROOT=/app/models/buffalo_s`.
3. `docker compose build && docker compose up -d`
4. Check `/health` for each engine and smoke-test each enrollment path.

Do **not** publish port 8080 to the public internet without auth + firewall.
