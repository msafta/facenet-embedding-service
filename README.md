# AsphaltOS Face Embedding Service

Internal FastAPI service: enrollment photo → **192-D L2-normalized** MobileFaceNet embedding.

Uses the **locked** `mobilefacenet.tflite` (same SHA-256 as Android Pontaj assets). Recognition stays on-device; this service only **enrolls**.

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

```json
{ "ok": true, "modelVersion": 1, "modelSha256": "8005cc62…", "embeddingDim": 192 }
```

No auth required.

### `POST /v1/embeddings`

`multipart/form-data` + `Authorization: Bearer <EMBEDDING_AUTH_TOKEN>` (or `X-Embedding-Token`).

| Field | Notes |
|-------|--------|
| `image` | JPEG/PNG |
| `employeeId` | optional echo |
| `detectFace` | default `true`; `false` = treat image as face crop |

```bash
curl -sS -X POST "http://127.0.0.1:8080/v1/embeddings" \
  -H "Authorization: Bearer $EMBEDDING_AUTH_TOKEN" \
  -F "image=@photo.jpg" \
  -F "employeeId=uuid" \
  -F "detectFace=true"
```

**Errors:** `400` `NO_FACE` / `MULTIPLE_FACES` / `INVALID_IMAGE`; `422` `FACE_TOO_SMALL`; `503` `MODEL_UNAVAILABLE`; `401` unauthorized.

## Model

| Item | Value |
|------|--------|
| Path | `models/mobilefacenet.tflite` |
| SHA-256 | `8005cc62938e041dc2dc2e766e594ca3ce844fca4f4907bc996ad9177015a143` |
| Version env | `EMBEDDING_MODEL_VERSION` (bump on model file change + re-enroll all) |

See `NOTICE`, `PREPROCESS.md`, `VERIFY.md`.

## Tests

```bash
pytest -q
```

## Deploy

Hetzner runbook: **[deploy/DEPLOY_HETZNER.md](deploy/DEPLOY_HETZNER.md)** (short summary: `deploy/hetzner.md`).

Do **not** publish port 8080 to the public internet without auth + firewall.
