---
title: Backend Embedding Service Plan (MobileFaceNet)
version: 1.1
status: Ready for execution
related:
  - 10-model-alternatives.md
  - 11-mobilefacenet-tflite-conversion-plan.md
  - ../02 backend/01-backend-requirements.md
  - ../MOBILE_API_DOCS.md
  - ../Tech stack.md
hosting: Hetzner Cloud Linux (CPU VPS)
consumer:
  - AsphaltOS main website (enrollment photos → embeddings)
  - AsphaltOS Mobile API (stores/distributes FaceEmbeddingDto via bootstrap/sync)
  - Android Pontaj (offline cosine match against synced vectors)
---

# Purpose

Standalone plan for a **backend embedding service** that:

1. Receives employee face **images** from the main AsphaltOS website (or internal callers).
2. Runs the **same locked MobileFaceNet TFLite** used by the Android app.
3. Returns **embedding vectors** the main backend can persist and later ship to phones via `bootstrap` / `sync`.
4. Is deployed on a **Hetzner Linux** server (Docker Compose), reachable by the website over a private/trusted path.

Recognition stays **on-device**. This service does **not** match faces or decide identity — it only **enrolls** (image → vector).

Use this document to start a **new Cursor project** (or a service folder in the backend monorepo).

---

# Goal

| Deliverable | Requirement |
|-------------|-------------|
| HTTP service | Accept image(s) → return embedding(s) |
| Model | Exact `mobilefacenet.tflite` bytes used on Android (same SHA-256) |
| Vector | ~192-D `float` list, L2-normalized (or document if raw + normalize on both sides — **prefer L2 here and on phone**) |
| Preprocess | Face crop → 112×112 RGB → `(pixel - 127.5) / 128.0` |
| Contract | Stable JSON API the website can call during employee photo save/update |
| Ops | Model version id, health check, structured errors, auth between website ↔ service |
| Hosting | **Hetzner Cloud Linux** VPS; Docker Compose deploy; CPU-only (no GPU required) |

**Out of scope for v1 of this service:** attendance, GPS, JWT for mobile users, 1:N search, InsightFace.

---

# System context

```text
┌─────────────────────┐     image (multipart / URL)     ┌──────────────────────────┐
│  AsphaltOS Website  │ ─────────────────────────────► │  Embedding Service       │
│  (employee photo)   │ ◄───────────────────────────── │  detect → crop → TFLite  │
└─────────────────────┘     { vector, version, ... }   └──────────────────────────┘
            │                                                    │
            │ persist employeeId + vector + modelVersion         │ same .tflite
            ▼                                                    ▼
┌─────────────────────┐                              ┌──────────────────────────┐
│  Main API / DB      │  bootstrap/sync embeddings   │  Android assets          │
│  FaceEmbeddingDto   │ ───────────────────────────► │  FaceEmbedder + index    │
└─────────────────────┘                              └──────────────────────────┘
```

**Ownership split (existing architecture):**

| Component | Owns |
|-----------|------|
| Website | Capture/upload enrollment photo, call embedding service, show UX errors |
| Embedding service | Detect/crop (or accept crop), MobileFaceNet inference, return vector |
| Main API / DB | Store `employeeId`, `version`, `vector`; serve in mobile bootstrap/sync |
| Android | Live detect → embed → cosine vs synced vectors |
| Hetzner Linux host | Runs the embedding service (Docker); firewall + auth |

---

# Hosting target (Hetzner)

| Item | Recommendation |
|------|----------------|
| Provider | [Hetzner Cloud](https://www.hetzner.com/cloud) |
| OS | Ubuntu 24.04 LTS (or 22.04) x86_64 |
| Size (start) | **CX22** / **CPX21** class (~2–3 vCPU, 4 GB RAM) — enough for TFLite + MediaPipe enrollment |
| Disk | 40 GB+ SSD |
| GPU | **Not required** for enrollment volume |
| Region | Same / nearest to the website/API host to cut latency |
| Process model | **Docker Compose** (restart policy `unless-stopped`) |
| Exposure | Prefer **not** public: bind `127.0.0.1` + reverse proxy, or Hetzner **private network** / firewall allowlist to website/API IPs only |

If the website already runs on another Hetzner box, put both on the same **private network** and call `http://10.x.x.x:8080` (or via internal hostname). If they share one VPS, run Compose on localhost and proxy from the existing web stack.

---

# Locked model contract (must match Android)

Source of truth: the conversion release artifact (see [11-mobilefacenet-tflite-conversion-plan.md](11-mobilefacenet-tflite-conversion-plan.md)).

| Item | Value |
|------|--------|
| File | `mobilefacenet.tflite` |
| SHA-256 | Copy from conversion `*.sha256` into service config / NOTICE |
| Input | `1 × 112 × 112 × 3` float32, NHWC |
| Normalize | `(x - 127.5) / 128.0` per RGB channel |
| Output | ~192-D float |
| Postprocess | **L2-normalize** before returning (Android `FaceEmbedder` also L2-normalizes; doing it here keeps stored vectors phone-ready) |
| License | Apache-2.0 attribution for sirius-ai / conversion NOTICE |

Ship the model as a **versioned asset** inside the service image/volume, e.g. `models/mobilefacenet-v1.tflite`. Bump `embeddingModelVersion` (integer) whenever the file changes; force full re-enroll of all employees.

---

# Recommended API (embedding service)

Internal service — **not** the public mobile API. Protect with network policy + shared secret / mTLS / service JWT.

## `GET /health`

```json
{ "ok": true, "modelVersion": 1, "modelSha256": "8005cc62…", "embeddingDim": 192 }
```

## `POST /v1/embeddings`

Generate embedding from one image.

**Request:** `multipart/form-data`

| Field | Type | Notes |
|-------|------|--------|
| `image` | file | JPEG/PNG; employee enrollment photo |
| `employeeId` | string (optional) | Echoed in response for caller convenience |
| `detectFace` | bool (default `true`) | If `false`, treat image as already a tight face crop |

**Success `200`:**

```json
{
  "success": true,
  "data": {
    "employeeId": "uuid-or-null",
    "modelVersion": 1,
    "embeddingDim": 192,
    "vector": [0.012, -0.034, "...192 floats..."],
    "face": {
      "boundingBox": { "x": 120, "y": 80, "width": 200, "height": 240 },
      "detector": "mediapipe|opencv|retinaface|…"
    }
  }
}
```

**Errors:**

| HTTP | Code | When |
|------|------|------|
| 400 | `NO_FACE` | No face detected |
| 400 | `MULTIPLE_FACES` | More than one face (reject; ask for clearer photo) |
| 400 | `INVALID_IMAGE` | Unreadable / unsupported format |
| 422 | `FACE_TOO_SMALL` | Face box below min size |
| 503 | `MODEL_UNAVAILABLE` | TFLite failed to load |

Align messaging with Android enroll test: single clear frontal face.

## `POST /v1/embeddings:batch` (optional v1.1)

Same as above for N images (website bulk re-enroll after model bump). Cap concurrency (e.g. 4) to avoid CPU spikes.

---

# Mapping to mobile `FaceEmbeddingDto`

Main API stores what the service returns and exposes to phones (unchanged schema):

```json
{
  "employeeId": "uuid",
  "version": 1,
  "vector": [ /* 192 floats */ ]
}
```

| Field | Source |
|-------|--------|
| `employeeId` | Website / HR record |
| `version` | Service `modelVersion` (or dedicated embedding schema version) |
| `vector` | Service `data.vector` |

After model change: increment `version`, regenerate all rows, phones replace index on next sync/bootstrap.

### `recognitionThreshold`

Do **not** ship `0.85` for this MobileFaceNet. On-device same-person live scores are typically ~**0.20–0.35**. Set mobile config near **0.22–0.28** after validation on real enroll + site photos; adjust from data, not from InsightFace defaults.

---

# Pipeline (server)

```text
Image bytes
    │
    ▼
Decode (apply EXIF orientation — same gallery bug as Android)
    │
    ▼
Face detection (single face) ──► crop + optional margin
    │
    ▼
Resize 112×112 RGB
    │
    ▼
Normalize (x - 127.5) / 128
    │
    ▼
TFLite Interpreter (mobilefacenet.tflite)
    │
    ▼
L2-normalize → float[192]
    │
    ▼
JSON response
```

### Face detection choice (important)

Android uses **ML Kit** then MobileFaceNet. Server cannot use ML Kit easily. Pick **one** detector and keep crop policy stable:

| Option | Pros | Cons |
|--------|------|------|
| **MediaPipe Face Detection** | Good enough, easy Python | Crop differs slightly from ML Kit |
| **OpenCV / YuNet** | Lightweight | Tune carefully |
| **RetinaFace / SCRFD (ONNX)** | Strong | Heavier ops/licensing review |
| **Website sends pre-cropped face** | Max control | UX + crop quality on web |

**v1 recommendation:** MediaPipe (or OpenCV) on the service + generous square crop around the face (e.g. expand box ~20–30%), then resize 112×112. Document crop margin in `PREPROCESS.md`.

Validate parity: take one photo → Android local enroll vector vs service vector → cosine should be **high** (target ≥ **0.90** on the same image bytes after identical orientation/crop if possible; expect lower if detectors differ — then tighten crop rules).

### Runtime

| Choice | Notes |
|--------|--------|
| **Python + `ai_edge_litert` / `tflite-runtime`** | Matches Android TFLite graph; preferred |
| Node TFLite | Possible but weaker ecosystem for face detect |
| GPU | Not required for enrollment volume |

Suggested stack for a small service: **FastAPI** (or Nest if team is Node-only) + **tflite-runtime** + **Pillow** + **MediaPipe**.

---

# Suggested project layout

```text
asphaltos-embedding-service/
├── PLAN.md                 # this plan
├── README.md
├── NOTICE                  # model attribution + SHA-256
├── models/
│   └── mobilefacenet.tflite
│   └── mobilefacenet.tflite.sha256
├── app/
│   ├── main.py             # HTTP routes
│   ├── embedder.py         # TFLite + preprocess
│   ├── detector.py         # single-face detect + crop
│   ├── config.py           # model path, version, secrets
│   └── schemas.py
├── tests/
│   ├── fixtures/face.jpg
│   ├── test_self_embed.py  # same image twice → cosine ≈ 1
│   └── test_api.py
├── Dockerfile
├── docker-compose.yml
├── .env.example
└── deploy/
    └── hetzner.md            # or keep deploy steps in README / this PLAN
```

---

# Security & privacy

- Service is **internal**; do not expose to the public internet without auth.
- Website → service: shared secret header **and** Hetzner firewall / private network allowlist.
- Do **not** log raw images or full vectors in production logs.
- Retention: prefer **stateless** service (no disk store of photos); website/API owns photo storage (e.g. Supabase Storage).
- GDPR/labor context: enrollment photos are biometric-adjacent — keep existing AsphaltOS retention/consent rules on the main app; service only processes in memory.
- On Hetzner: disable password SSH (keys only), keep `ufw` / Cloud Firewall tight, never publish port `8080` to `0.0.0.0/0` unless behind auth + TLS intentionally.

---

# Deploy on Hetzner Linux

Target layout on the server:

```text
/opt/asphaltos-embedding/
├── docker-compose.yml
├── .env                      # secrets — mode 600, not in git
├── models/
│   ├── mobilefacenet.tflite
│   └── mobilefacenet.tflite.sha256
└── (optional) Caddyfile / nginx snippet
```

## 1. Provision the server

1. Create a Hetzner Cloud **Ubuntu** VPS (see sizing above).
2. Add an SSH key; note the public IPv4 (and private IP if using a Hetzner network).
3. In **Hetzner Cloud Firewall** (or `ufw` on the box):
   - Allow **22/tcp** from admin IPs only.
   - Allow **80/443** only if this host terminates TLS for the service (or skip if private-network only).
   - Allow the embedding port (e.g. **8080/tcp**) **only** from the website/API server IP(s) or private network — not the whole internet.
4. SSH in as a sudo user (not root for day-to-day ops).

## 2. Install Docker (once)

```bash
# Ubuntu — official Docker convenience script or apt repo; example:
sudo apt update
sudo apt install -y ca-certificates curl git
curl -fsSL https://get.docker.com | sudo sh
sudo usermod -aG docker "$USER"
# log out/in so docker group applies
docker --version
docker compose version
```

## 3. Place the app and model

```bash
sudo mkdir -p /opt/asphaltos-embedding/models
sudo chown -R "$USER:$USER" /opt/asphaltos-embedding
cd /opt/asphaltos-embedding

# Clone or rsync the service repo here, then:
# - copy locked mobilefacenet.tflite + .sha256 into ./models/
# - copy docker-compose.yml and .env.example → .env
```

Verify model hash before first start:

```bash
sha256sum -c models/mobilefacenet.tflite.sha256
# must match Android app/src/main/assets/mobilefacenet.tflite
```

## 4. Configure environment

`.env` example (adjust names to match the service):

```bash
EMBEDDING_MODEL_PATH=/models/mobilefacenet.tflite
EMBEDDING_MODEL_VERSION=1
EMBEDDING_AUTH_TOKEN=<long-random-secret>
HOST=0.0.0.0
PORT=8080
# Optional: LOG_LEVEL=info
```

```bash
chmod 600 .env
```

`docker-compose.yml` sketch:

```yaml
services:
  embedding:
    build: .
    restart: unless-stopped
    env_file: .env
    ports:
      # Prefer localhost-only when a reverse proxy sits on the same host:
      - "127.0.0.1:8080:8080"
      # Or, for private-network callers only, bind the private interface / rely on Cloud Firewall.
    volumes:
      - ./models:/models:ro
    healthcheck:
      test: ["CMD", "curl", "-f", "http://127.0.0.1:8080/health"]
      interval: 30s
      timeout: 5s
      retries: 3
      start_period: 40s
    deploy:
      resources:
        limits:
          cpus: "2.0"
          memory: 2G
```

Website calls with header, e.g. `Authorization: Bearer <EMBEDDING_AUTH_TOKEN>` (or `X-Embedding-Token`).

## 5. Build and start

```bash
cd /opt/asphaltos-embedding
docker compose build
docker compose up -d
docker compose ps
curl -sS http://127.0.0.1:8080/health
```

Expected health JSON includes `ok`, `modelVersion`, `modelSha256`, `embeddingDim`.

Smoke test from an allowed host:

```bash
curl -sS -X POST "http://<embedding-host>:8080/v1/embeddings" \
  -H "Authorization: Bearer $EMBEDDING_AUTH_TOKEN" \
  -F "image=@./fixtures/face.jpg" \
  -F "employeeId=test-employee"
```

## 6. TLS / reverse proxy (if reachable by hostname)

Prefer **Caddy** or **nginx** on the same Hetzner box when the website calls a public hostname:

- Terminate HTTPS on 443.
- Proxy to `http://127.0.0.1:8080`.
- Keep Compose bound to `127.0.0.1:8080` only.
- Still require the shared secret (TLS alone is not enough).

Private-network-only setups can skip public TLS and use HTTP on the VPC.

## 7. Updates (new code or new model)

```bash
cd /opt/asphaltos-embedding
git pull   # or rsync release
# if model changed: replace models/mobilefacenet.tflite, update SHA file + EMBEDDING_MODEL_VERSION
sha256sum -c models/mobilefacenet.tflite.sha256
docker compose build
docker compose up -d
curl -sS http://127.0.0.1:8080/health
docker compose logs --tail=100 embedding
```

After a model version bump: run the website/API **batch re-enroll** for all employees before relying on mobile match.

## 8. Ops checklist on Hetzner

| Task | Command / action |
|------|------------------|
| Status | `docker compose ps` |
| Logs | `docker compose logs -f --tail=200 embedding` |
| Restart | `docker compose restart embedding` |
| Stop | `docker compose down` |
| Disk | `df -h` — keep headroom for image layers |
| Backups | Model + `.env` + compose file; no photo DB on this service |
| Unattended upgrades | Enable Ubuntu security updates; reboot window as needed |

## 9. Website configuration

Point the main site/API at the Hetzner service:

```text
EMBEDDING_SERVICE_URL=https://embed.internal.example.com
# or http://10.x.x.x:8080 on Hetzner private network
EMBEDDING_SERVICE_TOKEN=<same as EMBEDDING_AUTH_TOKEN>
```

---

# Website integration steps

1. On employee photo upload/save (create or replace enrollment image):
   - `POST /v1/embeddings` with the image.
2. On success:
   - Save photo to storage.
   - Upsert embedding row (`employeeId`, `version`, `vector`).
3. On `NO_FACE` / `MULTIPLE_FACES`:
   - Block save or mark “enrollment incomplete”; show clear UI.
4. On model version bump:
   - Batch job: all employees with photos → re-call service → rewrite vectors.

Mobile phones pick up new vectors on next **bootstrap** / **sync** (no app store release required if only vectors/threshold change).

---

# Execution phases

## Phase 0 — Bootstrap

- [ ] New repo/service from this plan.
- [ ] Copy locked `mobilefacenet.tflite` + SHA-256 + NOTICE.
- [ ] Pin Python + `tflite-runtime` (or LiteRT) versions.
- [ ] Config: `EMBEDDING_MODEL_VERSION=1`, model path, auth secret.

## Phase 1 — Core embedder

- [ ] Load TFLite; assert input `[1,112,112,3]`, output dim ~192.
- [ ] Preprocess helper matching Android.
- [ ] L2-normalize output.
- [ ] Unit test: same crop twice → cosine ≥ 0.99.

## Phase 2 — Detector + API

- [ ] EXIF-aware decode.
- [ ] Single-face detect + crop with documented margin.
- [ ] `POST /v1/embeddings` + `GET /health`.
- [ ] Error codes as above.
- [ ] Auth middleware (shared secret).

## Phase 3 — Parity with Android

- [ ] Same still image through service and through Android self-check / enroll.
- [ ] Record cosine between the two vectors; tune crop until acceptable.
- [ ] Document results in `VERIFY.md`.

## Phase 4 — Wire main website + mobile API

- [ ] Website calls service on photo save.
- [ ] Persist `FaceEmbeddingDto` fields in DB.
- [ ] Ensure bootstrap/sync return non-empty `embeddings` for enrolled staff.
- [ ] Set `recognitionThreshold` from validation (start ~0.25, measure).
- [ ] Re-enroll all employees once before production cutover.

## Phase 5 — Ops (Hetzner)

- [ ] Dockerfile, healthcheck, CPU/memory limits.
- [ ] Deploy to Hetzner Ubuntu per **Deploy on Hetzner Linux** above.
- [ ] Cloud Firewall / `ufw` allowlist; Compose not open to the world.
- [ ] `.env` with auth token; website configured with URL + token.
- [ ] Metrics: latency, NO_FACE rate, model version.
- [ ] Runbook: model bump + batch re-enroll + `docker compose` update.

---

# Acceptance criteria

1. Service returns 192-D L2-normalized vectors from enrollment images.
2. Model SHA-256 matches Android `assets/mobilefacenet.tflite`.
3. Same image embedded twice in the service → cosine ≈ 1.0.
4. Android live match works against DB vectors produced by this service (after sync), with a tuned threshold ≪ 0.85.
5. Website can enroll/replace a photo and store the returned vector without manual steps.
6. Model bump path exists (version++ + batch re-enroll).
7. No images/vectors in routine logs; service authenticated.
8. Service is running on **Hetzner Linux** via Docker Compose; `/health` OK; port not publicly exposed without auth + firewall.

---

# Performance notes

| Concern | Guidance |
|---------|----------|
| Service latency | Target &lt; 500 ms/image CPU; enrollment is rare vs live scan |
| Phone 1:N match | Unaffected by this service; still O(N×192), fine for ~100–150 employees |
| Batch re-enroll | Throttle; overnight job OK |

---

# Agent / Cursor instructions

When executing this plan:

1. Build the **embedding microservice** first; do not rewrite the whole AsphaltOS API unless asked.
2. Use the **locked TFLite** from the conversion project — do not download a random MobileFaceNet.
3. Match Android preprocess; document any detector/crop difference.
4. Prefer FastAPI + tflite-runtime + MediaPipe unless the team standard is otherwise.
5. Provide OpenAPI/Swagger and a sample `curl` in README.
6. Include `Dockerfile`, `docker-compose.yml`, `.env.example`, and Hetzner deploy steps (this PLAN section).
7. After Phase 3, print: model SHA-256, dim, self-cosine, Android-vs-server cosine on a fixture.

Suggested first prompt:

> Execute `PLAN.md` (Backend Embedding Service). Create a FastAPI service that loads our locked `mobilefacenet.tflite`, accepts multipart images on `POST /v1/embeddings`, detects a single face, returns a 192-D L2-normalized vector + modelVersion. Include health endpoint, EXIF-aware decode, tests, Dockerfile, docker-compose.yml, and VERIFY notes for Android parity. Target deploy is a Hetzner Ubuntu VPS with Docker Compose — follow the “Deploy on Hetzner Linux” section.

---

# References

- [11-mobilefacenet-tflite-conversion-plan.md](11-mobilefacenet-tflite-conversion-plan.md)
- [10-model-alternatives.md](10-model-alternatives.md)
- [Tech stack.md](../Tech%20stack.md) — backend embedding = same MobileFaceNet as Android
- [01-backend-requirements.md](../02%20backend/01-backend-requirements.md) — backend owns enrollment
- [03-api-models.md](../02%20backend/03-api-models.md) — `FaceEmbeddingDto`
- [MOBILE_API_DOCS.md](../MOBILE_API_DOCS.md) — bootstrap/sync `embeddings`, `recognitionThreshold`
- Android: `FaceEmbedder.kt` — 112, `(x-127.5)/128`, L2
- [Hetzner Cloud](https://www.hetzner.com/cloud) — hosting target
