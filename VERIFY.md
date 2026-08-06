# VERIFY — Android parity notes

## Locked model

| Item | Value |
|------|--------|
| File | `models/mobilefacenet.tflite` |
| SHA-256 | `8005cc62938e041dc2dc2e766e594ca3ce844fca4f4907bc996ad9177015a143` |
| Dim | **192** |
| Preprocess | RGB 112×112, `(x - 127.5) / 128.0`, NHWC |
| Postprocess | L2-normalize (service + Android `FaceEmbedder`) |

Confirm on any host:

```bash
sha256sum -c models/mobilefacenet.tflite.sha256
# must match Android app/src/main/assets/mobilefacenet.tflite
```

## Service self-checks (automated)

```bash
pytest -q
```

Expected:

| Check | Target |
|-------|--------|
| Health `embeddingDim` | 192 |
| Health `modelSha256` | starts with `8005cc62…` |
| Same crop twice (`detectFace=false`) | cosine ≥ **0.99** |
| Returned vector L2 | ≈ **1.0** |

**Recorded 2026-08-06** (Docker `python:3.11` image): `pytest -q` → **10 passed**.

Conversion-project baseline (same TFLite, synthetic crops): same-image cosine **1.0**, dim **192** — see AsphaltOS-app-model-conversion `release/VERIFY.md`.

## Android vs server cosine (manual Phase 3)

Do this once before production enroll:

1. Pick one enrollment still (frontal, single face). Apply the **same** EXIF orientation on both sides.
2. **Phone:** run Settings enroll / self-check so `FaceEmbedder` produces vector **A** from the ML Kit padded crop.
3. **Service:**  
   - Option A — full pipeline: `POST /v1/embeddings` with `detectFace=true` → vector **B**.  
   - Option B — crop parity: export the phone’s padded crop bytes, `detectFace=false` → vector **B′**.
4. Cosine:

```text
cos = dot(A, B)   # both already L2-normalized
```

| Scenario | Expected |
|----------|----------|
| Identical crop bytes (`detectFace=false`) | cosine ≥ **0.99** (same TFLite + preprocess) |
| Full detect+crop (ML Kit vs MediaPipe) | often ≥ **0.90** if faces are clear; lower if boxes diverge — tighten photos or prefer server crop rules documented in `PREPROCESS.md` |

Record results here when measured:

| Date | Fixture | Mode | Cosine | Notes |
|------|---------|------|--------|-------|
| 2026-08-06 | `images/20260806_153728.jpg` | server self (`detectFace=true` ×2) | **1.000** | MediaPipe box `{x:401,y:1300,w:1836,h:1836}`; L2=1.0; vector `images/server_vector.txt`; crop `images/20260806_153728_parity-phone_crop.jpg` |
| 2026-08-06 | `images/20260806_153728.jpg` | Android vs server (`detectFace=true`) | **0.9868** | Confirmed by user — ML Kit crop vs MediaPipe crop; well above ≥0.90 target |
| _optional_ | `images/20260806_153728.jpg` | Android vs server (`detectFace=false` on phone crop) | | Not required given 0.9868 full-pipeline result |

## recognitionThreshold

Do **not** use InsightFace-era **0.85**. On-device same-person live scores for this MobileFaceNet are typically ~**0.20–0.35**. Start mobile config near **0.22–0.28** after measuring real enroll + site pairs; adjust from data.

## Smoke curl

```bash
curl -sS http://127.0.0.1:8080/health

curl -sS -X POST "http://127.0.0.1:8080/v1/embeddings" \
  -H "Authorization: Bearer $EMBEDDING_AUTH_TOKEN" \
  -F "image=@./tests/fixtures/face.jpg" \
  -F "employeeId=test-employee" \
  -F "detectFace=true"
```
