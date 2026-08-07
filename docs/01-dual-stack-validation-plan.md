---
title: InsightFace Dual-Stack Validation Plan
version: 1.0
status: Ready for execution
related:
  - README.md
  - ../05 face-recognition/10-model-alternatives.md
  - ../05 face-recognition/12-backend-embedding-service-plan.md
  - ../MOBILE_API_DOCS.md
  - ../Tech stack.md
defaults:
  pack: buffalo_s
  switch: server-driven recognitionEngine
---

# Purpose

Validate **InsightFace** for AsphaltOS Pontaj by **mirroring** the current MobileFaceNet implementation as a **parallel** path—not a rip-and-replace.

Surfaces in scope:

1. **Android mobile app** (this repo)
2. **Embedding service** (Hetzner; existing MobileFaceNet service)
3. **Main AsphaltOS web app** (enroll + admin config)

A single server-driven setting selects which engine is active so website enroll, stored vectors, and on-device match stay consistent.

---

# Goals

| Goal | Detail |
|------|--------|
| Dual stack | MobileFaceNet remains fully working; InsightFace can be selected for validation |
| Shared switch | `recognitionEngine`: `mobilefacenet` \| `insightface` from mobile configuration / AsphaltOS admin |
| Same product shape | Image → embedding service → DB → bootstrap/sync → phone cosine index |
| Prove 1:N | Show InsightFace false-accept rate is acceptable at ~70 employees vs MobileFaceNet |
| License-safe POC | Document eval-only use of pretrained packs; no production workforce cutover without commercial license |

**Non-goals**

- Removing MobileFaceNet in this phase
- Rewriting attendance, GPS, or the whole mobile API
- InspireFace SDK (future alternative only — see end)
- Shipping InsightFace models to production without license confirmation

---

# Locked defaults

| Item | Value |
|------|--------|
| InsightFace pack | **`buffalo_s`** (lighter; phone-friendly POC) |
| Typical embedding dim | **~512** (vs MobileFaceNet **~192**) |
| Match metric | Cosine similarity on L2-normalized vectors (unchanged) |
| Engine switch | **Server-driven** via configuration / admin |
| MobileFaceNet path | Keep locked TFLite + existing service backend |

---

# License (read first)

From [InsightFace](https://github.com/deepinsight/insightface):

- **Code:** MIT — OK for academic and commercial use.
- **Pretrained models** (`buffalo_*`, auto-downloaded packs): **non-commercial research only** unless a commercial license is obtained.
- Recognition OSS packs: contact [recognition-oss-pack@insightface.ai](mailto:recognition-oss-pack@insightface.ai).
- InspireFace SDK: contact [contact@insightface.ai](mailto:contact@insightface.ai).

AsphaltOS employee attendance is **business/operational** use. For this validation phase:

1. Prefer written OK for evaluation from InsightFace, or restrict usage to a short internal technical spike.
2. Do **not** treat a successful POC as permission to roll out to all workers.
3. If validation succeeds → obtain commercial license → then production cutover.

---

# Architecture (mirror, don’t replace)

```text
┌─────────────────────┐  engine + photo   ┌──────────────────────────────┐
│  AsphaltOS Website  │ ───────────────► │  Embedding Service             │
│  recognitionEngine  │ ◄─────────────── │  mobilefacenet OR insightface  │
└─────────────────────┘  vector+meta     └──────────────────────────────┘
            │ store employeeId, version, engine, vector
            ▼
┌─────────────────────┐  bootstrap/sync   ┌──────────────────────────────┐
│  Main API / DB      │ ───────────────► │  Android Pontaj                │
│  FaceEmbeddingDto   │                  │  pick embedder by engine       │
└─────────────────────┘                  │  filter index by engine/version│
                                         └──────────────────────────────┘
```

```mermaid
flowchart LR
  Web[AsphaltOS_Web] -->|engine_plus_photo| EmbedSvc[Embedding_Service]
  EmbedSvc -->|vector_plus_meta| DB[(DB_embeddings)]
  DB -->|bootstrap_sync| Phone[Android_Pontaj]
  Phone -->|recognitionEngine| EmbedLocal[Active_Embedder]
  EmbedLocal -->|mobilefacenet_or_insightface| Index[EmbeddingIndex]
```

### Critical rule: do not mix engines in one index

MobileFaceNet (192-D) and InsightFace (512-D) vectors are **incompatible**.

When `recognitionEngine` changes:

1. Regenerate (or selectively load) embeddings for that engine only.
2. Phone loads only rows matching the active engine / model version.
3. Prefer storing **both** engine vectors in DB during dual-stack validation (keyed by engine), and filter on sync—or wipe and re-enroll the active engine’s cohort.

---

# Configuration contract

Extend mobile configuration (bootstrap + `GET /configuration` / AsphaltOS `mobile_app_config`) with:

| Field | Type | Values / notes |
|-------|------|----------------|
| `recognitionEngine` | string | `"mobilefacenet"` \| `"insightface"` |
| `recognitionThreshold` | float | Active threshold for the **current** engine (admin updates when switching), **or** use the paired fields below |
| `recognitionThresholdMobileFaceNet` | float (optional) | e.g. ~0.25–0.35 after MFNet tuning |
| `recognitionThresholdInsightFace` | float (optional) | Measure on real data; often higher usable band than MFNet |
| `embeddingModelVersion` | int (optional) | Bump when pack/weights change |

### Embedding DTO (mobile API)

Keep existing shape; extend metadata if the API can add fields:

```json
{
  "employeeId": "uuid",
  "version": 2,
  "vector": [ /* 192 or 512 floats */ ],
  "engine": "insightface"
}
```

| Field | Notes |
|-------|--------|
| `employeeId` | Unchanged |
| `version` | Model / schema version; bump on engine or weight change |
| `vector` | Length must match engine (192 vs ~512) |
| `engine` | **Recommended** for dual-stack filter; if API cannot add it yet, encode engine in `version` ranges (e.g. 1 = MFNet, 2 = InsightFace) and document the mapping |

Android: [`FaceEmbeddingDto`](../../app/src/main/java/ro/asphaltos/mobile/data/dto/SyncDtos.kt) today has `employeeId`, `version`, `vector` only—plan an additive `engine` field (optional with default for backward compatibility) when implementing.

### Embedding service request/response

Same HTTP surface as [12-backend-embedding-service-plan.md](../05%20face-recognition/12-backend-embedding-service-plan.md):

**Request** (`POST /v1/embeddings`): multipart image + optional `employeeId` + **`engine`** (`mobilefacenet` \| `insightface`). If `engine` omitted, use server default from shared config.

**Response `data`:**

```json
{
  "employeeId": "uuid-or-null",
  "engine": "insightface",
  "modelVersion": 2,
  "embeddingDim": 512,
  "vector": [ /* floats */ ],
  "face": { "boundingBox": {}, "detector": "..." }
}
```

---

# Surface impact

## 1. Embedding service

| Area | Work |
|------|------|
| Dual backend | Keep TFLite MobileFaceNet path; add InsightFace `buffalo_s` (Python `insightface` + ONNX Runtime) |
| Detect / align | InsightFace path: use pack detector + **landmark alignment** (not ML Kit). Document crop/align in `PREPROCESS.md` |
| Lock artifacts | Pin pack version, ONNX file hashes, NOTICE (research/eval terms) |
| Deploy | Hetzner Docker; more RAM/CPU than MFNet-only; still CPU enroll-OK |
| Health | Report both engines available + active default + dims |

Parity: same aligned crop embedded on server and phone → cosine ≈ **1.0**. Full-image paths must use the **same** aligner policy (lesson from MFNet MediaPipe vs ML Kit ≈ 0.59).

## 2. AsphaltOS web

| Area | Work |
|------|------|
| Admin setting | Toggle `recognitionEngine` in mobile config |
| Enroll | Call embedding service with active engine; persist `vector` + `version` (+ `engine`) |
| Switch UX | Warn: “Regenerate embeddings for this engine before phones can match” |
| Batch re-enroll | Start with a small cohort, then ~70 employees for false-accept comparison |
| Threshold | Set/store engine-appropriate `recognitionThreshold` (or paired fields) |

## 3. Android app (this repo)

| Area | Work |
|------|------|
| Embedder abstraction | Today: concrete [`FaceEmbedder.kt`](../../app/src/main/java/ro/asphaltos/mobile/core/recognition/FaceEmbedder.kt). Target: interface + `MobileFaceNetEmbedder` + `InsightFaceEmbedder` |
| InsightFace on device | ONNX Runtime Mobile; ship locked recognition ONNX from `buffalo_s` (and any required align/detect pieces—or shared preprocess with server) |
| Detection | MFNet path: keep ML Kit + pad crop. InsightFace path: **same alignment as server** (landmarks); do not reuse mismatched MediaPipe/ML Kit crops across engines |
| Config | Read `recognitionEngine` from [`AppConfiguration`](../../app/src/main/java/ro/asphaltos/mobile/domain/model/AppConfiguration.kt) / DTOs; select embedder at runtime |
| Index / sync | [`EmbeddingIndex`](../../app/src/main/java/ro/asphaltos/mobile/core/recognition/EmbeddingIndex.kt): load only embeddings for active engine/version; reject dim mismatch |
| Threshold | Use active engine threshold from config; Settings override remains for POC |
| Settings UI | Show active engine (read-only if server-driven); parity / self-check engine-aware |
| Follow-up | Top-2 margin (`best − secondBest`) to reduce 1:N false accepts |

Dependencies: add ONNX Runtime Mobile; keep TFLite for MobileFaceNet.

---

# Preprocess contracts (summary)

| | MobileFaceNet | InsightFace `buffalo_s` |
|--|---------------|-------------------------|
| Input size | 112×112 | Typically 112×112 (confirm pack) |
| Color / norm | RGB, `(x - 127.5) / 128` | **Must match** InsightFace / ORT pipeline used on server (often BGR + pack-specific norm—**lock in VERIFY.md**) |
| Align | ML Kit box + ~25% pad (current) | Landmark align consistent phone↔server |
| Output | ~192-D, L2 | ~512-D, L2 |
| Runtime phone | TFLite | ONNX Runtime Mobile |
| Runtime server | tflite-runtime / LiteRT | insightface + onnxruntime |

---

# Validation phases

## Phase 0 — License + artifacts

- [ ] Confirm evaluation terms with InsightFace (email) or document internal research-only spike scope.
- [ ] Lock `buffalo_s` pack files + hashes; NOTICE file.
- [ ] Record target embedding dim and preprocess from a known fixture.

## Phase 1 — Embedding service dual engine

- [ ] Add `engine` param; default remains `mobilefacenet`.
- [ ] Implement InsightFace `buffalo_s` path; MFNet path unchanged.
- [ ] Health reports both; unit test same crop ×2 cosine ≈ 1.0 per engine.
- [ ] Redeploy on Hetzner.

## Phase 2 — Web admin + enroll

- [ ] `recognitionEngine` in AsphaltOS mobile config / admin UI.
- [ ] Enroll calls service with selected engine; store vector metadata.
- [ ] Switch warning + batch re-enroll tooling for cohort.

## Phase 3 — Android dual embedder

- [ ] Config field on DTOs / domain / Room if needed for `engine`.
- [ ] Interface + two embedders; DI selects by config.
- [ ] Filter synced embeddings by engine/version.
- [ ] Settings shows engine; parity tools work for InsightFace.
- [ ] AssembleDebug + device smoke test.

## Phase 4 — Parity + thresholds

- [ ] Crop/align parity phone↔server (InsightFace) ≈ 1.0.
- [ ] Live vs enroll scores for true pairs; set `recognitionThresholdInsightFace`.
- [ ] 1 employee E2E with engine=`insightface`.
- [ ] Scale to validation cohort (~70); log best/second-best similarities.

## Phase 5 — Compare and decide

- [ ] Side-by-side: false-accept / false-reject vs MobileFaceNet at ~70 identities.
- [ ] Optional: enable top-2 margin on both engines.
- [ ] Go / no-go: commercial license + production cutover vs stay on MFNet / try InspireFace later.

---

# Acceptance criteria (validation complete)

1. Admin can set `recognitionEngine` to either value; phone and enroll honor it after sync.
2. MobileFaceNet path still works unchanged when selected.
3. InsightFace path: enroll → sync → live recognize for a known employee.
4. Phone↔server InsightFace parity on aligned crop ≥ **0.99** cosine.
5. At ~70 embeddings, InsightFace false-accept rate is **materially better** than MobileFaceNet at a practical threshold (document numbers).
6. No mixed-dim vectors in the active `EmbeddingIndex`.
7. License status documented; production rollout blocked until commercial terms cleared.

---

# Suggested implementation order

```text
Service InsightFace backend
        ↓
Web engine setting + enroll wiring
        ↓
Android dual embedder + filtered sync
        ↓
Parity + threshold + 70-person trial
        ↓
License decision
```

---

# Future alternative: InspireFace

If DIY ONNX on Android is too costly, evaluate **InspireFace** (native SDK, same vendor family, separate commercial contact). Prefer **same SDK/engine on Linux enroll and Android** so vectors stay compatible. Out of scope for this dual-stack MFNet + `buffalo_s` plan.

---

# Agent / Cursor instructions

When implementing from this plan:

1. Do **not** delete MobileFaceNet assets or TFLite path.
2. Prefer server-driven `recognitionEngine`; avoid phone-only toggles that diverge from enroll.
3. Never load MFNet and InsightFace vectors into the same match index.
4. Lock preprocess/align in VERIFY notes before tuning thresholds.
5. Treat pretrained InsightFace weights as license-restricted for production.

Suggested first implementation prompt (service):

> Add dual-engine support to the embedding service per `docs/06 InsightFace/01-dual-stack-validation-plan.md`. Keep MobileFaceNet as default; add `engine=insightface` using locked `buffalo_s`. Return engine, embeddingDim, modelVersion, vector.

Suggested first implementation prompt (Android, after service + config exist):

> Add InsightFace embedder alongside MobileFaceNet per `docs/06 InsightFace/01-dual-stack-validation-plan.md`. Read `recognitionEngine` from configuration; filter embeddings by engine; keep MFNet path intact.

---

# References

- [InsightFace GitHub](https://github.com/deepinsight/insightface) — MIT code; research-only pretrained packs
- [InsightFace licensing site](https://www.insightface.ai/)
- [10-model-alternatives.md](../05%20face-recognition/10-model-alternatives.md)
- [12-backend-embedding-service-plan.md](../05%20face-recognition/12-backend-embedding-service-plan.md)
- [MOBILE_API_DOCS.md](../MOBILE_API_DOCS.md)
- Android: `FaceEmbedder.kt`, `EmbeddingIndex.kt`, `RecognitionServiceImpl.kt`, `AppConfiguration.kt`
