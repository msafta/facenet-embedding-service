# Lovable handoff for SFace enrollment and backfill

Extend the existing `face-embedding` Edge Function to support `sface` as a peer of `insightface`. Use the same HR photo at `angajati_biometrie.foto_fata_url` in the `pontaj-photos` bucket. Preserve existing HR authorization, storage access, model selection defaults, and InsightFace enrollment. Keep the service URL and token server-side.

## Service request and validation

```bash
curl -sS -X POST "${EMBEDDING_SERVICE_URL}/v1/embeddings" \
  -H "Authorization: Bearer ${EMBEDDING_SERVICE_TOKEN}" \
  -F "image=@photo.jpg" \
  -F "engine=sface" \
  -F "detectFace=true" \
  -F "employeeId=${EMPLOYEE_ID}"
```

Send the current HR photo bytes in the multipart `image` field. In the Edge Function use `FormData` and let fetch set the multipart boundary.

A successful response is HTTP 200 with `success=true` and `data` containing:

| Field | Expected value |
| --- | --- |
| `engine` | `sface` |
| `modelVersion` | `1` |
| `embeddingDim` | `128` |
| `vector` | Array of 128 finite numbers with L2 norm within 0.001 of 1 |
| `employeeId` | Echo of the submitted identifier |
| `face` | `detector="yunet"` and `boundingBox` with integer `x`, `y`, `width`, `height` in oriented-image pixels |

Validate the engine, version, dimension, vector and employee echo before saving. Treat a malformed success response as a failed enrollment.

Use `GET /health` and require `engines.sface.ok=true`, `modelVersion=1`, `embeddingDim=128`, and `modelSha256=0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79`. An HTTP 200 or the top-level `ok` alone does not establish SFace readiness. An unavailable SFace entry reports `ok=false` and an empty hash.

| HTTP | Codes and handling |
| --- | --- |
| 400 | `NO_FACE`, `MULTIPLE_FACES`, `INVALID_IMAGE` require photo review. `INVALID_ENGINE` and `INVALID_REQUEST` indicate a bad integration request. SFace requires `detectFace=true`. |
| 422 | `FACE_TOO_SMALL` requires a better photo. FastAPI also returns a validation detail array for missing or malformed form fields. |
| 503 | `MODEL_UNAVAILABLE` means SFace could not load or run. Keep the task retryable and report the failure without saving a reference vector. |
| 401 | Existing auth failure uses `detail.code=UNAUTHORIZED`. Check the service credentials and target. |

## Storage and backfill

- Add `sface` to the supported engine selection and use explicit SFace selection for enrollment and backfill. Keep the current active model selection until rollout.
- Upsert `angajati_face_embeddings` on `angajat_id,model` with `model=sface`, `embedding`, `embedding_version=1`, `embedding_dim=128`, and the current `sursa_foto_url`. Use the existing timestamp and enrollment-error conventions. Preserve the InsightFace row. Keep photos and vectors out of logs.
- Backfill eligible employees from current HR photos before enablement. Make retries idempotent and track successful, skipped, and failed enrollments. Retry transient errors and surface rejected photos for HR review. Count only validated SFace rows associated with the current photo as complete.
- Guard writes against photo replacement or withdrawal during inference. Use the existing authoritative photo identity or revision and condition the write on it still being current, atomically with the upsert. If uploads can replace bytes at the same path, use a version or content identity that changes on replacement. Discard outdated results and requeue the current photo when present.
- Apply the same invalidation and sync behavior as InsightFace on photo replacement or withdrawal. Regenerate SFace on replacement and stop serving the old reference. On withdrawal, remove or invalidate SFace with the existing biometric workflow so withdrawn references leave device sync. Verify that delayed backfill jobs cannot restore them.

## Acceptance

Test first enrollment, repeat backfill, retryable service failure, invalid photos, photo replacement and withdrawal, and the race between a photo update and a pending backfill. Confirm InsightFace remains available alongside SFace. Verify device sync with the owning teams before enablement.

Where Lovable verifies SFace scores, require cosine similarity at least 0.42 and a lead of at least 0.055 over the next distinct employee when one exists. Attendance and Driver activation and their frame-confirmation rules belong to their separate work packages.

