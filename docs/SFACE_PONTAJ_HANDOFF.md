# Șantier/Pontaj Android handoff for SFace

Add SFace as an on-device recognition option in the Șantier/Pontaj attendance app. Preserve the existing InsightFace flow through rollout. The Driver app has a separate work package.

## Integration boundary

The app syncs enrolled reference vectors and model selection through its existing AsphaltOS backend API. It extracts embeddings from camera frames and performs matching on device. The backend owns enrollment, backfill, and photo replacement and withdrawal. The embedding service URL and credentials stay server-side.

Before editing, identify the actual Șantier/Pontaj checkout and read its repository and AsphaltOS instructions. Trace the existing InsightFace sync, cache, recognition, and attendance submission paths. Confirm the exact model selector, reference payload, invalidation mechanism, and score fields against the deployed backend revision in TEST. Reuse those interfaces. The [Lovable handoff](LOVABLE_SFACE_HANDOFF.md) describes the enrollment side. Its storage fields describe backend persistence and may differ from the mobile API payload.

## App changes

- Extend the existing model selection and sync handling to accept `sface` v1. Validate model identity, version, 128 finite values, and a valid norm before using a reference. Keep the model identity and version with the cached reference. Compare a local SFace feature only with compatible SFace references. Follow the existing backend sync rules for replacement and withdrawal so superseded references leave device matching.
- Package the exact YuNet and SFace ONNX files, with their license notices, from the [model manifest](SFACE_MODEL.md). Check both SHA-256 values against the manifest. Reuse the app's OpenCV integration where feasible and record the OpenCV version actually tested. The referenced prototype used Android OpenCV 4.14.0.
- Implement YuNet detection and SFace extraction behind the app's existing recognition path. Follow the manifest for upright BGR conversion, fixed 320×320 detection, landmark mapping, alignment, and normalization. For parity tests, use the same approved image bytes on both sides. The prototype's live-camera resize policy differs from the service's reference preprocessing.
- Accept a match only when cosine similarity is at least **0.42** and the winning employee leads the next **distinct employee** by at least **0.055**, when another employee has a score. If several references contribute scores for one employee, use that employee's best score before ranking. Apply the app's approved two- or three-frame confirmation policy and reset pending confirmation when the candidate changes or the frame fails validation. Confirm the exact frame count and conditions in the app work package.
- Keep InsightFace selectable and use the existing attendance submission and offline queue paths. If SFace is selected and its assets or compatible references are unavailable, surface that state through the existing unavailable flow. A switch back to InsightFace must use InsightFace extraction and references together.

## Acceptance and rollout

1. **Inference parity.** Use approved shared fixtures covering an upright face and rotated inputs. Confirm the Android and service outputs are finite, unit-length, and 128-dimensional. Compare cosine for the same image, record scores and runtime versions, and investigate material differences before rollout. Keep photos and vectors out of logs and handoff files.
2. **Matching and capture.** Test scores at and around both boundaries, a single candidate, multiple references for the same employee, and a competing employee with a close score. Verify frame confirmation and that no-face, multiple-face, and invalid frames cannot confirm attendance.
3. **Sync and offline behavior.** With the verified TEST backend, check a clean install, an InsightFace upgrade with cached references, SFace sync, photo replacement and withdrawal, and the existing offline attendance queue. Confirm legacy InsightFace recognition and attendance still work.
4. **Activation and rollback.** Confirm the backend has backfilled eligible employees and that compatible references sync to the app before enabling SFace for Șantier/Pontaj. Exercise a switch back to InsightFace using the existing model selection while both reference sets are available. Keep Driver activation separate.

## Verified baseline

The embedding service deployment at release `125ddb8919f5892b765bc2e492412d70441de1fc` passed authenticated HTTPS smoke tests for MobileFaceNet, InsightFace, and SFace. The owner confirmed the existing app still recognized with InsightFace after the service cutover and reported that the web/backend changes looked good. The receiving agent should verify the mobile API contract and SFace device parity on the actual TEST target before activation.

