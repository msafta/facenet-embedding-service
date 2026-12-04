# AsphaltOS SFace deployment and rollback

Deploy a candidate beside the live Linux service, validate it on loopback, then switch the existing HTTPS proxy. Keep the live container on port 8080 available for rollback. The candidate runs on port 8081.

## 1. Check Git LFS and publish the release

Run these commands in the repository on the workstation. They work in PowerShell and Bash.

```text
git lfs version
git config --get filter.lfs.process
git check-attr filter -- models/sface/face_detection_yunet_2023mar.onnx models/sface/face_recognition_sface_2021dec.onnx
git rev-parse --git-path hooks/pre-push
```

Expect a Git LFS version, `git-lfs filter-process`, and `filter: lfs` for both model paths. The active pre-push hook should invoke `git lfs pre-push`. On this workstation, these checks showed Git LFS 3.7.1, the configured filter, both path rules, and the pre-push hook. They check the local setup. The Linux checkout and checksum checks below confirm that the published assets can actually be downloaded.

If Git LFS is missing, install it on the machine that needs it. On Linux, use the distribution package manager. If Git LFS is installed and the filter or hook is missing, run `git lfs install --local` from the checkout. Preserve any custom hook and integrate the LFS invocation if the installer reports a conflict.

Review and stage only the intended release files. Before committing, verify both ONNX files appear in the LFS index and are staged as pointers.

```text
git lfs ls-files --name-only
git show :models/sface/face_detection_yunet_2023mar.onnx
git show :models/sface/face_recognition_sface_2021dec.onnx
```

Each staged pointer should contain a Git LFS version line, an `oid sha256:` matching the [model manifest](../docs/SFACE_MODEL.md), and a size line. If a staged file displays binary data, stop and correct its LFS staging before committing. After review and authorization, commit and push `mariu/sface-embedding`. Record the full release SHA with `git rev-parse HEAD`. A merge into `main` is separate from this deployment.

## 2. Build the candidate on Hetzner

Run the remaining commands in **Bash on Linux** as the deploy user. Confirm the target hostname and current embedding proxy upstream first. The paths below assume the live checkout in the [Hetzner runbook](DEPLOY_HETZNER.md). Confirm port 8081 is free and the host has capacity for two service containers. Record the current proxy upstream and save a copy of the active vhost configuration.

```bash
LIVE=/opt/asphaltos-embedding
CANDIDATE="$HOME/asphaltos-embedding-sface"
RELEASE_SHA='paste-the-full-reviewed-commit-sha-here'

docker ps
ss -ltn 'sport = :8081'
curl -fsS http://127.0.0.1:8080/health
git -C "$LIVE" lfs version

git -C "$LIVE" fetch origin mariu/sface-embedding
git -C "$LIVE" worktree add --detach "$CANDIDATE" "$RELEASE_SHA"
git -C "$CANDIDATE" lfs pull origin
(cd "$CANDIDATE/models/sface" && sha256sum -c SHA256SUMS.txt)

IMAGE="asphaltos-embedding:sface-${RELEASE_SHA:0:12}"
docker build -t "$IMAGE" "$CANDIDATE"
```

Proceed only if the checkout, LFS download, both SHA-256 checks, and Docker build succeed. A checksum mismatch can indicate an unhydrated LFS pointer. Resolve it in the candidate checkout before building. The candidate uses the image’s bundled models. The existing Compose container and its model bind mount stay in place.

## 3. Start and test on loopback

Use the existing embedding service environment file after confirming it contains the token expected by Lovable. Keep port 8081 loopback-only.

```bash
docker run -d \
  --name asphaltos-embedding-sface \
  --restart unless-stopped \
  --cpus 2 --memory 4g \
  --env-file "$LIVE/.env" \
  -e DEFAULT_ENGINE=mobilefacenet \
  -e EMBEDDING_MODEL_PATH=/app/models/mobilefacenet.tflite \
  -e INSIGHTFACE_ROOT=/app/models/buffalo_s \
  -e SFACE_ROOT=/app/models/sface \
  -e EMBEDDING_SAVE_CROPS_DIR= \
  -p 127.0.0.1:8081:8080 \
  "$IMAGE"

BASE_URL=http://127.0.0.1:8081
curl -fsS "$BASE_URL/health" | jq -e '
  .engines as $e
  | .defaultEngine == "mobilefacenet"
    and $e.mobilefacenet.ok and $e.insightface.ok and $e.sface.ok
    and $e.sface.modelVersion == 1 and $e.sface.embeddingDim == 128
    and $e.sface.modelSha256 ==
      "0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79"
'
```

Wait for startup to finish before evaluating readiness. An HTTP 200 alone is insufficient. Run these authenticated smoke tests with an approved test image and `jq` installed. They validate the dimensions and print only service metadata.

```bash
PHOTO=/path/to/approved-test-photo.jpg

(
  set -euo pipefail
  read -rsp 'Embedding service token: ' TOKEN
  printf '\n'

  for engine in mobilefacenet insightface sface; do
    case "$engine" in
      mobilefacenet) dim=192 ;;
      insightface) dim=512 ;;
      sface) dim=128 ;;
    esac

    curl -fsS "$BASE_URL/v1/embeddings" \
      -H "Authorization: Bearer $TOKEN" \
      -F "image=@$PHOTO" \
      -F "engine=$engine" \
      -F "detectFace=true" |
      jq -e --arg engine "$engine" --argjson dim "$dim" '
        select(.success == true and .data.engine == $engine
          and .data.embeddingDim == $dim
          and (.data.vector | length) == $dim)
        | .data | {engine, modelVersion, embeddingDim}
      '
  done
)
```

If any check fails, keep traffic on port 8080 and inspect `docker logs --tail 100 asphaltos-embedding-sface`.

## 4. Switch HTTPS traffic and backfill

1. In CloudPanel, change only the embedding vhost upstream from `127.0.0.1:8080` to `127.0.0.1:8081`. Preserve the existing hostname, TLS configuration, and access rules.
2. Run `sudo nginx -t`. After validation succeeds, reload through CloudPanel or run `sudo systemctl reload nginx`.
3. Set `BASE_URL` to the existing HTTPS embedding-service URL and repeat the health and authenticated smoke tests. Verify that Lovable can reach that URL with its existing server-side credentials.
4. Keep InsightFace active during SFace backfill. Verify current-photo coverage, retries, replacement, and withdrawal using the [Lovable handoff](../docs/LOVABLE_SFACE_HANDOFF.md). Attendance and Driver activation follow their separate sync and Android parity checks.

Record the deployed commit SHA, image tag, proxy target, and test results. Keep the old service running through the validation window.

## Rollback

- **Service or proxy regression.** Restore the upstream to `127.0.0.1:8080`. Run `sudo nginx -t`, reload nginx, and confirm an authenticated InsightFace request over HTTPS. If any consumer has already switched to SFace, switch it back to InsightFace before returning traffic to the old service.
- **SFace-specific enrollment or matching issue.** Pause SFace enrollment and backfill and keep consumers on InsightFace. Preserve existing SFace rows for investigation. The service can remain on port 8081 if the existing engines are healthy.

Keep the old image, model files, and saved proxy config available until validation is complete. Container verification is a deployment gate because the workstation’s Linux Docker daemon was unavailable during development.

