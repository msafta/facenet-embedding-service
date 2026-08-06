# Deploy guide — AsphaltOS Face Embedding Service on Hetzner (CloudPanel)

Runbook for deploying this service on the **existing Hetzner Ubuntu VPS** that already hosts websites via **[CloudPanel](https://www.cloudpanel.io/)**.

You do **not** need a new VPS. Recognition stays on the phone; this host only runs **enrollment**: image → 192-D vector.

Website / Lovable integration (Phase 4) is separate — see `INTEGRARE_WEBSITE_LOVABLE.md`.

---

## 0. How this fits your server

| Layer | Owner | Notes |
|-------|--------|------|
| Ports **80 / 443** | **CloudPanel → nginx** | Leave alone. Existing sites keep working. |
| Port **8080** | This Docker service | Bind **`127.0.0.1` only** — not public |
| Site docroots / PHP / SSL | CloudPanel | Do not put the embedding app under a CloudPanel site root |
| Embedding app files | `/opt/asphaltos-embedding` | Outside CloudPanel site homes |
| Auth | Shared secret header | Still required even on localhost |

**Default topology (recommended):**

```text
Browser → CloudPanel nginx (your websites on 443)
                │
                │  (server-side only, when Phase 4 is wired)
                ▼
         Website / API backend on this same host
                │
                │  http://127.0.0.1:8080
                ▼
         Docker: asphaltos embedding (loopback only)
```

| Caller location | `EMBEDDING_SERVICE_URL` |
|-----------------|-------------------------|
| Backend on **this same** CloudPanel host | `http://127.0.0.1:8080` |
| Backend on **another** machine | See §6 (optional CloudPanel reverse-proxy site) — do **not** open raw `8080` to the world |

Do **not** publish `8080` to `0.0.0.0/0`. CloudPanel already exposes 80/443 for real sites; the embedding API stays internal.

### Shared-host constraints

- Enrollment is infrequent (CPU spike for MediaPipe + TFLite is short). Still watch RAM if the VPS is already tight.
- Compose memory limit is ~2 GB — leave headroom for nginx/PHP/MySQL that CloudPanel manages.
- Disable face-crop saving on disk in production (`EMBEDDING_SAVE_CROPS_DIR=` empty).
- Do not install a second reverse proxy that fights CloudPanel for 80/443 (no extra Caddy on those ports).

---

## 1. Prerequisites (server already exists)

- [ ] SSH access to the Hetzner box (keys preferred).
- [ ] CloudPanel healthy; existing sites on 80/443 unaffected.
- [ ] Enough free disk for a Docker image (~2–4 GB layers + model).
- [ ] This repo available locally, including `models/mobilefacenet.tflite` + `.sha256`.

No new Cloud Firewall rule for 8080 is required if the service stays on loopback only.

---

## 2. Install Docker (if not already present)

CloudPanel does **not** replace Docker. Install alongside it (once):

```bash
sudo apt update
sudo apt install -y ca-certificates curl git
curl -fsSL https://get.docker.com | sudo sh
sudo usermod -aG docker "$USER"
```

Log out and back in, then verify:

```bash
docker --version
docker compose version
```

Confirm CloudPanel sites still respond on HTTPS after Docker install (they should; Docker is not taking 80/443).

---

## 3. Place the application

Keep the service **outside** CloudPanel site directories (do not deploy under `/home/*/htdocs/...`):

```bash
sudo mkdir -p /opt/asphaltos-embedding
sudo chown -R "$USER:$USER" /opt/asphaltos-embedding
cd /opt/asphaltos-embedding
```

### Option A — git clone

```bash
git clone <YOUR_REPO_URL> .
# ensure models/mobilefacenet.tflite is present
```

### Option B — rsync from your PC

From your **local** machine (repo as cwd):

```bash
rsync -avz --exclude .venv --exclude .git --exclude images/ \
  ./ youruser@<SERVER_IP>:/opt/asphaltos-embedding/
```

Expected layout:

```text
/opt/asphaltos-embedding/
├── Dockerfile
├── docker-compose.yml
├── .env.example
├── app/
├── models/
│   ├── mobilefacenet.tflite
│   └── mobilefacenet.tflite.sha256
└── NOTICE
```

### Verify the locked model (required)

```bash
cd /opt/asphaltos-embedding
sha256sum -c models/mobilefacenet.tflite.sha256
```

Expected:

```text
8005cc62938e041dc2dc2e766e594ca3ce844fca4f4907bc996ad9177015a143
```

Must match Android `app/src/main/assets/mobilefacenet.tflite`.

---

## 4. Configure `.env`

```bash
cd /opt/asphaltos-embedding
cp .env.example .env
chmod 600 .env
nano .env
```

**Production `.env` on the CloudPanel host:**

```bash
EMBEDDING_MODEL_PATH=/app/models/mobilefacenet.tflite
EMBEDDING_MODEL_VERSION=1
EMBEDDING_AUTH_TOKEN=<generate-a-long-random-secret>
HOST=0.0.0.0
PORT=8080
LOG_LEVEL=info
FACE_CROP_MARGIN=0.25
MIN_FACE_SIZE=40
# Production: do not persist enrollment crops on a shared host
EMBEDDING_SAVE_CROPS_DIR=
```

Generate a token:

```bash
openssl rand -hex 32
```

Use the **same** value later as `EMBEDDING_SERVICE_TOKEN` on the website.

`docker-compose.yml` in this repo already:

- Binds **`127.0.0.1:8080:8080`** (loopback only — safe next to CloudPanel)
- Mounts `./models` read-only
- `restart: unless-stopped`
- Limits ~2 CPU / 2 GB RAM

Optional: remove the `./images` volume and `EMBEDDING_SAVE_CROPS_DIR` from compose `environment` so production never writes crops. Empty `.env` value is enough if the env override is cleared.

**Port conflict check** (should show nothing on 8080, or only this service later):

```bash
sudo ss -lntp | grep ':8080' || echo "8080 free"
```

If something else already uses 8080, change the **host** side in `docker-compose.yml` (e.g. `127.0.0.1:18080:8080`) and use that port in `EMBEDDING_SERVICE_URL`.

---

## 5. Build and start

```bash
cd /opt/asphaltos-embedding
mkdir -p images
docker compose build
docker compose up -d
docker compose ps
```

Health (on the server):

```bash
curl -sS http://127.0.0.1:8080/health
```

Expected:

```json
{
  "ok": true,
  "modelVersion": 1,
  "modelSha256": "8005cc62938e041dc2dc2e766e594ca3ce844fca4f4907bc996ad9177015a143",
  "embeddingDim": 192
}
```

Smoke test:

```bash
export EMBEDDING_AUTH_TOKEN='<same as in .env>'

curl -sS -X POST "http://127.0.0.1:8080/v1/embeddings" \
  -H "Authorization: Bearer $EMBEDDING_AUTH_TOKEN" \
  -F "image=@./images/YOUR_TEST_FACE.jpg" \
  -F "employeeId=deploy-smoke" \
  -F "detectFace=true"
```

Expect `"success": true` and `vector` length 192.

OpenAPI (loopback only): `http://127.0.0.1:8080/docs`

**Sanity after deploy:** open one of your existing CloudPanel sites in a browser — HTTPS should still work unchanged.

---

## 6. Reaching the service (CloudPanel)

### 6.1 Same host (default — preferred)

If the AsphaltOS website/API backend runs on this server (or can call localhost):

```text
EMBEDDING_SERVICE_URL=http://127.0.0.1:8080
EMBEDDING_SERVICE_TOKEN=<identical to EMBEDDING_AUTH_TOKEN>
```

No CloudPanel site, no public DNS, no extra nginx config.

### 6.2 Optional — CloudPanel reverse proxy (only if a remote backend must call in)

Use this when Lovable / another host cannot use `127.0.0.1`.

1. In CloudPanel, create a site (or reverse-proxy style vhost) e.g. `embed-internal.yourdomain.com` with SSL.
2. Point its nginx upstream / reverse proxy to **`http://127.0.0.1:8080`** (CloudPanel UI: reverse proxy / custom nginx vhost — exact labels vary by CloudPanel version).
3. Prefer restricting access (CloudPanel IP allowlist / nginx `allow`/`deny`, or Hetzner Cloud Firewall to the caller IP only).
4. Keep Compose on `127.0.0.1:8080`.
5. Website secrets:

```text
EMBEDDING_SERVICE_URL=https://embed-internal.yourdomain.com
EMBEDDING_SERVICE_TOKEN=<identical to EMBEDDING_AUTH_TOKEN>
```

TLS does **not** replace the Bearer token.

**Avoid:** creating a normal public PHP site that shells out to the model, or binding Docker to `0.0.0.0:8080`.

---

## 7. Point the website at this service (when Phase 4 starts)

Server-side secrets only (never in the browser):

```text
EMBEDDING_SERVICE_URL=http://127.0.0.1:8080
EMBEDDING_SERVICE_TOKEN=<identical to EMBEDDING_AUTH_TOKEN>
```

Full contract for Lovable: `INTEGRARE_WEBSITE_LOVABLE.md`.

---

## 8. Updates

### Code update

```bash
cd /opt/asphaltos-embedding
git pull          # or rsync again
docker compose build
docker compose up -d
curl -sS http://127.0.0.1:8080/health
docker compose logs --tail=100 embedding
```

CloudPanel site configs should not need changes for a normal app update.

### Model update (breaking for phones)

1. Replace `models/mobilefacenet.tflite` and `models/mobilefacenet.tflite.sha256`.
2. Bump `EMBEDDING_MODEL_VERSION` in `.env`.
3. `sha256sum -c models/mobilefacenet.tflite.sha256`
4. `docker compose up -d --build`
5. Confirm `/health` shows new `modelVersion` + SHA.
6. **Re-enroll all employees** on the website before relying on mobile match.

---

## 9. Day-2 operations

| Task | Command / note |
|------|----------------|
| Status | `cd /opt/asphaltos-embedding && docker compose ps` |
| Logs | `docker compose logs -f --tail=200 embedding` |
| Restart | `docker compose restart embedding` |
| Stop | `docker compose down` (sites on CloudPanel keep running) |
| Disk | `df -h` — Docker images + CloudPanel sites share the disk |
| Backups | `.env`, `docker-compose.yml`, `models/` — no employee photo DB here |
| CloudPanel | Manage websites/SSL as usual; embedding is separate under `/opt` |

Security:

- Keep 8080 on loopback; do not add a public firewall hole for it.
- Do not log raw images or full vectors.
- `EMBEDDING_SAVE_CROPS_DIR=` empty in production.

---

## 10. Troubleshooting

| Symptom | Check |
|---------|--------|
| Health connection refused | `docker compose ps` / logs; `ss -lntp \| grep 8080` |
| Existing websites break | Docker must not bind 80/443; revert any manual nginx edits outside CloudPanel |
| `"ok": false` | Model mount / SHA; container logs |
| `401 UNAUTHORIZED` | Token mismatch website ↔ `.env` |
| Port 8080 already in use | Change host port in compose; update `EMBEDDING_SERVICE_URL` |
| OOM / slow sites during enroll | Watch `free -h` / `docker stats`; raise VPS size or lower compose memory limit carefully |
| Remote caller cannot connect | Use §6.2 proxy; do not expose raw 8080 publicly |

---

## Quick checklist

- [ ] SSH to existing CloudPanel Hetzner host
- [ ] Docker installed **alongside** CloudPanel (80/443 untouched)
- [ ] App under `/opt/asphaltos-embedding` (not a CloudPanel htdocs path)
- [ ] `sha256sum -c models/mobilefacenet.tflite.sha256` OK
- [ ] `.env` with strong token; crop saving off; `chmod 600`
- [ ] Compose binds `127.0.0.1:8080` only
- [ ] `docker compose up -d --build`
- [ ] `/health` → `ok: true`, dim 192, correct SHA
- [ ] Smoke `POST /v1/embeddings` OK
- [ ] Existing CloudPanel sites still work
- [ ] Website secrets set when Phase 4 starts (`http://127.0.0.1:8080` if same host)
