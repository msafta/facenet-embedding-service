# Deploy guide — AsphaltOS Face Embedding Service on Hetzner (CloudPanel)

Runbook for deploying this service on the **existing Hetzner Ubuntu VPS** that already hosts websites via **[CloudPanel](https://www.cloudpanel.io/)**.

**Source of truth for files:** the GitHub repo for this project. On the server you **clone once**, then **`git pull` + `docker compose up -d --build`** for updates. Do not rely on rsync from a laptop.

You do **not** need a new VPS. Recognition stays on the phone; this host only runs **enrollment**: image → 192-D vector.

Website / Lovable integration (Phase 4) is separate — see `INTEGRARE_WEBSITE_LOVABLE.md`.

---

## 0. How this fits your server

| Layer | Owner | Notes |
|-------|--------|------|
| Ports **80 / 443** | **CloudPanel → nginx** | Leave alone. Existing sites keep working. |
| Port **8080** | This Docker service | Bind **`127.0.0.1` only** — not public |
| Site docroots / PHP / SSL | CloudPanel | Do not put the embedding app under a CloudPanel site root |
| Embedding app files | `/opt/asphaltos-embedding` | Owned by dedicated Linux user `asphaltos` (git clone) |
| Secrets | `/opt/asphaltos-embedding/.env` | **Not** in git — create on the server only |
| Auth | Shared secret header | Still required even on localhost |
| OS user | `asphaltos` | Runs `git` + `docker compose`; in `docker` group; not used for CloudPanel sites |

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
- [ ] GitHub repo for this project is ready (prefer **private**).
- [ ] Dedicated Linux user `asphaltos` will own the app and run Docker Compose (see §2).
- [ ] That user can clone the repo (deploy key, fine-grained PAT, or `gh auth login` — see §3).

No new Cloud Firewall rule for 8080 is required if the service stays on loopback only.

---

## 2. Install Docker + create deploy user

CloudPanel does **not** replace Docker. Install alongside it (once), as **root**:

```bash
apt update
apt install -y ca-certificates curl git
curl -fsSL https://get.docker.com | sh
```

### Create a dedicated user (recommended)

Do **not** use CloudPanel site users or day-to-day root for Compose. Create `asphaltos`:

```bash
# as root
adduser --disabled-password --gecos "AsphaltOS embedding deploy" asphaltos
usermod -aG docker asphaltos

mkdir -p /opt/asphaltos-embedding
chown -R asphaltos:asphaltos /opt/asphaltos-embedding
```

Allow SSH as `asphaltos` (copy your admin key, or create a new keypair only for this account):

```bash
# as root — example: reuse your existing authorized key for convenience
mkdir -p /home/asphaltos/.ssh
cp /root/.ssh/authorized_keys /home/asphaltos/.ssh/authorized_keys
# or: paste a dedicated public key into authorized_keys
chown -R asphaltos:asphaltos /home/asphaltos/.ssh
chmod 700 /home/asphaltos/.ssh
chmod 600 /home/asphaltos/.ssh/authorized_keys
```

Switch to that user for everything from here on:

```bash
su - asphaltos
# or: ssh asphaltos@<SERVER_IP>
```

Verify (must be logged in as `asphaltos`, new session so the `docker` group applies):

```bash
whoami                    # asphaltos
groups                    # should include docker
docker --version
docker compose version
git --version
docker ps                 # should work without sudo
```

Confirm CloudPanel sites still respond on HTTPS after Docker install (they should; Docker is not taking 80/443).

---

## 3. Clone the GitHub repo onto the server

Work as **`asphaltos`**. Keep the service **outside** CloudPanel site directories (do not deploy under `/home/*/htdocs/...`):

```bash
cd /opt
```

Set your repo URL (HTTPS or SSH):

```bash
# Examples — use your real remote:
export EMBEDDING_GIT_URL='https://github.com/<ORG_OR_USER>/AsphaltOS-face-embedding-service.git'
# or: export EMBEDDING_GIT_URL='git@github.com:<ORG_OR_USER>/AsphaltOS-face-embedding-service.git'
```

### Private repo access (pick one)

| Method | Notes |
|--------|------|
| **Deploy key** (recommended) | As `asphaltos`, `ssh-keygen -t ed25519 -C asphaltos-deploy -f ~/.ssh/id_ed25519 -N ""`. Add `~/.ssh/id_ed25519.pub` in GitHub → repo → Settings → Deploy keys (read-only). Clone via SSH URL. |
| **HTTPS + PAT** | Fine-grained PAT with Contents: Read. Avoid leaving the token in shell history. |
| **`gh auth login`** | If GitHub CLI is installed for this user. |

### Clone

```bash
# if /opt/asphaltos-embedding is empty directory from §2:
rmdir /opt/asphaltos-embedding 2>/dev/null || true
cd /opt
git clone "$EMBEDDING_GIT_URL" asphaltos-embedding
cd /opt/asphaltos-embedding
git remote -v
git log -1 --oneline
```

If the directory already exists and is empty, `git clone ... asphaltos-embedding` is fine. Owner should remain `asphaltos`:

```bash
# as root, only if needed:
# chown -R asphaltos:asphaltos /opt/asphaltos-embedding
```

Expected layout after clone:

```text
/opt/asphaltos-embedding/
├── Dockerfile
├── docker-compose.yml
├── .env.example          # template only
├── app/
├── models/
│   ├── mobilefacenet.tflite
│   └── mobilefacenet.tflite.sha256
├── NOTICE
└── deploy/DEPLOY_HETZNER.md
```

`.env` is gitignored — it will **not** appear until you create it in §4.  
`images/` fixtures are gitignored — not required on the server for production.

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
# Dual-engine
DEFAULT_ENGINE=mobilefacenet
INSIGHTFACE_ROOT=/app/models/buffalo_s
INSIGHTFACE_MODEL_VERSION=2
```

Generate a token:

```bash
openssl rand -hex 32
```

Use the **same** value later as `EMBEDDING_SERVICE_TOKEN` on the website.

Never commit `.env`. Keep it only on the server (and your secret store).

`docker-compose.yml` in this repo already:

- Binds **`127.0.0.1:8080:8080`** (loopback only — safe next to CloudPanel)
- Mounts `./models` read-only
- `restart: unless-stopped`
- Limits ~2 CPU / **4 GB** RAM (MobileFaceNet + InsightFace buffalo_s)

Optional: remove the `./images` volume and `EMBEDDING_SAVE_CROPS_DIR` from compose `environment` so production never writes crops. Empty `.env` value is enough if the env override is cleared.

**Port conflict check** (should show nothing on 8080, or only this service later):

```bash
sudo ss -lntp | grep ':8080' || echo "8080 free"
```

If something else already uses 8080, change the **host** side in `docker-compose.yml` (e.g. `127.0.0.1:18080:8080`) and use that port in `EMBEDDING_SERVICE_URL`. Prefer committing that port change on `main` so the next `git pull` does not surprise you.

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

Smoke test (copy a test JPEG to the server once, or use any enrollment photo):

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

## 8. Updates (from GitHub)

Workflow: push to GitHub on your machine → pull on the server → rebuild containers.

### Code / config update

As user **`asphaltos`**:

```bash
cd /opt/asphaltos-embedding
git fetch origin
git pull --ff-only origin main   # or your default branch
docker compose build
docker compose up -d
curl -sS http://127.0.0.1:8080/health
docker compose logs --tail=100 embedding
```

- `.env` stays local and is **not** overwritten by `git pull`.
- If `git pull` complains about local edits to tracked files, stash or discard them — prefer changing compose/settings via the repo when possible.

CloudPanel site configs should not need changes for a normal app update.

### Model update (breaking for phones)

1. Commit the new `models/mobilefacenet.tflite` + `.sha256` to GitHub (and bump docs if needed).
2. On the server: `git pull --ff-only`.
3. Bump `EMBEDDING_MODEL_VERSION` in **server** `.env` (e.g. `1` → `2`).
4. `sha256sum -c models/mobilefacenet.tflite.sha256`
5. `docker compose up -d --build`
6. Confirm `/health` shows new `modelVersion` + SHA.
7. **Re-enroll all employees** on the website before relying on mobile match.

---

## 9. Day-2 operations

| Task | Command / note |
|------|----------------|
| Status | As `asphaltos`: `cd /opt/asphaltos-embedding && docker compose ps` |
| Logs | `docker compose logs -f --tail=200 embedding` |
| Restart | `docker compose restart embedding` |
| Stop | `docker compose down` (sites on CloudPanel keep running) |
| Deploy latest | As `asphaltos`: `git pull --ff-only` then `docker compose up -d --build` |
| Disk | `df -h` — Docker images + CloudPanel sites share the disk |
| Backups | Server `.env` + knowledge of GitHub remote; model lives in the repo |
| CloudPanel | Manage websites/SSL as usual; embedding user/`/opt` stay separate |

Security:

- Keep 8080 on loopback; do not add a public firewall hole for it.
- Do not log raw images or full vectors.
- `EMBEDDING_SAVE_CROPS_DIR=` empty in production.
- Prefer a **read-only deploy key** on the `asphaltos` account for `git pull`.
- Do not use CloudPanel site Linux users for this service.

---

## 10. Troubleshooting

| Symptom | Check |
|---------|--------|
| `git clone` / `git pull` auth failed | Deploy key, PAT, or SSH agent; repo visibility |
| Health connection refused | `docker compose ps` / logs; `ss -lntp \| grep 8080` |
| Existing websites break | Docker must not bind 80/443; revert any manual nginx edits outside CloudPanel |
| `"ok": false` | Model mount / SHA; container logs; confirm model is in the cloned repo |
| `401 UNAUTHORIZED` | Token mismatch website ↔ `.env` |
| Port 8080 already in use | Change host port in compose (commit to GitHub); update `EMBEDDING_SERVICE_URL` |
| OOM / slow sites during enroll | Watch `free -h` / `docker stats`; raise VPS size or lower compose memory limit carefully |
| Remote caller cannot connect | Use §6.2 proxy; do not expose raw 8080 publicly |
| `git pull` blocked by local changes | `git status`; avoid editing tracked files on the server |

---

## Quick checklist

- [ ] SSH to existing CloudPanel Hetzner host
- [ ] Docker installed **alongside** CloudPanel (80/443 untouched)
- [ ] User `asphaltos` created, in `docker` group, owns `/opt/asphaltos-embedding`
- [ ] Private GitHub access for `asphaltos` (deploy key / PAT)
- [ ] As `asphaltos`: `git clone` into `/opt/asphaltos-embedding`
- [ ] `sha256sum -c models/mobilefacenet.tflite.sha256` OK
- [ ] `.env` created on server only; strong token; crop saving off; `chmod 600`
- [ ] Compose binds `127.0.0.1:8080` only
- [ ] As `asphaltos`: `docker compose up -d --build`
- [ ] `/health` → `ok: true`, dim 192, correct SHA
- [ ] Smoke `POST /v1/embeddings` OK
- [ ] Existing CloudPanel sites still work
- [ ] Updates = push to GitHub → `asphaltos` `git pull` → rebuild
- [ ] Website secrets set when Phase 4 starts (`http://127.0.0.1:8080` if same host)
