# Deploy on Hetzner

Full runbook: **[DEPLOY_HETZNER.md](./DEPLOY_HETZNER.md)**  
(Target: **existing** VPS with **CloudPanel** + Docker on `127.0.0.1:8080`.)

Short path:

1. SSH to the CloudPanel host (no new VPS).
2. Install Docker if needed — do **not** touch CloudPanel’s 80/443.
3. Place repo at `/opt/asphaltos-embedding` (not under site htdocs).
4. `sha256sum -c models/mobilefacenet.tflite.sha256`
5. `cp .env.example .env` → set `EMBEDDING_AUTH_TOKEN`; clear `EMBEDDING_SAVE_CROPS_DIR`; `chmod 600 .env`
6. `docker compose up -d --build` (binds `127.0.0.1:8080` only)
7. `curl -sS http://127.0.0.1:8080/health`
8. Confirm existing CloudPanel sites still work.
