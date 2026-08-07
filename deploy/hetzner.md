# Deploy on Hetzner

Full runbook: **[DEPLOY_HETZNER.md](./DEPLOY_HETZNER.md)**  
(Target: **existing** CloudPanel VPS; dedicated user **`asphaltos`**; deploy via **GitHub** + Docker on `127.0.0.1:8080`.)

Short path:

1. As root: install Docker; `adduser asphaltos`; `usermod -aG docker asphaltos`; own `/opt/asphaltos-embedding`.
2. SSH / `su - asphaltos` (new session so `docker` group applies).
3. Deploy key → `git clone` into `/opt/asphaltos-embedding`.
4. `cp .env.example .env` → token; crop saving off; `chmod 600 .env`
5. `docker compose up -d --build` → `curl -sS http://127.0.0.1:8080/health`
6. Updates: push to GitHub → as `asphaltos` `git pull --ff-only` → rebuild
