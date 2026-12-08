# Lesson 57 — MySQL + Redis (local teaching)

Independent copy of the lesson 56 gateway. Reuses running V3 BF16 host API at 7895. Gateway at 127.0.0.1:7897. No MySQL/Redis ports published. Only fictitious seed rows, no actual SQLite migration or production ERP. Keep original lesson56 and database unchanged. One gateway worker; no user authentication yet. Session IDs are secret bearer tokens, never publish them. Redis saves only previously validated identifiers, quantity and last tool; 1800 second rolling expiration, AOF plus named volume. MySQL business account has SELECT only; prices and inventory are always read from MySQL. No fallback to SQLite. Use only on your own trusted local PC.

PowerShell:

```powershell
cd D:\My_LLM\lesson57_mysql_redis
wsl -d Ubuntu -u jane -- /home/jane/llm-env/bin/python /mnt/d/My_LLM/lesson57_mysql_redis/prepare_secrets.py
# Only once; never share .env or init/02_reader.sql.
docker compose config --quiet
docker compose pull mysql redis
docker compose build
docker compose up -d
docker compose ps
Invoke-RestMethod http://127.0.0.1:7897/health
docker compose exec -T gateway python /app/scripts/lesson57_smoke.py
```

Do not run `docker compose down -v` or remove named volumes. If an initialization error occurs, keep volumes and send redacted logs, do not regenerate secrets. The previous GPU API window remains open. `docker compose config` without --quiet prints secrets, don't share it. For logs: `docker compose logs --tail 80 gateway mysql redis` (redact any passwords). Source uses existing lesson50 module names for compatibility; MCP server in this copy is MySQL only; previous SQLite functions are imported for money and schema helpers, not for business reads. Old evaluation CLI embedded in lesson50 is not supported in this copy; use lesson57_smoke.py.

Persistence test: in PowerShell create a session using a stock query, save session_id in a variable, restart gateway and Redis, use the same token for a follow-up within 30 minutes. Never send the token or .env. AOF persistence is configured, not a guarantee of zero data loss on abrupt host failure. The test is for normal restart. `docker compose restart gateway redis` may take a moment before `/health` is ready.

Local author checks: syntax, YAML parsing, 16/16 local mock tests (mock Redis, temp SQLite SQL adapter, fake model, pure node harness). No Docker, live MySQL/Redis/MCP/LangGraph verification in author environment. Dependency ranges and image tags are not pinned to digests. No enterprise accounts or RAG integration yet.
