# Lesson 58 — 本机教学企业权限、并发及审计

独立 Compose 项目，端口 7898，复用第56课 7895 GPU 模型。新 MySQL/Redis 数据卷重新初始化虚构业务数据；不会修改第57课的数据。不包含真正的ERP、RAG、企业SSO或生产级高可用。

## Windows PowerShell

1. 解压至 `D:\My_LLM\lesson58_enterprise`，保持 Docker Desktop、VPN、7895 模型服务运行。可在第57课目录执行 `docker compose stop` 节省内存（保留卷），不要停止模型。
2. `cd D:\My_LLM\lesson58_enterprise`
3. `wsl -d Ubuntu -u jane -- /home/jane/llm-env/bin/python /mnt/d/My_LLM/lesson58_enterprise/prepare_secrets.py` 只执行一次。`.env`、`admin_password.txt`、`init/02_reader.sql`、`init/03_identity.sql` 均为私密文件，不上传、不发给别人。
4. `docker compose config --quiet`，`docker compose build`，`docker compose up -d`，`docker compose ps`
5. `Invoke-RestMethod http://127.0.0.1:7898/health`
6. `notepad .\admin_password.txt` 本地查看初始密码（账号 admin）。
7. `docker compose exec gateway python /app/scripts/lesson58_smoke.py`，提示输入密码时在本地粘贴并回车，不回显。测试会创建两名随机教学账号，不会写库存或订单；重复执行会保留新账号和审计记录。登录共享限流20次/60秒；如遇429，请稍后再操作。不要发密码或令牌。
8. `Start-Process "http://127.0.0.1:7898/docs"`，POST /login，输入用户名及密码，复制返回 access_token，点击 Authorize（只粘贴 token 本身），调用 /me、/agent、/users、/audit。退出浏览器前清除 Swagger 授权。

## 权限

- admin：四个只读工具 + 创建 sales/staff + 读取审计；不允许通过API创建管理员。
- sales：库存、单价、报价、订单；不能创建账号、读取审计。
- staff：仅库存；无权操作返回 forbidden 且 tools=[]。
- JWT HS256 30分钟，服务端查当前角色；无自助注册、角色修改、密码重置、主动撤销接口。密码加盐PBKDF2-SHA256 600000轮；签名密钥只保存在本地配置。用户会话按uid隔离，TTL30分钟；JWT及sid不要公开。
- Redis Lua原子计数，单账号业务20次/60秒，登录全局20次/60秒；单worker，最多4个业务请求（含正在执行），等待锁15秒。并发HTTP不等于并行GPU生成。代理、负载均衡、多进程须重新设计。
- MySQL业务账号仍只读；独立身份账号只可查询/插入用户和审计表。审计记录请求ID、用户ID、事件、状态、时间，不记录问题、密码、令牌。审计写失败时拒绝请求；未完成日志可用于排查。审计不是防篡改存证，不含所有异常请求（如uvicorn拒绝连接）。本地HTTP，不能直接公开互联网。模型7895仍为独立本机服务，不包含JWT保护。
- 本地模拟测试 `python scripts/lesson58_selftest.py`：需要 FastAPI、PyJWT、jsonschema 等；使用假Redis/假账号库和SQLite业务适配器，不代表真实Docker验收。
- 不执行 `docker compose down -v`，否则可能删除数据库。不要重新生成密码来修复已有数据卷。
