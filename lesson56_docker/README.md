# Lesson 56 — Docker 企业业务网关（本机教学）
解压后目录应为 `D:\My_LLM\lesson56_docker`。Docker 容器仅封装 FastAPI、LangGraph、MCP 客户端/服务端及既有业务代码，GPU推理仍在现有Ubuntu环境。无模型权重、无实际数据库、无秘密。教学数据，只读，不提供公网服务。

1. 安装并启动 Docker Desktop（Linux containers，WSL 2 backend）。PowerShell: `docker version`、`docker compose version`、`docker run --rm hello-world`。
2. 关闭旧GPU服务；新PowerShell窗口执行 `wsl -d Ubuntu -u jane -- /home/jane/llm-env/bin/python /mnt/d/My_LLM/lesson56_docker/scripts/lesson56_model_api.py`，保持窗口运行。它验证第55课selection.json和模型文件SHA256，不覆盖旧V2端口。新服务127.0.0.1:7895。
3. 另一PowerShell窗口 `Invoke-RestMethod http://127.0.0.1:7895/health`。应为V3-SFT228、bf16。`cd D:\My_LLM\lesson56_docker`；`docker compose config`；`docker compose build`。
4. `docker compose run --rm --no-deps gateway python -c "import urllib.request; print(urllib.request.urlopen('http://host.docker.internal:7895/health',timeout=10).read().decode())"`。如网络不可达，请保留日志，先不要开放公网、关闭防火墙或更改WSL网络。
5. `docker compose up -d`；`docker compose ps`；`Invoke-RestMethod http://127.0.0.1:7896/health`。浏览器 http://127.0.0.1:7896/docs ，POST /agent，Try it out：`{"questions":["查询1203RL库存","那买500盒多少钱"]}`。
6. `docker compose exec -T gateway python /app/scripts/lesson56_smoke.py`。真实测试需原第44课教学数据库初始值不变；预期10/10。`docker compose logs --tail 80 gateway`。
7. `docker compose down` 仅停止/删除容器及网络，不删除主机数据库或权重；另一个PowerShell窗口Ctrl+C关闭GPU服务。

限制：容器依赖按主版本范围安装，未锁定精确版本；本地未实际构建Docker、运行GPU或MCP/LangGraph库。会话记忆只在一次HTTP请求内生效（questions最多8轮），无账号、持久会话或真实RAG/ERP接入；请求串行执行。业务网关只绑定Windows loopback，宿主GPU服务也绑定loopback。不同WSL网络配置可能导致容器访问宿主失败，请先运行第4步检查。行业安全知识不能直接用于真实客户服务。
