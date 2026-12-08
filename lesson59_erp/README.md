# 第59课：ERP HTTP 接口集成（本机教学）

## 边界
独立新项目，使用模拟ERP和同样的5个虚构产品、3个虚构订单；没有接入真实ERP、没有迁移第58课数据库。保留原角色权限、JWT、Redis记忆、MCP和LangGraph；Gateway没有业务库读账号密码，ERP服务持有只读账号。Gateway仍持有独立账号/审计库凭据。模型继续使用第56课启动的7895 BF16服务。ERP、MySQL、Redis不映射宿主机端口；Gateway仅映射127.0.0.1:7899。内部HTTP不提供TLS，仅限本机教学，不可直接用于公网生产。

## Windows PowerShell 操作
保持VPN、Docker Desktop、7895模型运行。将ZIP解压到 D:\My_LLM，保留旧项目。为避免多个服务占用内存，可停止旧网关（不删除卷）：

```powershell
cd D:\My_LLM\lesson58_enterprise
docker compose stop
cd D:\My_LLM\lesson59_erp
Test-Path .\compose.yaml
wsl -d Ubuntu -u jane -- /home/jane/llm-env/bin/python /mnt/d/My_LLM/lesson59_erp/prepare_secrets.py
docker compose config --quiet
docker compose build
docker compose up -d
docker compose ps
Invoke-RestMethod http://127.0.0.1:7899/health
```

密码生成仅运行一次；不要覆盖旧密码文件或数据卷。新版随机管理员密码与第58课不同。不要分享 `.env`、`admin_password.txt`、`init/02_reader.sql`、`init/03_identity.sql` 或令牌。不要执行 `docker compose down -v`。若健康检查暂时失败，检查容器状态；ERP先启动并不代表已就绪。

## 真实验收

```powershell
# ERP服务独立验收，预期15/15
docker compose exec -T erp python /app/scripts/lesson59_erp_smoke.py
# 完整业务验收，预期29/29；密码通过标准输入传递，不打印
$password = (Get-Content .\admin_password.txt -Raw).Trim()
$password | docker compose exec -T gateway python /app/scripts/lesson59_smoke.py
Remove-Variable password
```

测试创建随机教学销售、员工账户及审计记录，不扣减库存。两项验收分别统计，不能当作独立模型准确率。若登录限流429，至少等待限流窗口结束再运行。仅分享PASS/FAIL和统计，不分享密码或会话令牌。当前业务测试覆盖既有只读业务与部分异常情况，不是全量安全或压力测试。

## ERP故障测试（非必需，建议执行）

```powershell
docker compose stop erp
try {
    Invoke-RestMethod http://127.0.0.1:7899/health -ErrorAction Stop
    Write-Host 'FAIL expected HTTP 503'
} catch {
    if ($_.Exception.Response) { Write-Host ('HTTP ' + [int]$_.Exception.Response.StatusCode) }
    else { Write-Host 'Connection failed; inspect container' }
} finally {
    docker compose start erp
}
Invoke-RestMethod http://127.0.0.1:7899/health
```

预期ERP停机时返回HTTP 503；恢复后健康检查OK（若ERP刚启动尚未就绪，可再次检查）。这项仅验证网关健康探测，不替代故障期间真实业务请求测试。

## 核心代码
- `scripts/lesson59_erp_api.py`：独立FastAPI模拟ERP，校验服务Bearer密钥、工具白名单和原始参数；通过已有只读MySQL查询执行。
- `scripts/lesson59_erp_client.py`：固定内部URL，8秒socket超时，拒绝重定向、限制响应大小、UTF-8 JSON解析及重复键检查；不走环境代理、不回退本地业务库。
- `scripts/lesson50_mcp_server.py`：调用ERP HTTP适配器、复用既有MCP结果验证；ERP故障通过特殊错误信号阻断工作流。
- `scripts/lesson58_gateway.py`：复用已验收的权限网关，修改为第59课ERP依赖；保留原文件名以复用已有模块。
- `scripts/lesson59_smoke.py`：完整网关验收（29项），无需getpass交互。
- `scripts/lesson59_erp_smoke.py`：ERP真实HTTP+MySQL只读验收（15项）。

ERP查询协议：POST /v1/query，服务间Authorization: Bearer <ERP_TOKEN>。示例（仅协议演示，非公网接口）：

```json
{"tool":"get_quote","arguments":{"sku":"TEST-1203RL","quantity":500}}
```

返回 tool、arguments、result、source、teaching，来源如 `ERP.HTTP.inventory+prices`。金额由ERP读取MySQL整数分计算；MCP再次核对金额一致性。不存在的记录404、非法参数422、无效服务凭证401、依赖故障503。查询不创建订单、不预留库存。网关可将业务拒绝封装成业务状态，HTTP状态不总与内部ERP一致。

## 开发端实际验证
Python编译、Compose YAML结构、密码生成/覆盖保护通过；24/24本地ERP契约测试（FastAPI TestClient、临时SQLite代替MySQL），27/27权限/会话回归测试（模拟依赖），3项真实本机loopback HTTP客户端检查（模拟数据库）。未实际执行Docker构建、真实MySQL/Redis/MCP/LangGraph及GPU联合测试。真实ERP对接仍需供应商文档、测试账号、字段映射、认证及授权范围确认。未实现完整RAG、TLS、正式密钥轮换和分布式限流。
