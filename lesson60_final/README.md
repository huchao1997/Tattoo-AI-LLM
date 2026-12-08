# 第60课：Tattoo AI 企业智能助手（教学验收版）

独立项目，不覆盖第59课。复用第40课实际RAG源码及第55课锁定的BF16模型；第59课模拟ERP、MySQL、Redis、JWT/RBAC、MCP、LangGraph继续使用。本项目不包含模型权重、原知识库、真实客户数据、数据库密码或真实ERP连接。RAG与ERP显式选择入口，不宣称自动路由或自主执行。只读业务。RAG仅管理员及销售可用，共享教学资料，不是文档级ACL。普通员工仅查询库存。知识问答单轮，不借用ERP会话记忆。

## 本机部署

前提：确认 `D:\My_LLM\09_rag\documents` 中只有可共享、已审核的教学资料。不要放入真实客户信息、内部价格、密钥或其他敏感材料。原第40课 `D:\My_LLM\scripts\rag_knowledge_pro_v2.py`、`rag_embedding.py` 等依赖和本地Embedding/Reranker模型必须保留。本课复用原目录，构建内存索引；Reranker使用CPU，Embedding沿用原实现。关闭旧RAG网页（不要同时更改文档），保持第56课启动的7895 GPU API。不要删除Docker卷。

1. 解压至 `D:\My_LLM\lesson60_final`。
2. 停止第59课（不删除数据）：
   ```powershell
   cd D:\My_LLM\lesson59_erp
   docker compose stop
   cd D:\My_LLM\lesson60_final
   wsl -d Ubuntu -u jane -- /home/jane/llm-env/bin/python /mnt/d/My_LLM/lesson60_final/prepare_secrets.py
   ```
   新建独立数据库、密码和签名密钥；不能使用旧管理员密码，不要重复生成。
3. 在独立PowerShell窗口启动RAG（保留窗口）：
   ```powershell
   wsl -d Ubuntu -u jane -- /home/jane/llm-env/bin/python /mnt/d/My_LLM/lesson60_final/scripts/lesson60_rag_host.py
   ```
   预期：构建成功及 `Uvicorn running on http://127.0.0.1:7901`。该内部服务需要Bearer密钥；不要在浏览器直接测试或公开密钥。若旧资料无法解析，服务启动失败而非忽略缺失资料。
4. 另一个PowerShell窗口：
   ```powershell
   cd D:\My_LLM\lesson60_final
   docker compose config --quiet
   docker compose build
   docker compose up -d
   docker compose ps
   Invoke-RestMethod http://127.0.0.1:7900/health
   ```
   `/health`检查ERP、账号数据库、Redis及模型健康，不包括RAG，RAG需要下面的业务测试。
5. 打开 `http://127.0.0.1:7900/` 登录工作台，管理员账号 `admin`，本项目 `admin_password.txt` 中的密码。不要截图密码或JWT。ERP：查询1203RL库存→那买500盒多少钱（1200盒、7500元）；RAG：哪种纹身针适合勾线？（RL，有资料来源）。RAG不提供实时业务数据，需切回ERP入口。页面令牌仅在内存保存，退出仅清除本页面令牌，服务器JWT按30分钟到期；新会话按钮弃用旧会话，Redis按TTL清理。
6. 真实验收：
   ```powershell
   docker compose exec -T erp python /app/scripts/lesson59_erp_smoke.py
   $password = (Get-Content .\admin_password.txt -Raw).Trim()
   $password | docker compose exec -T gateway python /app/scripts/lesson59_smoke.py
   $password | docker compose exec -T gateway python /app/scripts/lesson60_smoke.py
   Remove-Variable password
   ```
   预期分别15、29、11项通过（55项，包含回归）。知识答案关键词为代理评分，还需人工检查回答、引用证据和遗漏；检查未知型号拒答。若HTTP 429，等限流窗口到期后再重试，不修改限流规则。若RAG 503，先查看7901窗口是否启动且文档解析成功，再排查Docker访问host.docker.internal:7901。无需开放公网端口。

## GitHub发布与面试

仅上传干净源码、说明、脱敏的真实报告和不含凭据的截图。不要上传 `.env`、`admin_password.txt`、`init/02_reader.sql`、`init/03_identity.sql`、数据库卷、真实资料、模型权重或任何令牌。`.gitignore`只是辅助，不会清除已经跟踪的文件；网页上传需手动排除。`PORTFOLIO.md`是项目介绍草稿，明确哪些历史实验已验收、哪些第60课功能待测试。`INTERVIEW.md`是独立学习练习。第59课44/44不是第60课55/55，也不是生产系统准确率。

## 限制

本地教学单进程，GPU串行生成；仅正常重启持久化已验收。未做公网TLS、完整账号生命周期、令牌撤销、生产级压力测试、真实ERP接入、文档级权限或防篡改审计。知识库拒答门槛与关键词防护不是完整安全边界；自由生成可能遗漏或编造，安全/合规业务必须以人工审核规范为准。RAG主机绑定回环地址，沿用已验证的Docker到宿主机访问方式，但新端口可达性仍需本机验证。依赖为版本范围，不保证未来版本行为相同。

本地开发已运行第58课27项模拟回归、第59课24项模拟契约、第60课16项模拟测试；未真实加载第40课Embedding/Reranker、GPU、Docker、MySQL或Redis联合环境。原始RAG文件与模型由使用者本地提供。

## 2026-12-08 本机真实验收补充

用户提供的运行日志记录 ERP 15/15、企业业务 29/29、最终集成 11/11，共55项通过。最终集成重复运行两次均为11/11。双并发请求总耗时2.281秒。知识问答代理评分有局限：第二次RL回答错误地将所有TEST型号概括为适合勾线，且5条检索证据中含非直接相关条目。此为教学系统验收，不等于生产准确率。
