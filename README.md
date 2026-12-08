# Tattoo AI · 企业智能助手

**行业大模型微调 × RAG 知识库 × ERP Agent**  
本地 AI 工程实践项目 | Qwen2.5-3B-Instruct · Python · FastAPI · LangGraph · MCP · Docker Compose

> 使用虚构产品、订单与教学资料。通过 AI 辅助开发、个人部署调试与真实运行验收完成。非真实商业 ERP、非生产级服务。

## 01 / 项目简介

面向纹身针制造业务，将产品规格知识问答与库存、单价、采购报价、订单查询整合到同一个登录工作台。将**静态知识**与**实时业务数据**分离：RAG依据已审核资料回答，Agent通过只读ERP接口获取业务数据，不由大模型编造库存或价格。

| 核心能力 | 实现方式 |
| --- | --- |
| 行业模型 | QLoRA SFT、验证集选型、DPO与量化对照实验 |
| 知识问答 | BGE、FAISS、BM25、RRF、Reranker、证据引用与拒答 |
| 业务查询 | LangGraph、结构化工具调用、原话及参数校验、MCP、模拟ERP HTTP |
| 企业功能 | JWT、RBAC、Redis会话隔离与限流、MySQL只读权限、审计 |
| 部署 | WSL/CUDA模型与RAG服务，Docker Compose业务容器 |

## 02 / 真实软件展示

| ERP 多轮报价 | RAG 产品规格 |
| --- | --- |
| ![ERP报价](screenshots/final_quote.png) | ![知识问答](screenshots/final_rag_spec.png) |

[库存查询](screenshots/final_stock.png) · [未知型号拒答](screenshots/final_rag_refusal.png) · [知识库业务边界](screenshots/final_rag_business_boundary.png)

## 03 / 技术架构

```mermaid
flowchart TD
  U[浏览器工作台 7900] --> G[FastAPI / JWT / RBAC]
  G --> R[知识库问答 7901]
  G --> A[ERP业务 Agent]
  R --> H[BGE / FAISS / BM25 / RRF / Reranker]
  H --> M[V3 SFT228 GPU模型 7895]
  A --> M
  A --> V[LangGraph / 原话与参数校验]
  V --> T[MCP 工具服务]
  T --> E[模拟 ERP HTTP]
  E --> DB[(MySQL 只读业务)]
  G --> C[(Redis 会话与限流)]
  G --> I[(MySQL 账号与审计)]
```

两个入口由用户手动选择；知识问答为单轮，ERP支持跨请求会话。GPU模型和RAG位于宿主机WSL，Gateway、ERP、MySQL、Redis位于Docker容器。

## 04 / 实验及验收结果

| 实验 | 已观察结果 | 口径 |
| --- | ---: | --- |
| V3 SFT | 456 / 60 / 60 | 训练 / 验证 / 留出测试条数；共576条审核后教学数据 |
| 最佳验证Loss | 0.278285 | 第228步；共3轮342步 |
| DPO | 85% (51/60) | 验证偏好对准确率，非业务准确率 |
| Agent留出测试 | 24/32 (75%) | 完整工具及参数；正常业务20/20 |
| 已给证据问答 | 18/18 | 文字匹配代理指标，非完整检索准确率 |
| BF16推理 | 34.22 tokens/s | 本机RTX 4060 Ti 16GB、最终留出测试 |
| BF16 / NF4 权重加载 | 5.75 / 1.92 GiB | 验证实验中PyTorch模型已分配显存，非整机占用 |
| 最终集成验收 | 55/55 | ERP 15、企业业务29、RAG/集成11项 |

最终部署使用V3-SFT228 BF16。DPO并未充分证明整体业务质量优于SFT；NF4节省显存，但本次优先保留BF16回答质量。双并发HTTP请求实测2.281秒，GPU串行推理，非吞吐压力测试。

## 05 / 仓库导航

| 目录 | 用途 |
| --- | --- |
| `01_raw_data`、`02_clean_data` | 教学数据工程 |
| `03_dataset`、`05_training` | SFT/DPO数据与训练配置 |
| `scripts` | 数据处理、RAG、Agent、训练与评估源码 |
| `07_evaluation` | 实验评估报告 |
| `09_rag` | 教学知识库文档 |
| [lesson56_docker](lesson56_docker/) | 容器化部署 |
| [lesson57_mysql_redis](lesson57_mysql_redis/) | 数据库与持久化会话 |
| [lesson58_enterprise](lesson58_enterprise/) | 身份认证、权限与审计 |
| [lesson59_erp](lesson59_erp/) | 模拟ERP接口 |
| [lesson60_final](lesson60_final/) | 最终工作台、完整业务集成 |

## 06 / 本地部署

以 Windows + WSL Ubuntu、NVIDIA GPU、Docker Desktop 为已验证环境。项目使用本地路径与已准备的模型、知识库和Python依赖，不能仅靠克隆仓库直接运行。模型权重不公开提交。

1. 参考训练配置准备基础模型、V3适配器及合并后的SFT228模型；按第56课说明启动GPU API（7895）。
2. 准备第40课RAG依赖与可共享教学文档，按最终项目说明启动RAG API（7901）。
3. 在最终项目目录生成本机安全凭据，执行 `docker compose build`、`docker compose up -d`。
4. 打开 `http://127.0.0.1:7900/` 并按本机生成的账号密码登录。

详细操作：[最终部署 README](lesson60_final/README.md) · [独立实践与面试题](lesson60_final/INTERVIEW.md)。

## 07 / 已知限制与质量改进

- 最终55项测试全部通过，仅表示指定功能验收；RAG自由生成仍可能出错。实测一次回答将RL适用性错误推广至所有TEST型号，代理评分未识别。
- Agent留出测试8项错误集中于非法数量及不支持操作分类；系统层校验已拦截指定负数、小数和扣库存请求，不能据此宣称模型准确率100%。
- 教学样本部分模板相似；行业问答有遗漏。没有真实客户独立盲测、真实商业ERP接口或大规模压力测试。
- 当前为本机单工作进程、只读教学系统，未完成公网HTTPS、令牌撤销、文档级权限及生产级容灾。不得直接用于生产或公开暴露服务。
- 禁止公开密码、JWT、密钥、真实客户资料及数据库文件；依赖未全部锁定，复现需按实际环境检查。

## 08 / 工程实践范围

项目覆盖数据清洗、SFT/QLoRA、评估与合并、RAG检索优化、Agent/MCP、DPO与量化、数据库、权限及企业接口集成。本人通过AI辅助编程完成实验运行、部署、故障排查及验收；不将辅助生成的全部代码表述为独立从零编写。
