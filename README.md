# Tattoo-AI-LLM

## 纹身针行业垂直大模型智能客服系统

基于 Qwen2.5-3B-Instruct 的本地垂直行业大模型微调及应用部署项目。

项目实现了从原始数据收集、数据清洗、数据标注、数据集制作、QLoRA 微调、模型评估、模型权重合并到 Web 聊天应用部署的完整工程流程。

## 项目成品展示

![AI智能客服](screenshots/chat_web.png)

## 核心功能

- Python 自动化数据清洗与质量检查
- Alpaca 格式指令微调数据集制作
- 训练集、验证集、测试集独立划分
- Tokenizer 分词与编码实验
- Qwen 大模型本地 GPU 推理
- SFT 与 4bit QLoRA 微调
- 多版本 LoRA 模型自动对比评估
- Loss 曲线分析与过拟合检测
- LoRA 权重合并及 BF16 模型导出
- 基于 Gradio 的本地 AI 聊天应用
- 中文、英文问答及多轮上下文对话

## 技术栈

| 技术 | 用途 |
|---|---|
| Python 3.12.3 | 核心开发语言 |
| PyTorch 2.8.0 | 深度学习框架 |
| CUDA 12.8 | GPU 计算加速 |
| Transformers 4.57.1 | 大模型加载与推理 |
| BitsAndBytes 0.48.2 | 4bit 量化 |
| PEFT | LoRA 权重管理 |
| LLaMA Factory | 大模型微调训练 |
| Gradio | Web 聊天界面 |
| ModelScope | 模型下载 |
| Ubuntu 24.04 / WSL2 | Linux 开发环境 |

## 硬件环境

- CPU：Intel Core i9-13900K
- GPU：NVIDIA RTX 4060 Ti 16GB
- RAM：64GB
- OS：Windows + WSL2 Ubuntu

## 模型训练实验

| 参数 | V1 | V2 |
|---|---:|---:|
| 完整数据集 | 10 | 125 |
| 训练数据 | 8 | 100 |
| 验证数据 | 1 | 12 |
| 测试数据 | 1 | 13 |
| 训练轮数 | 3 | 3 |
| 参数更新步数 | 24 | 300 |
| 学习率 | 1e-4 | 1e-4 |
| LoRA Rank | 8 | 8 |
| 量化精度 | 4bit | 4bit |

## 模型评估

在相同的13道教学测试题上，对4个模型进行共52次推理测试。

| 模型 | 人工语义评分完全正确率 |
|---|---:|
| 原始 Qwen | 46.15% |
| QLoRA V1 | 30.77% |
| QLoRA V2-200 | 53.85% |
| QLoRA V2-300 | 61.54% |

V2-300 在本次测试中表现最好，相比原始模型提升约15.39个百分点，且未触发严重重复生成检测或生成长度上限。

以上结果仅代表小规模教学测试集上的人工评估，不代表真实生产环境准确率。

## 训练损失曲线

![Training Loss](screenshots/training_loss.png)

## 验证损失曲线

![Validation Loss](screenshots/training_eval_loss.png)

实验发现，第200步模型的验证Loss最低，但第300步模型在本次问答测试中表现更好，说明单纯依赖Loss不足以判断模型的实际业务能力。

## 项目运行流程

1. 搭建 Ubuntu、Python、PyTorch 与 CUDA 环境。
2. 安装 LLaMA Factory 和相关依赖。
3. 下载 Qwen2.5-3B-Instruct 基础模型。
4. 执行数据清洗、标注及数据集制作程序。
5. 使用 train_qlora_v2.yaml 进行 QLoRA 微调。
6. 执行 evaluate_models_v2.py 进行多模型对比。
7. 执行 merge_model_v2.py 合并并导出模型。
8. 执行 tattoo_ai_web.py 启动本地聊天应用。

本项目原始开发路径为 D:\My_LLM，在其他环境运行时需要调整 YAML 配置及相关脚本中的绝对路径。

本地网页访问地址：http://127.0.0.1:7891

## 项目局限与后续计划

- 当前使用小规模教学数据集，尚未通过真实企业业务验收。
- 继续扩充经过人工审核的专业数据。
- 接入 RAG 企业知识库。
- 开发 FastAPI 大模型服务接口。
- 增加自动化模型评估与超参数优化。
- 开发 AI Agent 智能体业务调用能力。

## 开发说明

本项目为个人 AI 工程学习与实践项目，使用 AI 辅助编程完成开发，并在本地实际执行环境搭建、模型训练、问题排查、模型评估和部署测试。

仓库暂不包含基础模型及微调模型权重。基础模型使用须遵守 Qwen Research License。