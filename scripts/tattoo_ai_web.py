
import os
import inspect
from pathlib import Path

import torch
import gradio as gr

from transformers import AutoTokenizer
from transformers import AutoModelForCausalLM
from transformers import GenerationConfig

# 1. 禁止模型联网下载
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["GRADIO_ANALYTICS_ENABLED"] = "False"

# 2. 设置完整模型路径
base_dir = Path(__file__).resolve().parent.parent

model_path = (
    base_dir / "08_deploy" / "Tattoo-AI-V2"
)

if not (model_path / "config.json").is_file():
    raise SystemExit("找不到完整模型")

# 3. 检查显卡
if not torch.cuda.is_available():
    raise SystemExit("CUDA不可用")

print("显卡：", torch.cuda.get_device_name(0))

# 4. 加载分词器
print("正在加载分词器...")

tokenizer = AutoTokenizer.from_pretrained(
    str(model_path),
    local_files_only=True
)

# 5. 加载自己训练的完整模型
print("正在加载Tattoo-AI-V2...")

model = AutoModelForCausalLM.from_pretrained(
    str(model_path),
    dtype=torch.bfloat16,
    device_map="cuda:0",
    local_files_only=True
)

model.eval()

print("独立模型加载成功")

print(
    "已分配显存：",
    round(torch.cuda.memory_allocated() / 1024**3, 2),
    "GiB"
)

# 6. 设置生成参数
generation_config = GenerationConfig(
    max_new_tokens=256,
    do_sample=False,
    eos_token_id=model.generation_config.eos_token_id,
    pad_token_id=tokenizer.pad_token_id
)

# 7. 定义AI回答函数
def chat(message, history):

    message = message.strip()

    if not message:
        return "请输入您的问题。"

    messages = []

    # 保留最近两轮对话
    for item in (history or [])[-4:]:

        if not isinstance(item, dict):
            continue

        role = item.get("role")
        content = item.get("content")

        if role in ["user", "assistant"]:
            if isinstance(content, str):
                messages.append({
                    "role": role,
                    "content": content
                })

    messages.append({
        "role": "user",
        "content": message
    })

    # 将对话转换成GPU张量
    inputs = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt"
    )

    # 限制上下文长度
    if inputs["input_ids"].shape[1] > 2048:
        return "对话内容过长，请清空聊天记录或缩短问题。"

    inputs = inputs.to("cuda:0")

    # 使用GPU生成回答
    with torch.inference_mode():

        outputs = model.generate(
            **inputs,
            generation_config=generation_config
        )

    new_tokens = outputs[0][
        inputs["input_ids"].shape[1]:
    ]

    answer = tokenizer.decode(
        new_tokens,
        skip_special_tokens=True
    )

    return answer.strip()

# 8. 启动前测试独立模型
print("\n========== 模型加载测试 ==========")

test_question = "RL纹身针是什么？有什么用途？"

print("测试问题：", test_question)
print("实际回答：", chat(test_question, []))

print("独立模型推理测试结束")

# 9. 创建AI聊天网页
options = {
    "fn": chat,
    "title": "Tattoo AI V2 智能客服",
    "description": (
        "基于Qwen2.5-3B微调的本地AI教学模型。"
        "支持中文和英文问答，回答需要人工核实。"
    ),
    "examples": [
        "RL和RS纹身针有什么区别？",
        "采购纹身针需要确认哪些参数？",
        "无菌包装破损后还能使用吗？",
        "什么是OEM定制生产？",
        "What is a Round Liner needle?"
    ]
}

# 兼容不同Gradio版本
if "type" in inspect.signature(gr.ChatInterface).parameters:
    options["type"] = "messages"

demo = gr.ChatInterface(**options)

# 10. 启动本地网页
print("\n========== AI聊天网页启动 ==========")
print("访问地址：http://127.0.0.1:7891")

demo.launch(
    server_name="127.0.0.1",
    server_port=7891,
    share=False
)
