
import os

# 使用本地模型，不联网下载
os.environ["HF_HUB_OFFLINE"] = "1"

import time
import threading
import torch
import uvicorn

from pathlib import Path
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from transformers import AutoTokenizer
from transformers import AutoModelForCausalLM
from transformers import GenerationConfig

# ============================
# 1. 设置本地模型路径
# ============================

base_dir = Path(__file__).resolve().parent.parent

model_path = (
    base_dir / "08_deploy" / "Tattoo-AI-V2"
)

model_name = "Tattoo-AI-V2"

# ============================
# 2. 检查模型和显卡
# ============================

if not (model_path / "config.json").is_file():
    raise SystemExit("找不到本地模型")

if not torch.cuda.is_available():
    raise SystemExit("CUDA不可用")

print("当前显卡：", torch.cuda.get_device_name(0))

# ============================
# 3. 加载分词器
# ============================

print("正在加载分词器...")

tokenizer = AutoTokenizer.from_pretrained(
    str(model_path),
    local_files_only=True
)

# ============================
# 4. 加载大模型
# ============================

print("正在加载Tattoo-AI-V2...")

model = AutoModelForCausalLM.from_pretrained(
    str(model_path),
    dtype=torch.bfloat16,
    device_map="cuda:0",
    local_files_only=True
)

model.eval()

# 防止多个请求同时占用显卡
model_lock = threading.Lock()

print("大模型加载成功")

# ============================
# 5. 创建FastAPI应用
# ============================

app = FastAPI(
    title="Tattoo AI 大模型API",
    description="本地行业大模型教学服务",
    version="1.0.0"
)

# ============================
# 6. 定义请求数据格式
# ============================

class ChatRequest(BaseModel):

    question: str = Field(
        min_length=1,
        max_length=4000
    )

    max_new_tokens: int = Field(
        default=256,
        ge=1,
        le=512
    )

# ============================
# 7. 定义大模型回答函数
# ============================

def generate_answer(question, max_new_tokens):

    messages = [
        {
            "role": "user",
            "content": question
        }
    ]

    with model_lock:

        inputs = tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt"
        )

        input_tokens = inputs["input_ids"].shape[1]

        if input_tokens > 2048:
            raise HTTPException(
                status_code=400,
                detail="问题过长，请缩短输入"
            )

        inputs = inputs.to("cuda:0")

        generation_config = GenerationConfig(
            max_new_tokens=max_new_tokens,
            do_sample=False,
            eos_token_id=model.generation_config.eos_token_id,
            pad_token_id=tokenizer.pad_token_id
        )

        start = time.perf_counter()

        with torch.inference_mode():

            outputs = model.generate(
                **inputs,
                generation_config=generation_config
            )

        torch.cuda.synchronize()

        elapsed = time.perf_counter() - start

        new_tokens = outputs[0][input_tokens:]

        answer = tokenizer.decode(
            new_tokens,
            skip_special_tokens=True
        )

        output_tokens = len(new_tokens)

    return {
        "model": model_name,
        "question": question,
        "answer": answer.strip(),
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": input_tokens + output_tokens,
        "generation_seconds": round(elapsed, 3),
        "tokens_per_second": round(
            output_tokens / max(elapsed, 0.001),
            2
        )
    }

# ============================
# 8. 首页接口
# ============================

@app.get("/")
def home():

    return {
        "service": "Tattoo AI API",
        "version": "1.0.0",
        "status": "running"
    }

# ============================
# 9. 健康检查接口
# ============================

@app.get("/health")
def health():

    return {
        "status": "ok",
        "model": model_name,
        "cuda": torch.cuda.is_available(),
        "gpu": torch.cuda.get_device_name(0),
        "allocated_vram_gib": round(
            torch.cuda.memory_allocated() / 1024**3,
            2
        )
    }

# ============================
# 10. AI聊天接口
# ============================

@app.post("/chat")
def chat(request: ChatRequest):

    question = request.question.strip()

    if not question:
        raise HTTPException(
            status_code=400,
            detail="问题不能为空"
        )

    return generate_answer(
        question,
        request.max_new_tokens
    )

# ============================
# 11. 启动API服务器
# ============================

if __name__ == "__main__":

    print("\n========== API服务启动 ==========")
    print("服务地址：http://127.0.0.1:7892")
    print("接口文档：http://127.0.0.1:7892/docs")

    uvicorn.run(
        app,
        host="127.0.0.1",
        port=7892
    )
