
from modelscope import snapshot_download

model_name = "AI-ModelScope/bge-small-zh-v1.5"

save_path = "/mnt/d/My_LLM/04_models/bge-small-zh-v1.5"

print("========== 开始下载Embedding模型 ==========")

model_dir = snapshot_download(
    model_name,
    local_dir=save_path
)

print("========== 下载完成 ==========")
print("模型保存位置：", model_dir)
