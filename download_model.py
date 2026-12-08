
from modelscope import snapshot_download

# 1. 指定模型名称
model_name = "Qwen/Qwen2.5-3B-Instruct"

# 2. 指定模型保存位置
save_path = "/mnt/d/My_LLM/04_models/Qwen2.5-3B-Instruct"

print("========== 开始下载完整大模型 ==========")
print("模型名称：", model_name)

# 3. 下载完整模型
model_dir = snapshot_download(
    model_name,
    local_dir=save_path
)

# 4. 显示下载结果
print("========== 下载完成 ==========")
print("模型保存位置：", model_dir)
