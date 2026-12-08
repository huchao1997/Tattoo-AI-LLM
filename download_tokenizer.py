
from modelscope import snapshot_download

# 指定需要下载的模型
model_name = "Qwen/Qwen2.5-3B-Instruct"

# 指定保存位置
save_path = "/mnt/d/My_LLM/04_models/Qwen2.5-3B-Instruct"

print("开始下载Qwen分词器文件")

# 只下载分词器和配置文件
model_dir = snapshot_download(
    model_name,
    local_dir=save_path,
    allow_file_pattern=[
        "config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "vocab.json",
        "merges.txt"
    ]
)

print("分词器下载完成")
print("保存位置：", model_dir)
