
import torch
from pathlib import Path
from transformers import AutoTokenizer
from transformers import AutoModelForCausalLM
from peft import PeftModel

# 1. 设置项目路径
base_dir = Path(__file__).resolve().parent.parent

# 原始模型
model_path = (
    base_dir / "04_models"
    / "Qwen2.5-3B-Instruct"
)

# 自己训练的LoRA权重
adapter_path = (
    base_dir / "06_output"
    / "tattoo_lora_v2"
)

# 合并后的完整模型
output_path = (
    base_dir / "08_deploy"
    / "Tattoo-AI-V2"
)

# 2. 检查文件
if not (adapter_path / "adapter_model.safetensors").is_file():
    raise SystemExit("找不到LoRA模型权重")

if output_path.exists():
    raise SystemExit("输出目录已存在，为防止覆盖，停止导出")

if not torch.cuda.is_available():
    raise SystemExit("CUDA不可用")

print("显卡：", torch.cuda.get_device_name(0))

# 3. 加载分词器
print("正在加载分词器...")

tokenizer = AutoTokenizer.from_pretrained(
    str(model_path),
    local_files_only=True
)

# 4. 加载原始BF16大模型
print("正在加载原始大模型...")

base_model = AutoModelForCausalLM.from_pretrained(
    str(model_path),
    dtype=torch.bfloat16,
    device_map="cuda:0",
    local_files_only=True
)

# 5. 加载LoRA权重
print("正在加载自己训练的LoRA权重...")

model = PeftModel.from_pretrained(
    base_model,
    str(adapter_path),
    is_trainable=False,
    local_files_only=True
)

# 6. 合并模型参数
print("正在合并模型参数...")

merged_model = model.merge_and_unload(
    safe_merge=True
)

# 7. 保存完整模型
print("正在保存完整大模型...")

output_path.mkdir(parents=True)

merged_model.save_pretrained(
    str(output_path),
    safe_serialization=True,
    max_shard_size="4GB"
)

# 8. 保存分词器
tokenizer.save_pretrained(
    str(output_path)
)

# 9. 统计模型文件大小
total_size = sum(
    file.stat().st_size
    for file in output_path.rglob("*")
    if file.is_file()
)

print("\n========== 模型导出完成 ==========")
print("模型名称：Tattoo-AI-V2")
print("模型精度：BF16")
print("保存位置：", output_path)
print("文件大小：", round(total_size / 1024**3, 2), "GiB")
print("原始模型及LoRA权重未修改")
