
import json
import torch
from pathlib import Path
from transformers import AutoTokenizer
from transformers import AutoModelForCausalLM
from transformers import GenerationConfig
from peft import PeftModel

# 1. 设置项目路径
base_dir = Path(__file__).resolve().parent.parent

model_path = base_dir / "04_models" / "Qwen2.5-3B-Instruct"

adapter_path = base_dir / "06_output" / "tattoo_lora_v1_cli"

data_dir = base_dir / "03_dataset"

output_file = base_dir / "07_evaluation" / "model_comparison.txt"

# 2. 检查训练后的模型权重
for name in [
    "adapter_model.safetensors",
    "adapter_config.json"
]:
    if not (adapter_path / name).is_file():
        raise SystemExit(f"缺少模型文件：{name}")

if not torch.cuda.is_available():
    raise SystemExit("CUDA不可用")

print("当前显卡：", torch.cuda.get_device_name(0))

# 3. 加载原始模型分词器
tokenizer = AutoTokenizer.from_pretrained(
    str(model_path),
    local_files_only=True
)

# 4. 加载原始大模型
print("正在加载原始Qwen大模型")

base_model = AutoModelForCausalLM.from_pretrained(
    str(model_path),
    dtype=torch.bfloat16,
    device_map="cuda:0",
    local_files_only=True
)

# 5. 加载自己训练的LoRA权重
print("正在加载自己训练的LoRA权重")

model = PeftModel.from_pretrained(
    base_model,
    str(adapter_path),
    is_trainable=False,
    local_files_only=True
)

model.eval()

print("微调模型加载成功")

# 6. 设置生成参数
generation_config = GenerationConfig(
    max_new_tokens=256,
    do_sample=False,
    eos_token_id=base_model.generation_config.eos_token_id,
    pad_token_id=tokenizer.pad_token_id
)

# 7. 定义模型回答函数
def ask_model(question):

    messages = [
        {"role": "user", "content": question}
    ]

    inputs = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt"
    ).to("cuda:0")

    with torch.inference_mode():
        outputs = model.generate(
            **inputs,
            generation_config=generation_config
        )

    new_tokens = outputs[0][
        inputs["input_ids"].shape[1]:
    ]

    return tokenizer.decode(
        new_tokens,
        skip_special_tokens=True
    )

# 8. 自动读取三个数据集
datasets = [
    ("训练集", "tattoo_train.json"),
    ("验证集", "tattoo_val.json"),
    ("测试集", "tattoo_test.json")
]

results = []

# 9. 对比训练前后的模型
for category, filename in datasets:

    data = json.loads(
        (data_dir / filename).read_text(
            encoding="utf-8-sig"
        )
    )

    for item in data:

        question = item["instruction"]

        if item.get("input"):
            question += "\n" + item["input"]

        standard_answer = item["output"]

        print("\n" + "=" * 60)
        print("数据类别：", category)
        print("问题：", question)
        print("标准答案：", standard_answer)

        # 关闭LoRA，使用原始模型回答
        with model.disable_adapter():
            before = ask_model(question)

        # 开启LoRA，使用微调模型回答
        after = ask_model(question)

        print("\n训练前：", before)
        print("\n训练后：", after)

        results.append(
            "=" * 60 + "\n"
            + "数据类别：" + category + "\n"
            + "问题：" + question + "\n"
            + "标准答案：" + standard_answer + "\n"
            + "训练前：" + before + "\n"
            + "训练后：" + after + "\n"
        )

# 10. 自动保存对比结果
output_file.parent.mkdir(exist_ok=True)

output_file.write_text(
    "\n".join(results),
    encoding="utf-8"
)

print("\n========== 测试完成 ==========")
print("测试问题数量：", len(results))
print("保存位置：", output_file)
