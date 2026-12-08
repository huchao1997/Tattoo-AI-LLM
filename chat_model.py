
import sys
import torch
from pathlib import Path
from datetime import datetime
from transformers import AutoTokenizer
from transformers import AutoModelForCausalLM
from transformers import GenerationConfig

# 1. 项目路径
base_dir = Path(__file__).resolve().parent.parent

model_path = base_dir / "04_models" / "Qwen2.5-3B-Instruct"

output_dir = base_dir / "07_evaluation"
output_dir.mkdir(exist_ok=True)

output_file = output_dir / "before_training.txt"

# 2. 检查显卡
if not torch.cuda.is_available():
    raise SystemExit("CUDA不可用")

print("当前显卡：", torch.cuda.get_device_name(0))

# 3. 加载分词器
print("正在加载本地分词器...")

tokenizer = AutoTokenizer.from_pretrained(
    str(model_path),
    local_files_only=True
)

# 4. 加载大模型
print("正在加载本地大模型...")

model = AutoModelForCausalLM.from_pretrained(
    str(model_path),
    dtype=torch.bfloat16,
    device_map="cuda:0",
    local_files_only=True
)

model.eval()

print("大模型加载成功")

print(
    "模型已使用显存：",
    round(torch.cuda.memory_allocated() / 1024**3, 2),
    "GB"
)

# 5. 设置生成参数
generation_config = GenerationConfig(
    max_new_tokens=256,
    do_sample=False,
    eos_token_id=model.generation_config.eos_token_id,
    pad_token_id=tokenizer.pad_token_id
)

# 6. 设置固定测试问题
questions = [
    "RL纹身针是什么？有什么用途？",
    "RS纹身针有什么用途？",
    "采购纹身针需要确认哪些参数？",
    "客户定制产品需要确认哪些信息？",
    "如果客户没有提供产品规格，应该如何处理？"
]

# 7. AI回答函数
def ask_model(question):

    # 检查字符编码是否合法
    question.encode("utf-8", errors="strict")

    messages = [
        {
            "role": "user",
            "content": question
        }
    ]

    # 直接使用对话模板完成分词
    inputs = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt"
    )

    inputs = inputs.to("cuda:0")

    # GPU推理
    with torch.inference_mode():
        outputs = model.generate(
            **inputs,
            generation_config=generation_config
        )

    # 提取模型生成的答案
    new_tokens = outputs[0][
        inputs["input_ids"].shape[1]:
    ]

    answer = tokenizer.decode(
        new_tokens,
        skip_special_tokens=True
    )

    return answer

# 8. 保存回答
def save_answer(question, answer):

    with output_file.open("a", encoding="utf-8") as f:

        f.write("\n" + "=" * 50 + "\n")
        f.write(str(datetime.now()) + "\n")
        f.write("模型：原始Qwen2.5-3B-Instruct\n")
        f.write("问题：" + question + "\n")
        f.write("回答：" + answer + "\n")

# 9. 执行单个测试
def run_question(question):

    try:

        print("\n问题：", question)

        answer = ask_model(question)

        print("\nAI回答：", answer)

        save_answer(question, answer)

        print("\n回答已保存")

    except UnicodeError:
        print("输入存在异常字符，请使用数字选题。")

    except Exception as e:
        print("本次回答失败：", type(e).__name__, str(e))
        print("程序可以继续运行。")

# 10. 显示操作菜单
while True:

    print("\n========== 本地AI聊天系统 ==========")

    for i, question in enumerate(questions, start=1):
        print(f"{i}. {question}")

    print("6. 自动测试以上全部问题")
    print("7. 自定义问题")
    print("0. 退出程序")

    try:
        choice = input("\n请选择功能：").strip()

        if choice == "0":
            break

        elif choice in ["1", "2", "3", "4", "5"]:
            run_question(questions[int(choice) - 1])

        elif choice == "6":
            for question in questions:
                run_question(question)

            print("\n全部测试结束")
            print("结果保存位置：", output_file)

        elif choice == "7":
            question = input("请输入问题：").strip()

            if question:
                run_question(question)

        else:
            print("请输入0至7之间的数字")

    except (EOFError, KeyboardInterrupt):
        break

    except UnicodeError:
        print("输入编码异常，请重新输入数字。")

print("聊天程序已退出")
