
import json
from pathlib import Path

# 1. 获取项目根目录
base_dir = Path(__file__).resolve().parent.parent

# 2. 指定人工标注文件
input_file = base_dir / "02_clean_data" / "qa_labels.txt"

# 3. 指定清洗后的原始知识文件
knowledge_file = base_dir / "02_clean_data" / "clean_knowledge.txt"

# 4. 设置数据集保存目录
output_dir = base_dir / "03_dataset"
output_dir.mkdir(exist_ok=True)

# 5. 读取人工标注数据
lines = input_file.read_text(
    encoding="utf-8-sig"
).splitlines()

# 6. 读取清洗后的知识
knowledge = set(
    knowledge_file.read_text(
        encoding="utf-8-sig"
    ).splitlines()
)

dataset = []
seen = set()
invalid_count = 0

print("========== 开始制作数据集 ==========")

# 7. 逐行处理问答数据
for line in lines:

    line = line.strip()

    if not line:
        continue

    # 检查分隔符
    if "|" not in line:
        invalid_count += 1
        continue

    # 分离问题和答案
    question, answer = line.split("|", 1)

    question = question.strip()
    answer = answer.strip()

    # 检查问题和答案是否为空
    if not question or not answer:
        invalid_count += 1
        continue

    # 检查答案是否来自清洗后的知识
    if answer not in knowledge:
        print("答案需要人工核对：", answer)
        invalid_count += 1
        continue

    # 删除重复问题
    if question in seen:
        invalid_count += 1
        continue

    seen.add(question)

    # 转换成Alpaca数据格式
    item = {
        "instruction": question,
        "input": "",
        "output": answer
    }

    dataset.append(item)

    print("标注成功：", question)

# 8. 确认存在有效数据
if not dataset:
    raise SystemExit("没有有效的训练数据")

# 9. 保存JSON训练数据集
output_file = output_dir / "tattoo_dataset.json"

with output_file.open("w", encoding="utf-8") as f:

    json.dump(
        dataset,
        f,
        ensure_ascii=False,
        indent=4
    )

# 10. 输出报告
print("\n========== 数据集制作报告 ==========")
print("有效问答数量：", len(dataset))
print("无效数据数量：", invalid_count)
print("数据集保存位置：", output_file)
print("JSON数据集制作完成")
