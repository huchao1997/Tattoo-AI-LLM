
import json
from pathlib import Path

# ==============================
# 1. 设置项目路径
# ==============================

base_dir = Path(__file__).resolve().parent.parent

raw_file = (
    base_dir / "01_raw_data" / "V2"
    / "industry_knowledge.txt"
)

label_file = (
    base_dir / "02_clean_data" / "V2"
    / "qa_labels.txt"
)

clean_dir = base_dir / "02_clean_data" / "V2"
dataset_dir = base_dir / "03_dataset" / "V2"
report_dir = base_dir / "07_evaluation" / "V2"

for folder in [clean_dir, dataset_dir, report_dir]:
    folder.mkdir(parents=True, exist_ok=True)

# ==============================
# 2. 检查原始文件
# ==============================

for file in [raw_file, label_file]:
    if not file.is_file():
        raise SystemExit(f"文件不存在：{file}")

print("========== V2数据处理开始 ==========")

# ==============================
# 3. 清洗原始数据
# ==============================

raw_lines = raw_file.read_text(
    encoding="utf-8-sig"
).splitlines()

knowledge = []
seen = set()

for line in raw_lines:

    line = line.strip()

    if not line:
        continue

    if line == "纹身针专业知识V2":
        continue

    if line in seen:
        continue

    seen.add(line)
    knowledge.append(line)

clean_file = clean_dir / "clean_knowledge.txt"

clean_file.write_text(
    "\n".join(knowledge),
    encoding="utf-8"
)

print("原始行数：", len(raw_lines))
print("有效知识数量：", len(knowledge))

# ==============================
# 4. 读取人工标注问答
# ==============================

label_lines = label_file.read_text(
    encoding="utf-8-sig"
).splitlines()

dataset = []
errors = []
seen_questions = set()
used_knowledge = set()

# ==============================
# 5. 自动检查数据质量
# ==============================

for number, line in enumerate(label_lines, start=1):

    line = line.strip()

    if not line:
        continue

    if line.count("|") != 1:
        errors.append(f"第{number}行：分隔符错误")
        continue

    question, answer = line.split("|", 1)

    question = question.strip()
    answer = answer.strip()

    if not question or not answer:
        errors.append(f"第{number}行：问题或答案为空")
        continue

    if question in seen_questions:
        errors.append(f"第{number}行：问题重复")
        continue

    if answer not in seen:
        errors.append(f"第{number}行：答案未匹配原始知识")
        continue

    seen_questions.add(question)
    used_knowledge.add(answer)

    dataset.append({
        "instruction": question,
        "input": "",
        "output": answer
    })

    print("检查通过：", question)

# ==============================
# 6. 计算数据质量统计
# ==============================

total = len(dataset) + len(errors)

pass_rate = (
    len(dataset) / total * 100
    if total else 0
)

coverage = (
    len(used_knowledge) / len(knowledge) * 100
    if knowledge else 0
)

report = {
    "原始知识数量": len(knowledge),
    "有效问答数量": len(dataset),
    "无效问答数量": len(errors),
    "格式检查通过率": round(pass_rate, 2),
    "原始知识覆盖率": round(coverage, 2),
    "错误详情": errors,
    "未标注知识": [
        item for item in knowledge
        if item not in used_knowledge
    ]
}

# ==============================
# 7. 保存质量检查报告
# ==============================

report_file = report_dir / "data_quality_report.json"

report_file.write_text(
    json.dumps(
        report,
        ensure_ascii=False,
        indent=4
    ),
    encoding="utf-8"
)

print("\n========== 数据质量报告 ==========")

for key, value in report.items():
    print(key, "：", value)

if errors or not dataset:
    raise SystemExit(
        "数据检查未通过，请先修复错误"
    )

# ==============================
# 8. 生成正式JSON格式文件
# ==============================

output_file = dataset_dir / "tattoo_dataset_v2.json"

output_file.write_text(
    json.dumps(
        dataset,
        ensure_ascii=False,
        indent=4
    ),
    encoding="utf-8"
)

print("\n========== 处理完成 ==========")
print("数据集位置：", output_file)
print("质量报告位置：", report_file)
