
import json
import random
from pathlib import Path

# 1. 获取数据集目录
base_dir = Path(__file__).resolve().parent.parent
data_dir = base_dir / "03_dataset"

# 2. 读取之前制作的JSON数据集
input_file = data_dir / "tattoo_dataset.json"

with input_file.open("r", encoding="utf-8-sig") as f:
    dataset = json.load(f)

print("========== 数据质量检查 ==========")

if not isinstance(dataset, list):
    raise SystemExit("数据集必须是JSON列表")

print("原始数据数量：", len(dataset))

# 3. 检查数据质量
seen = set()
errors = []

for i, item in enumerate(dataset, start=1):

    if not isinstance(item, dict):
        errors.append(f"第{i}条不是字典")
        continue

    required = ["instruction", "input", "output"]

    if any(key not in item for key in required):
        errors.append(f"第{i}条缺少必要字段")
        continue

    if not all(isinstance(item[key], str) for key in required):
        errors.append(f"第{i}条字段类型错误")
        continue

    question = item["instruction"].strip()
    answer = item["output"].strip()

    if not question or not answer:
        errors.append(f"第{i}条存在空问题或答案")
        continue

    if question in seen:
        errors.append(f"第{i}条问题重复")
        continue

    seen.add(question)

# 4. 如果存在错误，停止划分
if errors:
    for error in errors:
        print(error)
    raise SystemExit("数据质量检查失败")

if len(dataset) < 10:
    raise SystemExit("本次实验至少需要10条数据")

print("数据格式检查通过")
print("有效数据数量：", len(dataset))

# 5. 随机打乱数据
random.seed(42)
random.shuffle(dataset)

# 6. 计算划分数量
total = len(dataset)
train_count = int(total * 0.8)
val_count = int(total * 0.1)

# 7. 划分三个独立数据集
train_data = dataset[:train_count]

val_data = dataset[
    train_count:train_count + val_count
]

test_data = dataset[
    train_count + val_count:
]

# 8. 保存数据集
def save_dataset(filename, data):

    path = data_dir / filename

    with path.open("w", encoding="utf-8") as f:
        json.dump(
            data,
            f,
            ensure_ascii=False,
            indent=4
        )

    print(filename, "数量：", len(data))

print("\n========== 数据集划分 ==========")

save_dataset("tattoo_train.json", train_data)
save_dataset("tattoo_val.json", val_data)
save_dataset("tattoo_test.json", test_data)

print("\n全部数据集划分完成")
print("保存目录：", data_dir)
