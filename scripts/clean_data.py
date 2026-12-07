
from pathlib import Path

# 1. 获取项目根目录
base_dir = Path(__file__).resolve().parent.parent

# 2. 设置原始数据文件夹
raw_dir = base_dir / "01_raw_data"

# 3. 设置清洗后的数据文件夹
clean_dir = base_dir / "02_clean_data"

# 4. 创建输出文件夹
clean_dir.mkdir(exist_ok=True)

# 5. 查找所有TXT原始数据
files = sorted(raw_dir.glob("*.txt"))

# 6. 创建数据列表和去重集合
clean_data = []
seen = set()

# 7. 初始化统计变量
total_lines = 0
empty_count = 0
duplicate_count = 0
title_count = 0

# 指定需要删除的标题
titles = {"纹身针行业基础知识"}

print("========== 数据清洗开始 ==========")
print("原始文件数量：", len(files))

if not files:
    raise SystemExit("没有找到TXT原始数据文件")

# 8. 逐个读取原始文件
for file in files:

    print("正在处理：", file.name)

    content = file.read_text(encoding="utf-8-sig")

    # 按行分割
    lines = content.splitlines()

    for line in lines:

        total_lines += 1

        # 删除首尾空格
        line = line.strip()

        # 删除空行
        if not line:
            empty_count += 1
            continue

        # 删除指定标题
        if line in titles:
            title_count += 1
            continue

        # 删除重复内容
        if line in seen:
            duplicate_count += 1
            continue

        # 保存有效数据
        seen.add(line)
        clean_data.append(line)

# 9. 保存清洗后的数据
output_file = clean_dir / "clean_knowledge.txt"

output_file.write_text(
    "\n".join(clean_data),
    encoding="utf-8"
)

# 10. 输出清洗报告
print("\n========== 清洗报告 ==========")
print("原始数据行数：", total_lines)
print("删除空行数量：", empty_count)
print("删除标题数量：", title_count)
print("删除重复数量：", duplicate_count)
print("有效数据数量：", len(clean_data))
print("保存位置：", output_file)
print("数据清洗完成")
