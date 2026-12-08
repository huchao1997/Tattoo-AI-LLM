
import json
from pathlib import Path

# 1. 设置项目目录
base_dir = Path(__file__).resolve().parent.parent

documents_dir = base_dir / "09_rag" / "documents"
index_dir = base_dir / "09_rag" / "index"

index_dir.mkdir(parents=True, exist_ok=True)

# 2. 设置知识片段最大长度
chunk_size = 300
overlap = 50

# 3. 查找全部TXT文件
files = sorted(documents_dir.rglob("*.txt"))

if not files:
    raise SystemExit("知识库中没有TXT文件")

chunks = []

print("========== 企业知识库构建 ==========")
print("文档数量：", len(files))

# 4. 逐个读取文档
for file in files:

    print("正在处理：", file.name)

    text = file.read_text(encoding="utf-8-sig")

    # 5. 删除空行
    lines = [
        line.strip()
        for line in text.splitlines()
        if line.strip()
    ]

    # 6. 将每段文字切分
    for line_number, line in enumerate(lines, start=1):

        if line == "纹身针专业知识V2":
            continue

        start = 0

        while start < len(line):

            content = line[start:start + chunk_size]

            chunks.append({
                "id": len(chunks) + 1,
                "source": str(
                    file.relative_to(documents_dir)
                ),
                "paragraph": line_number,
                "content": content
            })

            if start + chunk_size >= len(line):
                break

            start += chunk_size - overlap

# 7. 检查知识库是否为空
if not chunks:
    raise SystemExit("没有有效知识片段")

# 8. 保存知识库索引
output_file = index_dir / "knowledge_index.json"

output_file.write_text(
    json.dumps(
        chunks,
        ensure_ascii=False,
        indent=4
    ),
    encoding="utf-8"
)

print("\n========== 知识库构建完成 ==========")
print("文档数量：", len(files))
print("知识片段数量：", len(chunks))
print("索引保存位置：", output_file)
