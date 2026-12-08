
import json
import faiss
import numpy as np

from pathlib import Path
from rag_embedding import EmbeddingModel

# 1. 设置文件路径
base_dir = Path(__file__).resolve().parent.parent

index_dir = base_dir / "09_rag" / "index"

source_file = index_dir / "knowledge_index.json"

if not source_file.is_file():
    raise SystemExit("请先构建原始知识索引")

# 2. 加载已有知识片段
chunks = json.loads(
    source_file.read_text(encoding="utf-8")
)

if not chunks:
    raise SystemExit("知识库为空")

print("知识片段数量：", len(chunks))

# 3. 加载Embedding模型
embedding = EmbeddingModel()

texts = [item["content"] for item in chunks]

# 4. 分批进行向量化
batches = []

for start in range(0, len(texts), 32):

    batch = texts[start:start + 32]

    batches.append(embedding.encode(batch))

vectors = np.ascontiguousarray(
    np.concatenate(batches, axis=0),
    dtype=np.float32
)

print("向量矩阵形状：", vectors.shape)

# 5. 创建FAISS向量索引
dimension = vectors.shape[1]

index = faiss.IndexFlatIP(dimension)

index.add(vectors)

# 6. 保存向量索引
faiss.write_index(
    index,
    str(index_dir / "knowledge.faiss")
)

# 7. 保存与向量对应的文本
(index_dir / "faiss_metadata.json").write_text(
    json.dumps(
        chunks,
        ensure_ascii=False,
        indent=4
    ),
    encoding="utf-8"
)

print("\n========== FAISS知识库构建完成 ==========")
print("向量维度：", dimension)
print("向量数量：", index.ntotal)
print("索引类型：IndexFlatIP")
print("保存目录：", index_dir)
