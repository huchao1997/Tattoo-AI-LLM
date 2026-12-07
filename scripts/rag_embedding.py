
import torch
import numpy as np

from pathlib import Path
from transformers import AutoTokenizer, AutoModel

# 1. 模型路径
base_dir = Path(__file__).resolve().parent.parent

model_path = (
    base_dir / "04_models"
    / "bge-small-zh-v1.5"
)

# 2. 封装Embedding模型
class EmbeddingModel:

    def __init__(self):

        self.device = (
            "cuda:0"
            if torch.cuda.is_available()
            else "cpu"
        )

        print("Embedding计算设备：", self.device)

        self.tokenizer = AutoTokenizer.from_pretrained(
            str(model_path),
            local_files_only=True
        )

        self.model = AutoModel.from_pretrained(
            str(model_path),
            local_files_only=True
        ).to(self.device)

        self.model.eval()

    # 3. 将文本转换为向量
    def encode(self, texts, is_query=False):

        if is_query:
            texts = [
                "为这个句子生成表示以用于检索相关文章：" + text
                for text in texts
            ]

        inputs = self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=512,
            return_tensors="pt"
        ).to(self.device)

        with torch.inference_mode():

            outputs = self.model(**inputs)

            vectors = outputs.last_hidden_state[:, 0]

            vectors = torch.nn.functional.normalize(
                vectors,
                p=2,
                dim=1
            )

        return np.ascontiguousarray(
            vectors.cpu().numpy(),
            dtype=np.float32
        )

# 4. 运行向量化实验
if __name__ == "__main__":

    embedding = EmbeddingModel()

    question = "哪种纹身针适合勾线？"

    documents = [
        "RL是Round Liner的缩写，主要用于线条勾勒。",
        "RS通常用于小面积上色和打雾。",
        "采购产品需要确认订单数量。",
        "火星围绕太阳公转。"
    ]

    query_vector = embedding.encode(
        [question],
        is_query=True
    )

    doc_vectors = embedding.encode(documents)

    print("\n========== 向量化实验 ==========")

    print("用户问题：", question)
    print("问题向量形状：", query_vector.shape)
    print("文档向量形状：", doc_vectors.shape)

    print("\n向量前10个数字：")
    print(query_vector[0][:10])

    # 5. 计算余弦相似度
    scores = doc_vectors @ query_vector[0]

    order = np.argsort(scores)[::-1]

    print("\n========== 语义相似度 ==========")

    for i in order:

        print("文本：", documents[i])
        print("相似度：", round(float(scores[i]), 4))
        print()

    print("Embedding实验完成")
