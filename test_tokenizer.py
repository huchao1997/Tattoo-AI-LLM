
from transformers import AutoTokenizer

# 1. 指定本地分词器位置
model_path = "/mnt/d/My_LLM/04_models/Qwen2.5-3B-Instruct"

print("正在加载本地Qwen分词器")

# 2. 从本地加载，不再访问Hugging Face
tokenizer = AutoTokenizer.from_pretrained(
    model_path,
    local_files_only=True
)

print("分词器加载成功")

# 3. 设置测试文字
text = "你好，我正在学习大模型训练？"

# 4. 文字分词
tokens = tokenizer.tokenize(text)

# 5. 文字转换为数字编号
token_ids = tokenizer.encode(
    text,
    add_special_tokens=False
)

# 6. 数字还原成文字
decoded_text = tokenizer.decode(token_ids)

# 7. 打印测试结果
print("\n========== Tokenizer测试 ==========")

print("原始文字：", text)
print("分词结果：", tokens)
print("Token编号：", token_ids)
print("Token数量：", len(token_ids))
print("分词器长度：", len(tokenizer))
print("解码结果：", decoded_text)
print("文字还原是否一致：", text == decoded_text)

print("\nTokenizer测试完成")
