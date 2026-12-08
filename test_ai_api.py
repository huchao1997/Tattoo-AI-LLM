
import requests

# 1. 大模型API地址
url = "http://127.0.0.1:7892/chat"

# 2. 准备发送的数据
data = {
    "question": "客户想做OEM贴牌生产，需要确认什么？",
    "max_new_tokens": 256
}

# 3. 发送HTTP请求
print("正在调用自己的AI大模型...")

try:

    response = requests.post(
        url,
        json=data,
        timeout=120
    )

    response.raise_for_status()

    # 4. 读取JSON回答
    result = response.json()

    print("\n========== API调用结果 ==========")

    print("模型名称：", result["model"])
    print("用户问题：", result["question"])
    print("AI回答：", result["answer"])
    print("输入Token：", result["input_tokens"])
    print("输出Token：", result["output_tokens"])
    print("生成耗时：", result["generation_seconds"], "秒")
    print("生成速度：", result["tokens_per_second"], "Token/s")

except requests.RequestException as e:

    print("API调用失败：", e)

print("\n测试结束")
