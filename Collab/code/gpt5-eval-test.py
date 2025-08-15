from openai import OpenAI
import time

# 确保你已经在环境变量里 export OPENAI_API_KEY
client = OpenAI(
    api_key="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",
    base_url="https://openrouter.ai/api/v1"
)

def gpt5_eval(sys_prompt: str, user_prompt: str, max_retries: int = 3) -> str:
    """
    调用 GPT-5 对 winrate 或其他内容进行评估
    sys_prompt: 系统指令
    user_prompt: 用户输入或数据
    max_retries: 遇到网络或 API 错误时重试次数
    """
    for attempt in range(max_retries):
        try:
            response = client.chat.completions.create(
                model="gpt-5",  # 假设 GPT-5 可用
                messages=[
                    {"role": "system", "content": sys_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=0.0,  # 评估 winrate 建议 deterministic
                max_tokens=512,
            )
            # 返回 GPT-5 的文本结果
            return response.choices[0].message.content.strip()
        except Exception as ex:
            print(f"[第 {attempt+1} 次调用失败] {ex}")
            time.sleep(2)
    return "error"


# -----------------------
# 示例用法：
sys_prompt = "Hello World"
user_prompt = "HAHAHAHAHA"

result = gpt5_eval(sys_prompt, user_prompt)
print("GPT-5 评估结果：", result)