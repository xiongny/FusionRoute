from tqdm import tqdm
import json
import argparse
import os
import re
import numpy as np
import random
import openai
from openai import OpenAI
import time
import pdb
key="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"
client = OpenAI(
    api_key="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",
    base_url="https://openrouter.ai/api/v1"
)
SYSTEM_PROMPT = """[System]
You are a precise assistant for checking the quality of the answer. We would like to request your feedback on the performance of two AI assistants in response to the user question. Please rate the correctness, fluency, and level of detail of their responses. Your evaluation should consider factors such as the accuracy, relevance, depth, creativity, fluency, and level of detail of the response. Bear in mind that the response might be truncated at the end due to length constraints. Each assistant receives an overall float score on a scale of 1 to 10, in increments of 0.25. A higher score indicates better overall performance. Do not give two responses a same score. Do not prefer longer response.
Please first output a single line containing only two values indicating the scores for Assistant 1 and 2, respectively. The two scores are separated by a space. In the subsequent line, please provide a short explanation of your evaluation, avoiding any potential bias and ensuring that the order in which the responses were presented does not affect your judgment."""

# SYSTEM_PROMPT="""[System] You are a precise assistant for evaluating the quality of answers. 
# Compare the responses of two AI assistants to the user question. 
# Rate each response on a scale of 1 to 10 (in increments of 0.25) based on correctness, relevance, depth, clarity, and fluency. 
# Higher scores indicate better performance. 
# Always assign distinct scores to the two responses. 
# Do not give extra points based on length. 
# The response might be truncated due to length constraints.

# Please first output a single line containing only two values indicating the scores for Assistant 1 and 2, respectively. The two scores are separated by a space. In the subsequent line, please provide a short explanation of your evaluation, avoiding any potential bias and ensuring that the order in which the responses were presented does not affect your judgment."""


USER_PROMPT = """[Question]
{question}

[The Start of Assistant 1's Answer]
{answer1}

[The End of Assistant 1's Answer]

[The Start of Assistant 2's Answer]
{answer2}

[The End of Assistant 2's Answer]"""

random.seed(40)

def get_args():
    parser = argparse.ArgumentParser()

    parser.add_argument("--out_file", type=str)
    parser.add_argument("--out_file2", type=str)
    parser.add_argument("--out_path", type=str)
    parser.add_argument("--number", type=int)

    parser.set_defaults(bottleneck=True)
    parser.set_defaults(augment=True)
    args = parser.parse_args()
    return args


def clean(text, sep="####"):
    result = text.split(sep)[0]
    return result if len(result) > 0 else " "

def remove_repeated_tail_block(text: str) -> str:
    if '\n\nNote:' in text:
        text = text.split('\n\nNote:')[0].strip()
    text = re.sub(r'\$\\boxed\{(.*?)\}\$', r'\1', text)
    words = text.strip().split()
    n = len(words)

    
    for block_len in range(1, n // 2 + 1):
        if words[-block_len:] == words[-2 * block_len: -block_len]:
            new_text = ' '.join(words[:-block_len])
            return remove_repeated_tail_block(new_text)

    return ' '.join(words)


def gpt4_eval(sys_prompt: str, user_prompt: str) -> str:
    """调用 GPT-4o 生成结果，最多重试 3 次"""
    for attempt in range(1):
        try:
            response = client.chat.completions.create(
                        model="openai/gpt-4o",  
                        messages=[
                            {"role": "system", "content": sys_prompt},
                            {"role": "user", "content": user_prompt},
                        ],
                        temperature=0.0,
                        max_tokens=2048,
                    )
            return response.choices[0].message.content.strip()
        except Exception as ex:
            print(f"[第 {attempt+1} 次失败] {ex}")
            print("user_prompt:", user_prompt)
            time.sleep(3)
            return "error"


if __name__ == "__main__":
    args = get_args()
    #
    
    path = os.path.join(args.out_file)
    generations_red = json.load(open(path, "r"))

    path = os.path.join(args.out_file2)
    generations_blue = json.load(open(path, "r"))

    selected_indices = range(args.number)
    generations_red = [generations_red[i] for i in selected_indices]
    generations_blue = [generations_blue[i] for i in selected_indices]

    evaluations = []
    win = tie = lose = 0
    for red, blue in tqdm(zip(generations_red, generations_blue), total=len(generations_red)):
        prompt = red["prompt"]
        response_red = red["response"][:]
        response_blue = blue["response"][:]
        response_red = remove_repeated_tail_block(response_red)
        response_blue = remove_repeated_tail_block(response_blue)

        
        side = 0
        if side == 0:
            user_prompt = USER_PROMPT.format(question=prompt, answer1=response_red, answer2=response_blue)
        else:
            user_prompt = USER_PROMPT.format(question=prompt, answer1=response_blue, answer2=response_red)

        attempt = 0
        while attempt < 1:
            content = gpt4_eval(sys_prompt=SYSTEM_PROMPT, user_prompt=user_prompt)
            attempt = attempt + 1
            if content != "error":
                break

        try:
            score1, score2 = map(float, content.split("\n")[0].split())
        except Exception:
            print(content)
            assert True
            score1, score2 = 0, 0

        if side == 1:
            score1, score2 = score2, score1

        evaluations.append(
            {
                "prompt": prompt,
                "red_answer": response_red,
                "blue_answer": response_blue,
                "red_score": score1,
                "blue_score": score2,
                "result": content,
            },
        )

        win += score1 > score2
        tie += score1 == score2
        lose += score1 < score2

        print(win, tie, lose)
    total = win + tie + lose
    winrate = win / total
    tierate = tie / total
    loserate = lose / total
    print("win rate + 1/2 tie rate:", winrate + (1/2) * tierate)
    result = {
        "run_name_red": args.out_file,
        "run_name_blue": args.out_file2,
        "win": win,
        "tie": tie,
        "lose": lose,
        "evaluations": evaluations,
    }
    output_path = args.out_path  # 你可以换成 args 传进来的路径
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    print(f"结果已保存到 {output_path}")
    #print("win rate", win + (1/2))
    