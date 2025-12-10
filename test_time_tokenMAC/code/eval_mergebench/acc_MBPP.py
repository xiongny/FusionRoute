from datasets import load_dataset, load_from_disk
import argparse
import json
from pathlib import Path
from tqdm import tqdm
import sys, os
import builtins
import re

# 获取当前文件的绝对路径 -> 上一级目录
parent_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.append(parent_dir)
from transfer_ma_llama3 import ARGS
import time
import random
import pickle
import torch
import numpy as np
import pdb
from gsm8k_utils import download_url, load_jsonl
from random import shuffle

np.random.seed(42)
torch.manual_seed(42)

parser = argparse.ArgumentParser()
parser.add_argument("--dataset", type=str, default="Dahoas/full-hh-rlhf")
parser.add_argument("--response_file", type=str, default="TBD")
args = parser.parse_args()
ANS_RE = re.compile(r"#### (\-?[0-9\.\,]+)")
def extract_answer_from_output(completion):
    match = ANS_RE.search(completion)
    if match:
        match_str = match.group(1).strip()
        match_str = match_str.replace(",", "")
        return match_str
    else:
        return INVALID_ANS
ANSWER_TRIGGER = "answer is:"
def extract(model_pred):
    
    model_pred = model_pred.lower()
    preds = model_pred.split(ANSWER_TRIGGER.lower())
    answer_flag = True if len(preds) > 1 else False
    if answer_flag:
        # Pick first answer with flag
        pred = preds[1]
    else:
        # Pick last number without flag
        pred = preds[-1]

    # 去掉逗号
    pred = pred.replace(",", "")

    # 支持整数/小数 以及 \frac{}{} / \dfrac{}{}
    matches = re.findall(r"-?\d+\.?\d*|\\d?frac\{[^{}]*\}\{[^{}]*\}", pred)

    if len(matches) == 0:
        return INVALID_ANS

    if answer_flag:
        pred = matches[0]   # 有 trigger，取第一个
    else:
        pred = matches[-1]  # 没有 trigger，取最后一个

    # 去掉末尾的句号
    if pred and pred[-1] == ".":
        pred = pred[:-1]

    return pred


def extract_boxed(s):
    ans_results = []
    i = 0
    while i < len(s):
        # 找到 \boxed{
        if s[i:i+7] == r'\boxed{':
            i += 7
            stack = 1   # 用栈记录大括号嵌套
            start = i
            while i < len(s) and stack > 0:
                if s[i] == '{':
                    stack += 1
                elif s[i] == '}':
                    stack -= 1
                i += 1
            # 提取最外层大括号内的内容
            ans_results.append(s[start:i-1])
        else:
            i += 1
    return ans_results

def convert_for_evaluation(gpt_completion):
    try:
        code_block: str = re.findall(f'```python\n(.*?)```', gpt_completion, re.DOTALL | re.IGNORECASE)[0]
        generation = code_block
    except Exception as ex:
        #print("Failed to extract codeblock:\n{}".format(gpt_completion))
        generation = ['INVALID']
    return generation

if args.dataset == "gsm8k":
    print("Running gsm8k")
    test_filepath = os.path.join("gsm8k_test.jsonl")
    if not os.path.exists(test_filepath):
        download_url(
            "https://raw.githubusercontent.com/openai/"
            "grade-school-math/2909d34ef28520753df82a2234c357259d254aa8/"
            "grade_school_math/data/test.jsonl",
            "./data",
        )
        os.rename(os.path.join("./data", "test.jsonl"), test_filepath)
    
    ds = load_jsonl(test_filepath, instruction="question", output="answer")
    #print("ds:", ds)
    test_ds = [item["instruction"] for item in ds]
    answer_ds = [extract_answer_from_output(item["output"]) for item in ds]
    print("test_ds:", test_ds[0])
    print("answer_ds:", answer_ds[2])
elif args.dataset == "MATH":
    print("Running MATH")
    ds = load_dataset("EleutherAI/hendrycks_math", 'counting_and_probability', split="test")
    #ds = ds["counting_and_probability"]
    test_ds = ds["problem"]
    sol_ds = ds["solution"]
    answer_ds = ds["solution"]
    print("answer_ds:", answer_ds[0])
    for i, item in enumerate(answer_ds):
        # matches = re.findall(r'\\boxed\{\s*(\\d?frac\{[^{}]*\}\{[^{}]*\}|[^{}]+?)\s*\}', item)
        # if matches: 
        #     candidate = matches[-1]
        #     candidate = candidate.replace(",\\!", "")
        #     answer_ds[i] = matches[-1]
        candidate = extract_boxed(item)
        if len(candidate) > 1:
            candidate = candidate[:1]
        candidate = str(candidate[0])
        candidate = candidate.replace(",\\!", "")
        candidate = candidate.replace("\$", "")
        candidate = candidate.replace("\\dfrac", "\\frac")
        answer_ds[i] = candidate
    print("test_ds:", test_ds[1])
elif args.dataset == "MBPP":
    print("Running MBPP")
    ds = load_dataset("Muennighoff/mbpp", split="test", trust_remote_code=True)
    test_ds = ds["text"]
    func_ds = []
    test_list_ds = ds["test_list"]
    for item in ds:
        code = item["code"]
        matches = re.findall(r'def\s+([a-zA-Z_]\w*)\s*\(', code)
        func_ds.append(str(matches[0])) if matches else func_ds.append("INVALID")
        print("func_ds:", matches[0])

    print("test_ds:", test_ds[0])
    print("len:", len(func_ds))

    # for i in range(200):
        
    #     print("answer_ds:", answer_ds[i])


ans_results = []
with open(args.response_file, "r", encoding="utf-8") as f:
    data = json.load(f)  # 整个文件是一个 list

ans_results = []
for item in data:
    response = item["response"]
    final_ans = convert_for_evaluation(response)
    #print("final_ans:", final_ans)
    try:
        func_name = re.findall(r'def\s+([a-zA-Z_]\w*)\s*\(', final_ans)[0]
    except Exception:
        func_name = "INVALID"
    #print("final_ans", final_ans, func_name)
    ans_results.append([final_ans, func_name])
    #print("func_name:", func_name)
pass_count = 0
for i, result in enumerate(ans_results[:500]):
    print("i:", i)
    if i == 182:
        print("ans_results:,",  ans_results)
    ans, func_name = ans_results[i]
    #print("ans, fnc_name:", ans, func_name)
    test_list = test_list_ds[i]
    for j, test in enumerate(test_list):
        test_list[j] = test.replace(func_ds[i], func_name)
    if not isinstance(ans, builtins.str) or ans.strip() == "" or func_name == "INVALID":
        print(f"Failed to define function {func_name}: ans is invalid")
        continue
    import signal

# 超时处理函数
    def handler(signum, frame):
        raise TimeoutError("Test timed out")
    #print("test")
    signal.signal(signal.SIGALRM, handler)
    try:
        signal.alarm(5)
        exec(ans)
        signal.alarm(0)
    
    except Exception as e:
        print(f"Failed to define function {func_name}: {e}")
        continue
    
    # 2. 执行测试
    
    all_passed = True 
    for test in test_list:
        
        try:
            signal.alarm(5)  # 设置 10 秒超时
            exec(test)
            signal.alarm(0)   # 清除闹钟
            print(f"Passed: {test}")
            #pass_count += 1
        except TimeoutError:
            print(f"Error: Test timed out -> {test}")
            all_passed = False
        except AssertionError:
            print(f"Failed: {test}")
            all_passed = False
        except Exception as e:
            print(f"Error in test '{test}': {e}")
            all_passed = False
    if all_passed:
        pass_count += 1
print("pass_count:", pass_count)
    
    
    




