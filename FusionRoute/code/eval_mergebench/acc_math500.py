from datasets import load_dataset, load_from_disk
import argparse
import json
from pathlib import Path
from tqdm import tqdm
import sys, os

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
        return '0'

    if answer_flag:
        pred = matches[0]   # 有 trigger，取第一个
    else:
        pred = matches[-1]  # 没有 trigger，取最后一个

    # 去掉末尾的句号
    if pred and pred[-1] == ".":
        pred = pred[:-1]

    return pred


def extract_boxed(s):
    results = []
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
            results.append(s[start:i-1])
        else:
            i += 1
    return results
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
    answer_ds = ds["solution"][:]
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
    # for i in range(200):
elif args.dataset == "MATH500":
    ds = load_dataset("HuggingFaceH4/MATH-500", split="test")
    answer_ds = list(ds["answer"])
    print("answer_ds:", answer_ds[0])
    #print("test_ds:", test_ds[0])
    for i, item in enumerate(answer_ds):
        candidate = str(item)
        candidate = candidate.replace(" ", "")
        candidate = candidate.replace("\\left", "")
        candidate = candidate.replace("\\right", "")
        candidate = candidate.replace("^\circ", "")
        candidate = candidate.replace("\$", "")
        candidate = candidate.replace(",\!", "")
        candidate = candidate.replace("\\dfrac", "\\frac")
        answer_ds[i] = candidate
    
        
    #     print("answer_ds:", answer_ds[i])


results = []
with open(args.response_file, "r", encoding="utf-8") as f:
    data = json.load(f)  # 整个文件是一个 list

results = []
for item in data:
    response = item["response"]
    final_ans = extract(response)
    # num = float(final_ans)
    if final_ans.replace('.', '', 1).isdigit():
        num = float(final_ans)
        if num.is_integer():  # 判断是否是整数
            final_ans = str(int(num))
        else:
            final_ans = str(num)

    results.append(final_ans)
count = 0
if args.dataset == "gsm8k":
    leng = len(results)
else:
    leng = 500

for i in range(leng):
    print("i:", i)
    print(len(results))
    if results[i].replace(" ", "") == answer_ds[i].replace(" ", ""):
        
        count += 1
    else:
        print("result:", data[i]["response"])
        print("answer_ds:",  answer_ds[i])
print("count:", count)


