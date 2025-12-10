from transformers import Trainer, TrainingArguments
import torch
from torch.nn import functional as F
from datasets import load_dataset, load_from_disk, Dataset
from transformers import AutoTokenizer, AutoModelForCausalLM
import sys, os

# 获取当前文件的绝对路径 -> 上一级目录
parent_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.append(parent_dir)
import argparse
import json
import gc
from pathlib import Path
from tqdm import tqdm
from transfer_ma_llama3 import ARGS
import time
import random
from gsm8k_utils import download_url, load_jsonl
import pickle
from router import Router
import torch
import os
import numpy as np
import pdb
from random import shuffle
from peft import PeftModel, PeftConfig

os.environ["HF_home"] = "/fsx/nuoyax/hf_home"

def create_attention_mask(seq_len, bsz=1):
    return torch.ones((bsz, seq_len))

parser = argparse.ArgumentParser()
parser.add_argument("--dataset", type=str, required=True, help="Dataset name or path")
parser.add_argument("--model", type=str)
parser.add_argument("--tokenizer_path", type=str)
parser.add_argument("--output_path", type=str, required=True, help="Where to save processed dataset")
args = parser.parse_args()

dataset = args.dataset
random.seed(42)
np.random.seed(42)
torch.manual_seed(42)

if dataset == "perfectblend":
    print("Running perfectblend")
    ds = load_from_disk("/fsx/nuoyax/dataset/pb_train")
    
    
    train_ds = ds["train"]
    train_ds = train_ds.filter(lambda example: len(example["text"]) <= 1024)
    test_ds = ds["test"]
    #test_ds = test_ds.filter(lambda example: len(example["text"]) <= 1024)
    test_ds = test_ds["prompt"]

if dataset == "openhermes":
    print("Running openhermes")
    ds = load_from_disk("/fsx/nuoyax/dataset/openhermes_format")
    
    
    train_ds = ds["train"]
    #train_ds = train_ds.filter(lambda example: len(example["text"]) <= 1024)
    test_ds = ds["test"]
    #test_ds = test_ds.filter(lambda example: len(example["text"]) <= 1024)
    test_ds = test_ds["prompt"]

elif dataset == "gsm8k":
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
    answer_ds = [item["output"] for item in ds]
    print("test_ds:", test_ds[0])
    print("answer_ds:", answer_ds[0])
elif dataset == "MATH":
    print("Running MATH")
    ds = load_dataset("EleutherAI/hendrycks_math", 'counting_and_probability', split="test")
    #ds = ds["counting_and_probability"]
    test_ds = ds["problem"]
    print("test_ds:", test_ds[0])
elif dataset == "MBPP":
    print("Running MBPP")
    ds = load_dataset("Muennighoff/mbpp", split="test", trust_remote_code=True)
    test_ds = ds["text"]
    print("test_ds:", test_ds[0])
elif args.dataset == "humaneval":
    print("Running humaneval")
    ds = load_dataset("openai/openai_humaneval", split="test", trust_remote_code=True)
    test_ds = ds["prompt"]
    print("test_ds:", test_ds[0])
elif args.dataset == "Ifeval":
    print("Running Ifeval")
    ds = load_dataset("google/IFEval", split="train")
    def filter_fn(example):
    # 如果列表里有 "length_constraints"，就不要
        return all("length_constraints" not in instr for instr in example["instruction_id_list"])
    ds = ds.filter(filter_fn)
    print("length:", len(ds))
    test_ds = ds["prompt"]
    # output_file = "ifeval_filtered.jsonl"
    # ds.to_json(output_file, orient="records", lines=True, force_ascii=False)
    # print(f"Dataset saved to {output_file}")
    print("test_ds:", test_ds[0])



# random.shuffle(test_ds)
test_ds = test_ds[:400]
all_prompts = [
        "Below is an instruction that describes a task, Write a response that appropriately completes the request. \n\nInstruction: " + row + "\n\nAssistant: " 
        for row in test_ds
    ]
test_ds = all_prompts
print("current_prompt:", test_ds[0])

#path="/fsx/nuoyax/checkpoints/openhermes_format/dpo/llama3.2-1B-dpo-HH-epoch_1-beta_0.1-lr_1e-5-bs_32/final_checkpoint"
#path = "/fsx/nuoyax/checkpoints/openhermes_format/dpo/llama3.2-3B-dpo-HH-epoch_1-beta_0.1-lr_1e-5-bs_32/final_checkpoint"
path = args.model


#path="MergeBench/Llama-3.1-8B-Instruct_math"
tokenizer_path = args.tokenizer_path
#tokenizer_path = "allenai/Llama-3.1-Tulu-3.1-8B"
#truncated_ds = random.sample(test_ds, end_idx)

print(f"{len(test_ds)=}")

# config = PeftConfig.from_pretrained(path)

# base_model = AutoModelForCausalLM.from_pretrained(
#     tokenizer_path,
#     torch_dtype=torch.bfloat16,
#     device_map="auto",  # 或者 .cuda() 具体看你的设备
# )
# model = PeftModel.from_pretrained(base_model, path)
model = AutoModelForCausalLM.from_pretrained(path, torch_dtype=torch.bfloat16).cuda()
tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, use_fast=False)
data = []
for i, prompt in tqdm(enumerate(test_ds)):
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

    
    # 生成
    outputs = model.generate(
        **inputs,
        max_new_tokens=400,
        do_sample=False,
        num_return_sequences=1,
    )



    # 解码为文本
    decoded = tokenizer.decode(outputs[0], skip_special_tokens=True)
    #print(decoded)
    generated_text = decoded[len(prompt):].lstrip()
    data.append({"id": i, "prompt": prompt, "response": generated_text,})
    #print(data)
    with open(Path(args.output_path), "w") as outfile:
            json.dump(data, outfile, ensure_ascii=False)
    #print(decoded)

