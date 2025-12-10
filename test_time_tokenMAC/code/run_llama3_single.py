from transformers import Trainer, TrainingArguments
import torch
from torch.nn import functional as F
from datasets import load_dataset, load_from_disk, Dataset
from transformers import AutoTokenizer, AutoModelForCausalLM
import argparse
import json
import gc
from pathlib import Path
from tqdm import tqdm
from transfer_ma_llama3 import ARGS
import time
import random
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
if dataset == "ultrafeedback":
    print("Running ultrafeedback")
    ds = load_dataset("openbmb/UltraFeedback", split="train")
    ds_sample = ds.shuffle(seed=42).select(range(500))
    test_ds = ds_sample["instruction"]
    test_ds = ["Below is an instruction that describes a task, Write a response that appropriately completes the request. \n\nInstruction: " + txt+ "\n\nAssistant:"  for txt in test_ds]
    


# random.shuffle(test_ds)
test_ds = test_ds[:500]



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

