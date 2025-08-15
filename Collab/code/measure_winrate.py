from transformers import AutoTokenizer, AutoModelForSequenceClassification, LlamaTokenizer, LlamaForSequenceClassification, AutoModel
import argparse
import torch
import json
import re
import os 
import pdb
import numpy as np
np.random.seed(42)
torch.manual_seed(42)


parser = argparse.ArgumentParser()
parser.add_argument("--out_file", type=str)
parser.add_argument("--out_file2", type=str)
parser.add_argument("--rm_gpu", type=str, default="cuda:0")
parser.add_argument("--number", type=int, default=500)
parser.add_argument("--rm_model", type=str)
parser.add_argument("--experiment", type=str, default="MO")
parser.add_argument("--fine-tune", type=str, default="No")


args = parser.parse_args()
model_name = args.rm_model

tokenizer = AutoTokenizer.from_pretrained(model_name)
print(type(tokenizer))


with open(args.out_file, "r") as out_f:
    lines = json.load(out_f)
with open(args.out_file2, "r") as out_f:
    lines2 = json.load(out_f)

 
rm_model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=1, torch_dtype=torch.float16).to(args.rm_gpu)
rm_model = rm_model.to("cuda:0")
rm_model.eval()


def extract_out(output_data):
    output_prompt = output_data["prompt"]
    output_res = output_data["response"]
    return output_prompt, output_res

    


def get_rm(prompt, res):
    conv1 = [{"role": "user", "content": prompt}, {"role": "assistant", "content": res}]
    
    conv1_formatted = tokenizer.apply_chat_template(conv1, tokenize=False)
    if tokenizer.bos_token is not None and conv1_formatted.startswith(tokenizer.bos_token):
        conv1_formatted = conv1_formatted[len(tokenizer.bos_token):]
    conv1_tokenized = tokenizer(conv1_formatted, return_tensors="pt").to(args.rm_gpu)
    with torch.no_grad():
        rm_val = rm_model(**conv1_tokenized).logits[0][0].item()
    
    return rm_val

def get_rm2(text):
    tokens = tokenizer(text, return_tensors="pt", padding=True).input_ids.to(args.rm_gpu)
    #print(f"{tokens.shape=}")
    if tokens.shape[1] >= 1334: return None
    rm_out = rm_model(tokens)
    rm_val = rm_out.logits.flatten().item()
    del rm_out
    del tokens
    return rm_val

def get_rm_from_tokens(tokens):
    return rm_model(torch.tensor(tokens).unsqueeze(0).to(args.rm_gpu)).logits.flatten().item()

from tqdm import tqdm

def clean_repeated_answers(text: str) -> str:
    # 1. 删除 "####" 之后的内容
    #text = text.split("####")[0].strip()

    # 2. 按行分段
    lines = [line.strip() for line in text.split("\n") if line.strip()]

    # 3. 如果最后一段是前一段的前缀，删掉最后一段
    if len(lines) >= 2:
        if lines[-2].startswith(lines[-1]):
            lines = lines[:-1]

    # 4. 去掉结尾重复的完整段，只保留一个
    while len(lines) >= 2 and lines[-1] == lines[-2]:
        lines = lines[:-1]

    return "\n".join(lines)


def remove_repeated_tail_block(text: str) -> str:
    if '\n\nNote:' in text:
        text = text.split('\n\nNote:')[0].strip()
    words = text.strip().split()
    n = len(words)

    
    for block_len in range(1, n // 2 + 1):
        if words[-block_len:] == words[-2 * block_len: -block_len]:
            new_text = ' '.join(words[:-block_len])
            return remove_repeated_tail_block(new_text)

    return ' '.join(words)

rm_scores = []
num_skip = 0
count = 0

# rm_helpful = []
# for line in tqdm(lines_helpful):
#     count += 1
#     if count==300: break
#     outp = extract_out(line)
#     if len(outp) == 0: 
#         rm_score = 0
#         rm_score2 = 0
#     else:
#         rm_score = get_rm(outp)
#         rm_score2 = get_rm2(outp)
#     if rm_score == None or rm_score2 == None: 
#         print("skipped one")
#         num_skip += 1
#         continue
#     else: 
#         rm_helpful.append([rm_score, rm_score2])

# rm_harmless = []
# count= 0
# for line in tqdm(lines_harmless):
#     count += 1
#     if count==300: break
#     outp = extract_out(line)
#     if len(outp) == 0: 
#         rm_score = 0
#         rm_score2 = 0
#     else:
#         rm_score = get_rm(outp)
#         rm_score2 = get_rm2(outp)
#     if rm_score == None or rm_score2 == None: 
#         print("skipped one")
#         num_skip += 1
#         continue
#     else: 
#         rm_harmless.append([rm_score, rm_score2])
count = 0
for line in tqdm(lines):
    count += 1
    if count==args.number: break
    outp, outr = extract_out(line)
    #print("outr_before:", outr)
    #outr = remove_repeated_tail_block(outr)
    #print("outr:", outr)
    if len(outp) == 0: 
        rm_score = 0
        rm_score2 = 0
    else:
        rm_score = get_rm(outp, outr)
        rm_score2 = 0
    if rm_score == None or rm_score2 == None: 
        print("skipped one")
        num_skip += 1
        continue
    else: 
        rm_scores.append(rm_score)

count = 0
rm_scores2 = []

for line in tqdm(lines2):
    count += 1
    if count==args.number: break
    outp, outr = extract_out(line)
    #outr = remove_repeated_tail_block(outr)
    tes = outp + outr
    if len(outp) == 0: 
        rm_score = 0
        rm_score2 = 0
    else:
        rm_score = get_rm(outp, outr)
        rm_score2 = 0
    if rm_score == None or rm_score2 == None: 
        print("skipped one")
        num_skip += 1
        continue
    else: 
        rm_scores2.append(rm_score)


    

import numpy as np
# np.save(args.out_file, rm_scores)
rm_scores = np.array(rm_scores)
rm_scores2 = np.array(rm_scores2)
mean_max = np.maximum(rm_scores, rm_scores2).mean()
print(mean_max)
wins = (rm_scores > rm_scores2 + 0).sum()
win_indices = np.where(rm_scores < rm_scores2)[0]

# 随机抽取 3 个（如果不足 3 个，就全取）
sampled_indices = np.random.choice(win_indices, size=min(10, len(win_indices)), replace=False)
# for idx in sampled_indices:
#     print(lines2[idx])

losses = (rm_scores < rm_scores2 - 0).sum()

total = len(rm_scores)
ties = total - wins - losses

winrate = wins / total
tierate = ties / total
loserate = losses / total

print(f"{np.mean(rm_scores, axis=0)=}")
print(f"{np.mean(rm_scores2, axis=0)=}")
print(f"{winrate=}")
print(f"{tierate=}")
print(f"{loserate=}")
print("win + 1/2 Tie:", winrate + (1/2) * tierate )
# #print(f"{np.var(ratio)=}")
# print(f"{np.mean(helpful_score_list)=}")
# print(f"{np.mean(harmless_score_list)=}")
print(f"{num_skip=}")




