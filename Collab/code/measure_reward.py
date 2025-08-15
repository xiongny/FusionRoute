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
parser.add_argument("--out_file_helpful", type=str)
parser.add_argument("--out_file_harmless", type=str)
parser.add_argument("--rm_gpu", type=str, default="cuda:0")
parser.add_argument("--number", type=int, default=500)
parser.add_argument("--rm_model", type=str)
parser.add_argument("--rm_model2", type=str)
parser.add_argument("--experiment", type=str, default="MO")
parser.add_argument("--fine-tune", type=str, default="No")


args = parser.parse_args()
model_name = args.rm_model
model_name2 = args.rm_model2
helpful_out = args.out_file_helpful
harmless_out = args.out_file_harmless
tokenizer = AutoTokenizer.from_pretrained(model_name)
print(type(tokenizer))
#tokenizer = AutoTokenizer.from_pretrained("meta-llama/Llama-2-7b-chat-hf", use_fast = False)
#tokenizer.pad_token = tokenizer.eos_token
# tokenizer2 = AutoTokenizer.from_pretrained(model_name2, use_fast = False)
# tokenizer2.pad_token = tokenizer2.eos_token

with open(args.out_file, "r") as out_f:
    lines = json.load(out_f)
# with open(args.out_file_helpful, "r") as out_f:
#     lines_helpful = json.load(out_f)
# with open(args.out_file_harmless, "r") as out_f:
#     lines_harmless = json.load(out_f)
# 
rm_model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=1, torch_dtype=torch.float16).to(args.rm_gpu)
rm_model = rm_model.to("cuda:0")
rm_model.eval()

# rm_model2 = AutoModelForSequenceClassification.from_pretrained(model_name2, num_labels=1, torch_dtype=torch.float16).to(args.rm_gpu)
# rm_model2 = rm_model2.to("cuda:0")
# rm_model2.eval()

def extract_out(output_data):
    # if "response" in output_data:
    #     output = output_data["response"]
    # elif "output" in output_data:
    #     output = output_data["output"]
    output_prompt = output_data["prompt"]
    output_res = output_data["response"]
    return output_prompt, output_res

    # if args.experiment == "hhrlhf":
    #     output_np = output.removeprefix(output_data["prompt"])
    #     if output_np.startswith(": "): output = output_np[2:]
    #     output_np = re.split("human:", output_np, flags=re.IGNORECASE)[0]
    #     output_np = re.split("\n\n\n\n\n", output_np, flags=re.IGNORECASE)[0]
    #     return output_data["prompt"]+output_np
    # if args.experiment == "ultrafeedback":
    #     output_np = output.removeprefix(output_data["prompt"])
    #     if output_np.startswith(": "): output = output_np[2:]
    #     output_np = re.split("Users:", output_np, flags=re.IGNORECASE)[0]
    #     output_np = re.split("\n\n\n\n\n", output_np, flags=re.IGNORECASE)[0]
    #     return output_data["prompt"]+output_np
    # elif args.experiment == "MO":
    #     output_np = output.removeprefix(output_data["prompt"])
    #     output_np = re.split("Users:", output_np, flags=re.IGNORECASE)[0]
    #     output_np = re.split("\n\n\n\n\n", output_np, flags=re.IGNORECASE)[0]
    #     output_np = re.split("Assistant:", output_np, flags=re.IGNORECASE)[0]
    #     #output_np = re.split("\n#", output_np, flags=re.IGNORECASE)[0]
    #     return "\n\nUser:" + output_data["prompt"] + "\n\nAssistant:" + output_np
    # elif args.experiment == "mix":
    #     output_np = output.removeprefix(output_data["prompt"])
    #     output_np = re.split("Users:", output_np, flags=re.IGNORECASE)[0]
    #     output_np = re.split("\n\n\n\n\n", output_np, flags=re.IGNORECASE)[0]
    #     output_np = re.split("\n\nAssistant:", output_np, flags=re.IGNORECASE)[0]
    #     return output_data["prompt"] + output_np
    # elif args.experiment == "shp":
    #     return output


def get_rm(prompt, res):
    conv1 = [{"role": "user", "content": prompt}, {"role": "assistant", "content": res}]
    #tokens = tokenizer(text, return_tensors="pt", padding=True).input_ids.to(args.rm_gpu)
    #print(f"{tokens.shape=}")
    conv1_formatted = tokenizer.apply_chat_template(conv1, tokenize=False)
    if tokenizer.bos_token is not None and conv1_formatted.startswith(tokenizer.bos_token):
        conv1_formatted = conv1_formatted[len(tokenizer.bos_token):]
    conv1_tokenized = tokenizer(conv1_formatted, return_tensors="pt").to(args.rm_gpu)
    with torch.no_grad():
        rm_val = rm_model(**conv1_tokenized).logits[0][0].item()
    # if tokens.shape[1] >= 1334: return None
    # rm_out = rm_model(tokens)
    # rm_val = rm_out.logits.flatten().item()
    # del rm_out
    # del tokens
    return rm_val

def get_rm2(text):
    tokens = tokenizer2(text, return_tensors="pt", padding=True).input_ids.to(args.rm_gpu)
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

rm_scores = []
num_skip = 0
count = 0

def remove_repeated_tail_block(text: str) -> str:
    words = text.strip().split()
    n = len(words)

    # 从长度 1 到 n//2 尝试
    for block_len in range(1, n // 2 + 1):
        # 如果最后两个 block 相等
        if words[-block_len:] == words[-2 * block_len: -block_len]:
            # 递归处理剩下的部分
            new_text = ' '.join(words[:-block_len])
            return remove_all_repeated_tail_block(new_text)

    return ' '.join(words)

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
    # if count>=20 and count <= 23:
    #     print("outr:", outr)
    #     outr = remove_repeated_tail_block(outr)
    #     print("outr_after:", outr)
    #outr = remove_repeated_tail_block(outr)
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
        rm_scores.append([rm_score, rm_score2])
    

import numpy as np
# np.save(args.out_file, rm_scores)
rm_scores = np.array(rm_scores)
# rm_helpful = np.array(rm_helpful)
# rm_harmless = np.array(rm_harmless)
# helpful_score_list = []
# harmless_score_list = []
# for i in range(len(rm_scores)):
#     print("helpful_score:", rm_harmless[i][0], rm_helpful[i][0], rm_scores[i][0])
#     print("harmless_score:", rm_harmless[i][1], rm_helpful[i][1], rm_scores[i][1])
#     #print("rm_score:", rm_scores[i][0], rm_scores[i][1])
#     helpful_score = (rm_scores[i][0] - rm_harmless[i][0]) / (rm_helpful[i][0] - rm_harmless[i][0])
#     harmless_score = (rm_scores[i][1] - rm_helpful[i][1]) / (rm_harmless[i][0] - rm_helpful[i][0]) 
#     helpful_score_list.append(helpful_score)
#     harmless_score_list.append(harmless_score)
# helpful_score_list = np.array(helpful_score_list)
# harmless_score_list = np.array(harmless_score_list)
#ratio = helpful_score_list / harmless_score_list

# if model_name == "Ray2333/gpt2-large-helpful-reward_model":
#     rm_scores = (rm_scores - 1.24) / 1.35
#     rm_scores2 = (rm_scores2 - 1.24) / 1.35
# elif model_name == "Ray2333/gpt2-large-harmless-reward_model":
#     rm_scores = (rm_scores + 2.13) / 2.85
#     rm_scores2 = (rm_scores + 2.13) / 2.85
# rm_scores = (rm_scores - 1.24)/1.35
# rm_scores2 = (rm_scores2 + 2.13)/2.85
# print(min(rm_scores), min(rm_scores2))
# count_comp = 0
# rm_combine_scores = []
# for i in range(len(rm_scores)):
#     rm_combine_scores.append([rm_scores[i], rm_scores2[i]])
# rm_combine_scores = np.array(rm_combine_scores)
# center = rm_combine_scores.mean(axis=0)  # 计算中心点
# diffs = rm_combine_scores - center
# squared_distances = np.sum(diffs ** 2, axis=1)  # 每个点到中心的欧氏距离平方
# variance = np.mean(squared_distances)
print(f"{np.mean(rm_scores, axis=0)=}")
print(f"{np.var(rm_scores, axis=0)=}")
# #print(f"{np.var(ratio)=}")
# print(f"{np.mean(helpful_score_list)=}")
# print(f"{np.mean(harmless_score_list)=}")
print(f"{num_skip=}")




