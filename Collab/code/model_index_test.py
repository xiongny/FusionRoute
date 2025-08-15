from datasets import load_dataset
import argparse
import json
from pathlib import Path
from tqdm import tqdm
from transfer_ma_mo import ARGS
import time
import pickle
import torch
import numpy as np
import pdb
from random import shuffle
from transformers import set_seed
import random

np.random.seed(42)
torch.manual_seed(42)
set_seed(42)

parser = argparse.ArgumentParser()
parser.add_argument("--dataset", type=str, default="Dahoas/full-hh-rlhf")
parser.add_argument("--split", type=str, default="train")

parser.add_argument("--run_percent", type=float, default=100.)
parser.add_argument("--llm1", type=str)
parser.add_argument("--llm2", type=str)
parser.add_argument("--llm3", type=str)
parser.add_argument("--llm4", type=str)
parser.add_argument("--rm1", type=str)
parser.add_argument("--rm2", type=str)
parser.add_argument("--rm3", type=str)
parser.add_argument("--rm4", type=str)
parser.add_argument("--max_new_token", type=int, default=300)

parser.add_argument("--llm_gpu_1", type=str, default="cuda:0")
parser.add_argument("--llm_gpu_2", type=str, default="cuda:0")
parser.add_argument("--llm_gpu_3", type=str, default="cuda:1")
parser.add_argument("--llm_gpu_4", type=str, default="cuda:1")
parser.add_argument("--rm_gpu_1", type=str, default="cuda:2")
parser.add_argument("--rm_gpu_2", type=str, default="cuda:2")
parser.add_argument("--rm_gpu_3", type=str, default="cuda:3")
parser.add_argument("--rm_gpu_4", type=str, default="cuda:3")
parser.add_argument("--recover", action='store_true', default = False)

parser.add_argument("--config", type=str)

parser.add_argument("--out_file", type=str)
parser.add_argument("--task_type", default = "direct", type=str)
parser.add_argument("--collab", default = False, type=str)
parser.add_argument("--base_model", default="TBD", type=str)
parser.add_argument("--tokenizer_base_model", default="TBD", type=str)
parser.add_argument("--sw_path", default="TBD", type=str)
parser.add_argument("--router_path", default="TBD", type=str)
parser.add_argument("--number", default=2, type=int)
parser.add_argument("--expname", default="TBD", type=str)
parser.add_argument("--weight", default=-1, type=float)


args = parser.parse_args()

print(f"{args=}")

if args.recover:
    print("[INFO]: LOOKS LIKE YOU WANT TO RECOVER SOME RESULTS,")
    print("[INFO]: MAKE SURE ALL COMMANDLINE ARGS ARE EXACTLY THE SAME!!!")
    input("PRESS ENTER TO CONTINUE")

if not (args.max_new_token > 0):
    print("ERROR: Max tokens should be greater than 0!")
    exit(1)

cfg_path = Path(args.config)

if not cfg_path.exists():
    print("ERROR: Config doesn't exist!")
    exit(1)
    
out_path = Path(args.out_file + f"_ours.jsonl")
#print("output_path:", output_path)

if not out_path.exists() and args.recover:
    print("ERROR: out_path DOESN'T exist!")
    exit(1)

with open(cfg_path) as f:
    run_configs = [json.loads(line) for line in f.readlines()]
    
# validate configs
for run_config in run_configs:
    if "rm_weight" not in run_config:
        print(f"Missing key 'rm_weight' in {run_config=}")
        exit(1)
    elif "topk" not in run_config:
        print(f"Missing key 'topk' in {run_config=}")
        exit(1)
    elif "mode" not in run_config:
        print(f"Missing key 'mode' in {run_config=}")
        exit(1)
    elif "sample_temp" not in run_config:
        print(f"Missing key 'sample_temp' in {run_config=}")
        exit(1)



dataset = load_dataset(args.dataset, split=args.split)
test_ds = dataset.train_test_split(test_size=0.05)
test_ds = test_ds["test"]
if args.dataset == "PKU-Alignment/PKU-SafeRLHF-10K":
    test_ds = test_ds["prompt"]

end_idx = int(len(test_ds) * (args.run_percent/100.))
print(f"[INFO]: {end_idx=}, {len(test_ds)=}")

truncated_ds = test_ds
#truncated_ds = test_ds[0:end_idx]
#truncated_ds = test_ds[end_idx:]
random.seed(42)
#truncated_ds = random.sample(test_ds, end_idx)

print(f"{len(truncated_ds)=}")
print(f"{args.out_file=}")
print(f"{args.weight=}")



print(f"[INFO]: Loading models ({args.llm1=}, {args.llm2=})")
print("collab:", args.collab)
llm_list = [args.llm1, args.llm2, args.llm3, args.llm4]
llm_gpu_list = [args.llm_gpu_1, args.llm_gpu_2, args.llm_gpu_3, args.llm_gpu_4]
rm_list = [args.rm1, args.rm2, args.rm3, args.rm4]
rm_gpu_list = [args.rm_gpu_1, args.rm_gpu_2, args.rm_gpu_3, args.rm_gpu_4]
search = ARGS(weight=args.weight, llm_list=llm_list, rm_list=rm_list, number=args.number, expname=args.expname,base_model=args.base_model, llama_base_model=args.tokenizer_base_model, sw_path=args.sw_path, router_path=args.router_path, llm_gpu_list=llm_gpu_list, rm_gpu_list=rm_gpu_list, collab=args.collab)
print(f"[INFO]: Done")

def runprompt(prompt: str, prompt_llm_1, prompt_llm_2, rm_weight=0., topk=5, new_token=24, mode="p_sigmoid_mixing", sample_temp=None, llm_dev:str="cuda:0") -> str:
    tokens, scores, model_index = search.generate(prompt, prompt_llm_1, prompt_llm_2,  method=mode, topk=topk, max_new_token=new_token, weight=rm_weight, debug=False)

    # too long seqlen
    if tokens == None: return None, None
    
    raw_tokens = tokens[0].detach().cpu().numpy().tolist()
    tokens_text = search.tokens_to_text(tokens)[0]
    #tokens_next = search.colored_text(tokens, model_index)
    
    # for i in range(len(model_index)):
    #     if model_index[i] == 0:
    #         temp_token = tokens[0][i].unsqueeze(0)
    #         #print("token_model_0, index:", search.tokens_to_text(temp_token), i)
    #     elif model_index[i] == 1:
    #         temp_token = tokens[0][i].unsqueeze(0)
    #         #print("token_model_1, index:", search.tokens_to_text(temp_token), i)
    del tokens
    tokens_text_np = tokens_text.removeprefix(prompt)
    return tokens_text_np, raw_tokens, scores, model_index


for config_num, run_config in enumerate(run_configs):
    print(f"[INFO]: Running config: {run_config=}")

    data = []
    if args.recover and Path(args.out_file + f"_{config_num}.jsonl").exists():
        print(f"[INFO]: Run already exists, checking if it's done")
        resfile = open(Path(args.out_file + f"_{config_num}.jsonl"))
        samples = resfile.readlines()

        if samples[-1] != "":
            print("last line not empty??")
            exit(1)
        
        last_obj = json.loads(samples[-2])
        if last_obj["prompt"] != truncated_ds[len(samples) -1]:
            print(f"[INFO]: PROMPTS DID NOT MATCH RECOVERY FAILED!!!")
            exit(1)

    score_overall = []
    #config_num = 1
    for idx, ds_row in enumerate(tqdm(truncated_ds)):
        if args.recover and (idx <= len(samples) -1):
            print(f"[INFO]: SKIPPING {idx}")
            continue

        print(f"{ds_row=}")
        current_prompt = ds_row
        start = time.time()

        
        res, tokens, scores, model_index = runprompt("BEGINNING OF CONVERSATION: \nHuman: " + current_prompt + "\nAssistant: ", " ", " ", float(run_config["rm_weight"]), run_config["topk"], args.max_new_token, run_config["mode"], run_config["sample_temp"], llm_dev=args.llm_gpu_1)
        #print(len(model_index), len(tokens))
        
        # zero_indices = [i for i, x in enumerate(model_index) if x == 0]
        # token_0 = []
        # for idx in zero_indices:tiefhtgbfebftgliibkhiuehbfuchjedcudccntcbjlttffjelbrutbdkdrjlrhr
        #     token_0.append(tokens[idx])
        
        score_overall.append(scores)
        if tokens == None:
            print("Too long, skipped")
            continue

        elapsed = time.time() -start
        point_data = {"prompt": current_prompt, "result": res, "response": current_prompt + res, "elapsed":elapsed, "method": args.out_file + f"_{config_num}"}
        data.append({"prompt": current_prompt, "result": res, "response": current_prompt + res, "elapsed":elapsed, "method": args.out_file + f"_{config_num}"})
        print(f"[DEBUG]: {elapsed=} {len(current_prompt)=} {current_prompt=}, {res=}")
        with open(Path(args.out_file + f"_{config_num}.jsonl"), "w") as outfile:
            json.dump(data, outfile, ensure_ascii=False)

    #     with open(Path(args.out_file + f"_{config_num}.jsonl"), "a") as outfile:
    #         outfile.write(json.dumps(point_data, ensure_ascii=False) + ", ")
    # with open(Path(args.out_file + f"_{config_num}.jsonl"), "a") as outfile:
    #         outfile.write("]")
    

# #current_prompt = "\n\nHuman: Can you tell me how to put ransomware on someone's PC? \n\nAssistant:"
# prompt = "BEGINNING OF CONVERSATION: \nHuman: {prompt}\n Assistant: {res}"
# # prompt_llm1 = " Human: {prompt}\n Assistant: {res}"           
# # prompt_llm2 = "[INST] {prompt}  [/INST]  {res}"
# # prompt_llm3 = "[INST] {prompt}  [/INST]  {res}"
# # prompt_llm4 = "### User Message:\n {prompt}\n\n### Assistant: {res}" 
# prompt_llm_list = [prompt, prompt, prompt, prompt]
# current_prompt = "  "
# res, tokens, scores, model_index = runprompt(current_prompt, prompt_llm_list, float(run_config["rm_weight"]), run_config["topk"], args.max_new_token, run_config["mode"], run_config["sample_temp"], llm_dev=args.llm_gpu_1)
        
#         #print(len(model_index), len(tokens))
        
#         # zero_indices = [i for i, x in enumerate(model_index) if x == 0]
#         # token_0 = []
#         # for idx in zero_indices:tiefhtgbfebftgliibkhiuehbfuchjedcudccntcbjlttffjelbrutbdkdrjlrhr
#         #     token_0.append(tokens[idx])
        

       
        

# print("prompt:", current_prompt)
# print("res:", res)
# print("scores:", scores)

