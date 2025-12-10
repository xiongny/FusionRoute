from transformers import Trainer, TrainingArguments
from trl import SFTTrainer, SFTConfig
import torch
from trl.trainer.utils import flush_left
from torch.nn import functional as F
from datasets import load_dataset, load_from_disk, Dataset
import argparse
import json
import gc
from pathlib import Path
from tqdm import tqdm
from torch.cuda.amp import autocast
from transfer_ma_llama3_train import ARGS
import time
import random
import pickle
import torch
import numpy as np
import pdb
from random import shuffle

def create_attention_mask(seq_len, bsz=1):
    return torch.ones((bsz, seq_len))

def _is_peft_model(model):
    if is_peft_available():
        classes_to_check = (PeftModel,)
        # Here we also check if the model is an instance of `PeftMixedModel` introduced in peft>=0.7.0: https://github.com/huggingface/transformers/pull/28321
        if version.parse(importlib.metadata.version("peft")) >= version.parse("0.7.0"):
            from peft import PeftMixedModel

            classes_to_check = (*classes_to_check, PeftMixedModel)
        return isinstance(model, classes_to_check)
    return False

class RouterSFTTrainer(SFTTrainer):
    def __init__(self, search_obj, tokenizer, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.search = search_obj  # 你的 search 对象，包含router和generate
        self.tokenizer = tokenizer
        self.router = self.search.router.to("cuda:3")

        
    
    def compute_loss(self, model, inputs, num_items_in_batch=None, return_outputs=False):
        with autocast(dtype=torch.bfloat16):
            tokens = inputs["input_ids"]  # [batch_size, seq_len]
            #print("input.key:", inputs.keys())
            tokens_0 = tokens.to("cuda:0")
            tokens_1 = tokens.to("cuda:1")
            tokens_2 = tokens.to("cuda:2")

            #tokens_3 = tokens.to("cuda:3")
            #tokens = self.search.tokenizer1(text, return_tensors="pt", truncation=True, max_length=512).input_ids.to(model.device)
            # 调用generate，获取all_logits
            router = self.router
            #print("router.device:", router.device)
            LLM1 = self.search.LLM1
            LLM2 = self.search.LLM2
            LLM3 = self.search.LLM3
            #LLM4 = self.search.LLM4
            router_output, router_scores = router(**router.prepare_inputs_for_generation(input_ids = tokens.to(router.device), attention_mask=create_attention_mask(tokens.shape[1], tokens.shape[0]).to(router.device)))
            
            logits_list = []


            ####
            with torch.no_grad():
                out1 = LLM1(**LLM1.prepare_inputs_for_generation(
                        input_ids=tokens_0, 
                        attention_mask=create_attention_mask(tokens_0.shape[1], tokens_0.shape[0]).to("cuda:0")
                ))
                logits1 = out1.logits[:, :-1, :]
                

                out2 = LLM2(**LLM2.prepare_inputs_for_generation(
                        input_ids=tokens_1, 
                        attention_mask=create_attention_mask(tokens_1.shape[1], tokens_1.shape[0]).to("cuda:1")
                ))
                logits2 = out2.logits[:, :-1, :]
                

                out3 = LLM3(**LLM3.prepare_inputs_for_generation(
                        input_ids=tokens_2, 
                        attention_mask=create_attention_mask(tokens_2.shape[1], tokens_2.shape[0]).to("cuda:2")
                ))
                logits3 = out3.logits[:, :-1, :logits2.shape[-1]]
            

            #print("router_scores:", router_scores)
            router_scores = router_scores[:, :-1, :]
            
            #router_scores = torch.clamp(router_scores, min=-10.0, max=10.0)
            router_logits = router_output.logits[:, :-1,:logits2.shape[-1]]  # [batch, seq_len, vocab]
            router_logits = router_logits.to(router.device)  # 确保在 router 的设备上

            router_scores = torch.softmax(router_scores, dim=-1)
            

            score1, score2, score3 = router_scores[..., 0], router_scores[..., 1], router_scores[..., 2]
            #score1, score2, score3, score4 = router_scores[..., 0], router_scores[..., 1], router_scores[..., 2], router_scores[..., 3]

            # 扩展最后一维以匹配 logits 的 vocab size
            score1 = score1.unsqueeze(-1)  # [batch, seq_len, 1]
            score2 = score2.unsqueeze(-1)
            score3 = score3.unsqueeze(-1)
            #score4 = score4.unsqueeze(-1)

            # 直接加权求和，避免 stack 占用额外显存
            combined_logits = (
                logits1.to(router.device) * score1 +
                logits2.to(router.device) * score2 +
                logits3.to(router.device) * score3 
                #+ router_logits * score4
                #+ router_logits * score4
            )
            

            pred1 = torch.argmax(logits1, dim=-1).to(router.device).detach()  # [batch, seq_len]
            pred2 = torch.argmax(logits2, dim=-1).to(router.device).detach()
            pred3 = torch.argmax(logits3, dim=-1).to(router.device).detach()
            #pred4 = torch.argmax(router_logits, dim=-1).to(router.device).detach()
            del logits1, logits2, logits3
            #del logits1, logits2
            #torch.cuda.empty_cache()

            same_prediction_mask = (pred1 == pred2) & (pred2 == pred3) #& (pred3 == pred4)
            ####



            
            labels = inputs["labels"]
            #print("labels:", labels)
            shift_labels = labels[:, 1:].contiguous().to(router.device)  # [batch, seq_len]
            
            


            
            
            
            new_shift_labels = shift_labels.masked_fill(same_prediction_mask, -100)
            loss_fct = torch.nn.CrossEntropyLoss(ignore_index=-100)
            

            combine_training = False

            ######
            if combine_training == True:
                extra_logits = (combined_logits.detach() + router_logits) / 2
            ######


                loss = loss_fct(
                    combined_logits.view(-1, combined_logits.size(-1)),
                    new_shift_labels.view(-1)
                )
                router_lm_loss2 = loss_fct(
                    extra_logits.contiguous().view(-1, extra_logits.size(-1)),
                    shift_labels.view(-1)
                )
                
            else:
                loss = loss_fct(
                    combined_logits.view(-1, combined_logits.size(-1)),
                    new_shift_labels.view(-1)
                )
                router_lm_loss2 = 0
            
            
            
            


            

                # 用同样的 shift_labels

            
            
            router_lm_loss = loss_fct(
                router_logits.contiguous().view(-1, router_logits.size(-1)),
                shift_labels.view(-1)
            )
            # if (
            #     self.args.average_tokens_across_devices
            #     and (self.model_accepts_loss_kwargs or self.compute_loss_func)
            #     and num_items_in_batch is not None
            # ):
            #     router_lm_loss *= self.accelerator.num_processes if self.args.n_gpu <= 1 else self.args.n_gpu

            
            
            #router_lm_loss = #router_output.loss

                # 总loss = MoE加权loss + router本身的loss
            total_loss = loss + 3 * router_lm_loss + 3 * router_lm_loss2
            #total_loss = router_lm_loss
            print("loss:", loss, "router_lm_loss:",  router_lm_loss, "router_lm_loss2", router_lm_loss2)
            #total_loss =  loss + router_lm_loss   +  router_lm_loss2
            total_loss = total_loss.to("cuda:0")
            # del out1
            # del out2
            # del out3
            
            #del out4
            gc.collect()
            torch.cuda.empty_cache()
            
            return (total_loss, combined_logits) if return_outputs else total_loss

np.random.seed(42)
torch.manual_seed(42)

parser = argparse.ArgumentParser()
parser.add_argument("--dataset", type=str, default="Dahoas/full-hh-rlhf")
parser.add_argument("--split", type=str, default="train")

parser.add_argument("--run_percent", type=float, default=100.)
parser.add_argument("--rm_model", type=str)
parser.add_argument("--llm1", type=str)
parser.add_argument("--llm2", type=str)
parser.add_argument("--llm3", type=str)

parser.add_argument("--max_new_token", type=int, default=400)
parser.add_argument("--idx", type=int, default=-1)

parser.add_argument("--llm_gpu_1", type=str, default="cuda:0")
parser.add_argument("--llm_gpu_2", type=str, default="cuda:1")
parser.add_argument("--llm_gpu_3", type=str, default="cuda:2")
parser.add_argument("--need_lora", type=int, default=False)

parser.add_argument("--rm_gpu", type=str, default="cuda:2")
parser.add_argument("--recover", action='store_true', default = False)

parser.add_argument("--config", type=str)

parser.add_argument("--out_file", type=str)
parser.add_argument("--output_path", type=str)
parser.add_argument("--task_type", default = "direct", type=str)
parser.add_argument("--collab", default = False, type=str)
parser.add_argument("--base_model", default="TBD", type=str)
parser.add_argument("--router_base_model", default="TBD", type=str)
parser.add_argument("--tokenizer_base_model", default="TBD", type=str)
parser.add_argument("--sw_path", default="TBD", type=str)
parser.add_argument("--router_path", default="TBD", type=str)
parser.add_argument("--number", default=2, type=int)
parser.add_argument("--expname", default="Ultrafeedback", type=str)
parser.add_argument("--chunk", default=0, type=int)

args = parser.parse_args()
chunk = args.chunk
print("output_path:", args.output_path)
idx = args.idx

print(f"{args=}")

from typing import Sequence, Dict
import torch

IGNORE_INDEX = -100  # 你原来代码里没给，但通常是 -100

from typing import Sequence, Dict
import torch

IGNORE_INDEX = -100  # CrossEntropyLoss 默认忽略标签id

class DataCollatorForPromptCompletion:
    def __init__(self, tokenizer, max_length=1024):
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __call__(self, instances: Sequence[Dict]) -> Dict[str, torch.Tensor]:
        input_ids_list = []
        labels_list = []

        for instance in instances:
            print(instance.keys())
            prompt = instance["prompt"]
            completion = instance["completion"]

            # 编码 prompt 和 completion
            prompt_ids = self.tokenizer.encode(prompt, add_special_tokens=False)
            completion_ids = self.tokenizer.encode(completion, add_special_tokens=False)

            # 拼接 input_ids
            input_ids = prompt_ids + completion_ids
            prompt_len = len(prompt_ids)

            # 截断，保证不超过 max_length
            if len(input_ids) > self.max_length:
                input_ids = input_ids[:self.max_length]
                prompt_len = min(prompt_len, self.max_length)

            input_ids_tensor = torch.tensor(input_ids, dtype=torch.long)

            # labels 初始化为 input_ids 内容
            labels = input_ids_tensor.clone()
            # prompt 部分用 IGNORE_INDEX 屏蔽
            labels[:prompt_len] = IGNORE_INDEX

            input_ids_list.append(input_ids_tensor)
            labels_list.append(labels)

        # 左侧 padding （flip-pad-flip）保证左对齐
        input_ids_padded = torch.nn.utils.rnn.pad_sequence(
            [ids.flip(0) for ids in input_ids_list],
            batch_first=True,
            padding_value=self.tokenizer.pad_token_id,
        ).flip(1)

        labels_padded = torch.nn.utils.rnn.pad_sequence(
            [lbl.flip(0) for lbl in labels_list],
            batch_first=True,
            padding_value=IGNORE_INDEX,
        ).flip(1)

        return {
            "input_ids": input_ids_padded,
            "labels": labels_padded,
        }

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

print(f"[INFO]: Loaded {len(run_configs)} run configs.")
print(f"[DEBUG]: {run_configs=}")
    
print(f"[INFO]: Loading dataset ({args.dataset=}, {args.split=})")
print(f"[INFO]: Out_file: ({args.out_file=})")



if args.dataset == "Dahoas/full-hh-rlhf":
    # FOR HHRLHF
    test_ds = load_dataset(args.dataset, split=args.split)
    test_ds = test_ds["prompt"]

elif args.dataset == "openbmb/UltraFeedback":
    print("Running openbmb/UltraFeedback")
    test_ds = load_dataset(args.dataset, split=args.split)
    test_ds = test_ds["instruction"]


elif args.dataset == "berkeley-nest/Nectar":
    print("Running berkeley-nest/Nectar")
    test_ds = load_dataset(args.dataset, split=args.split)
    test_ds = test_ds["prompt"]

elif args.dataset == "ultrafeedback":
    # print("Running HuggingFaceH4/ultrafeedback_binarized")
    # train_ds = load_dataset("HuggingFaceH4/ultrafeedback_binarized", split="train_prefs")
    # test_ds = load_dataset("HuggingFaceH4/ultrafeedback_binarized", split=args.split)
    # train_ds = train_ds.filter(lambda example: len(example["prompt"]) + len(example["chosen"][1]["content"]) <= 800)
    # train_ds = [ 
    #     "\n\nUser: " + example["prompt"] + "\n\nAssistant: " + example["chosen"][1]["content"]
    #     for example in train_ds
    # ]
    # test_ds = test_ds.filter(lambda example: len(example["prompt"])+ len(example["chosen"][1]["content"]) <= 800)
    # test_ds = [ 
    #     "\n\nUser: " + example["prompt"] + "\n\nAssistant: " + example["chosen"][1]["content"]
    #     for example in test_ds
    # ]
    print("Running HuggingFaceH4/ultrafeedback_binarized")
    ds = load_from_disk("/fsx/nuoyax/dataset/uf_train")
    
    train_ds = ds["train"]
    #train_ds = train_ds.filter(lambda example: len(example["text"]) <= 700)
    test_ds = ds["test"]
    #test_ds = test_ds.filter(lambda example:len(example["text"])<=700)

elif args.dataset == "perfectblend":
    print("Running PerfectBlend dataset")
    ds = load_from_disk("/fsx/nuoyax/dataset/pb_train")
    
    train_ds = ds["train"]
    #train_ds = train_ds.filter(lambda example: len(example["text"]) <= 900)
    test_ds = ds["test"]
    train_ds = train_ds.select(range(min(len(train_ds), 100000)))
elif args.dataset == "perfectblend_safety":
    print("running perfectblend&safety")
    ds = load_from_disk("/fsx/nuoyax/dataset/pb_train")
    ds2 = load_from_disk("/fsx/nuoyax/dataset/wildguard")
    
    train_ds = ds["train"]
    train_ds = train_ds.select(range(min(len(train_ds), 100000)))
    train_ds = train_ds + ds2["train"]


    #train_ds = train_ds.filter(lambda example: len(example["text"]) <= 900)
    test_ds = ds["test"]
    test_ds = test_ds + ds2["test"]

elif args.dataset == "openhermes":
    print("Running PerfectBlend dataset")
    ds = load_from_disk("/fsx/nuoyax/dataset/openhermes_format")
    
    train_ds = ds["train"]
    train_ds = train_ds.map(lambda x: {"completion": x["chosen"]}, remove_columns=["chosen"])
    #train_ds = train_ds.filter(lambda example: len(example["text"]) <= 900)
    train_ds = train_ds.select(range(min(len(train_ds), 100000)))
    test_ds = ds["test"]
    test_ds = test_ds.map(lambda x: {"completion": x["chosen"]}, remove_columns=["chosen"])

    
    

elif args.dataset == "openai/webgpt_comparisons":
    print("Running webgpt_comparisons")
    test_ds = load_dataset(args.dataset, split=args.split)
    test_ds = test_ds["question"]

elif args.dataset == "mix":
    print("Running mixed_dataset3")
    test_ds = load_from_disk("/fsx/nuoyax/dataset/mixed_dataset3")
    test_ds = test_ds[args.split]
    filtered_ds = test_ds.filter(lambda example: len(example["prompt"]) <= 512)
    test_ds = filtered_ds["prompt"]

elif args.dataset == "mix-llama3":
    print("Running gsm8k")
    dataset = load_from_disk("/fsx/nuoyax/dataset/mix-llama3")
    train_ds = dataset["train"]
    test_ds = dataset["test"]
    #test_ds = test_ds.select(range(args.run_percent))
    #filtered_ds = test_ds.filter(lambda example: len(example["question"]) <= 512)
    train_ds = train_ds["text"]
    test_ds = test_ds["text"]
    #train_ds = train_ds["text"]

    



end_idx = int(len(test_ds) * (args.run_percent/100.))
print(f"[INFO]: {end_idx=}, {len(test_ds)=}")

#truncated_ds = test_ds[0:end_idx]
# random.seed(42)
# random.shuffle(test_ds)
# #truncated_ds = test_ds[chunk * end_idx:(chunk+1) * end_idx]
truncated_ds = test_ds
#random.seed(42)
#truncated_ds = random.sample(test_ds, end_idx)

print(f"{len(truncated_ds)=}")

print(f"[INFO]: Loading models ({args.llm1=}, {args.llm2=} {args.rm_model=})")
print("collab:", args.collab)
llm_list = [args.llm1, args.llm2, args.llm3]
llm_gpu_list = [args.llm_gpu_1, args.llm_gpu_2, args.llm_gpu_3]
search = ARGS(idx=idx, llm_list=llm_list, rm=args.rm_model, need_lora=args.need_lora, number=args.number, expname = args.expname, base_model=args.base_model, router_base_model=args.router_base_model, llama_base_model=args.tokenizer_base_model, sw_path=args.sw_path, router_path=args.router_path, llm_gpu_list=llm_gpu_list, collab=args.collab, rm_gpu=args.rm_gpu)
print(f"[INFO]: Done")
print(search.tokenizer1)

# train_dataset = Dataset.from_dict({"text": train_ds})
# #train_dataset = train_dataset.select(range(10))
# eval_dataset = Dataset.from_dict({"text": truncated_ds})
#train_dataset = train_ds.select(range(min(len(train_ds), 200000)))
train_dataset = train_ds
#train_dataset = train_ds.select(range(min(len(train_ds), 10)))
eval_dataset = test_ds
print(train_dataset[0])

for name, param in search.router.named_parameters():
    if "lora_" in name.lower():
        param.requires_grad = True
    elif "weight_proj" in name:
        param.requires_grad = True
    else:
        param.requires_grad = False
total_params = sum(p.numel() for p in search.router.parameters())
trainable_params = [(name, param) for name, param in search.router.named_parameters() if param.requires_grad]
trainable_num = sum(p.numel() for _, p in trainable_params)

print(f"Trainable parameters: {trainable_num} / {total_params} ({100 * trainable_num / total_params:.2f}%)")

for llm in [search.LLM1, search.LLM2, search.LLM3]:
    for param in llm.parameters():
        param.requires_grad = False

data_collator = DataCollatorForPromptCompletion(tokenizer=search.tokenizer1)
# 使用示例
#search.router = search.router.float()
#search.router.gradient_checkpointing_enable()
training_args = SFTConfig(
    output_dir=args.output_path,
    per_device_train_batch_size=1,  # 根据显存调整
    num_train_epochs=1,
    logging_steps=10,
    save_steps=2000,
    #evaluation_strategy='steps',
    lr_scheduler_type="cosine",
    eval_steps=100,
    save_total_limit=2,
    learning_rate=1e-5,
    report_to="none",
    max_grad_norm=1.0,
    dataset_text_field="text",
    bf16=True,
    max_length=700,
)

trainer = RouterSFTTrainer(
    model=search.router,   # 只训练router参数
    args=training_args,
    train_dataset=train_dataset,  
    eval_dataset=eval_dataset,
    tokenizer=search.tokenizer1,
    #data_collator = data_collator,
    #dataset_text_field="text",
    search_obj=search,
    callbacks=[],
)
# trainer = SFTTrainer(
#     model=search.router,   # 只训练router参数
#     args=training_args,
#     train_dataset=train_dataset,  
#     eval_dataset=eval_dataset,
#     #tokenizer=search.tokenizer1,
#     #data_collator = data_collator,
#     #dataset_text_field="text",
#     #search_obj=search,
#     callbacks=[],
# )
trainer.train()

search.router = search.router.merge_and_unload()
print("saving:")
if hasattr(search.router, "generation_config") and search.router.generation_config is not None:
        search.router.generation_config.use_cache = True

search.router.save_pretrained(args.output_path + "final_checkpoint")


