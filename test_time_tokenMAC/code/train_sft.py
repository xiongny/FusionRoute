from transformers import Trainer, TrainingArguments
from trl import SFTTrainer
import torch
from torch.nn import functional as F
from datasets import load_dataset, load_from_disk, Dataset
import argparse
import json
import gc
from pathlib import Path
from tqdm import tqdm
from transfer_ma_train import ARGS
import time
import random
import pickle
import torch
import numpy as np
import pdb
from random import shuffle

def create_attention_mask(seq_len, bsz=1):
    return torch.ones((bsz, seq_len))

class RouterSFTTrainer(SFTTrainer):
    def __init__(self, search_obj, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.search = search_obj  # 你的 search 对象，包含router和generate
    
    def compute_loss(self, model, inputs, return_outputs=False):
        
        tokens = inputs["input_ids"]  # [batch_size, seq_len]
        tokens_0 = tokens.to("cuda:0")
        tokens_1 = tokens.to("cuda:1")
        tokens_2 = tokens.to("cuda:2")
        tokens_3 = tokens.to("cuda:3")
        #tokens = self.search.tokenizer1(text, return_tensors="pt", truncation=True, max_length=512).input_ids.to(model.device)
        # 调用generate，获取all_logits
        router = self.search.router
        LLM1 = self.search.LLM1
        LLM2 = self.search.LLM2
        LLM3 = self.search.LLM3
        LLM4 = self.search.LLM4
        router_output, router_scores = router(**router.prepare_inputs_for_generation(input_ids = tokens, attention_mask=create_attention_mask(tokens.shape[1], tokens.shape[0]).to(router.device)))
        #print(router_scores.requires_grad)
        #print("tokens", tokens.device, model.device)
        # out1 = LLM1(**LLM1.prepare_inputs_for_generation(input_ids=tokens, attention_mask=create_attention_mask(tokens.shape[1], tokens.shape[0]).to(model.device)))
        # out2 = LLM2(**LLM2.prepare_inputs_for_generation(input_ids=tokens, attention_mask=create_attention_mask(tokens.shape[1], tokens.shape[0]).to(model.device)))
        # out3 = LLM3(**LLM3.prepare_inputs_for_generation(input_ids=tokens, attention_mask=create_attention_mask(tokens.shape[1], tokens.shape[0]).to(model.device)))
        # out4 = LLM4(**LLM4.prepare_inputs_for_generation(input_ids=tokens, attention_mask=create_attention_mask(tokens.shape[1], tokens.shape[0]).to(model.device)))
        # logits1 = out1.logits[:, :-1, :]  # 形状 (batch_size, seq_len, vocab_size)
        # logits2 = out2.logits[:, :-1, :]
        # logits3 = out3.logits[:, :-1, :]
        # logits4 = out4.logits[:, :-1, :]
        logits_list = []

        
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
        logits3 = out3.logits[:, :-1, :]
        

        out4 = LLM4(**LLM4.prepare_inputs_for_generation(
                input_ids=tokens_3, 
                attention_mask=create_attention_mask(tokens_3.shape[1], tokens_3.shape[0]).to("cuda:3")
        ))
        logits4 = out4.logits[:, :-1, :]
        
        logits1 = logits1.to(router.device)
        logits2 = logits2.to(router.device)
        logits3 = logits3.to(router.device)
        logits4 = logits4.to(router.device)
        router_scores = router_scores[:, :-1, :]
        #router_scores = torch.clamp(router_scores, min=-10.0, max=10.0)

        router_scores = torch.softmax(router_scores, dim=-1)
        

        #router_scores = torch.clamp(router_scores, min=1e-3, max=1.0)
        #print("router-scores.shape:", router_scores.shape)
        #print("logits1.shape:", logits1.shape)

        all_logits = torch.stack([logits1, logits2, logits3, logits4], dim=2)

        # 扩展 router_scores 的最后一维，变成 [batch_size, seq_len, 4, 1]
        router_scores_expanded = router_scores.unsqueeze(-1)

        # 按照 router 权重加权平均
        combined_logits = (all_logits * router_scores_expanded).sum(dim=2)

        
        
        shift_labels = tokens[:, 1:].contiguous()
        #print("shift_labels:", shift_labels)
        #print("shift_labels unique:", torch.unique(shift_labels))
        padding_token_id = self.search.tokenizer1.pad_token_id
        loss_fct = torch.nn.CrossEntropyLoss(ignore_index=padding_token_id)

        loss = loss_fct(
            combined_logits.view(-1, combined_logits.size(-1)),
            shift_labels.view(-1)
        )
        
        assert not torch.isnan(router_scores).any(), "router_scores contains NaN!"
       
        #print("loss:", loss)
        #print("router_score:", router_scores)
        
        router_logits = router_output.logits[:, :-1, :]  # [batch, seq_len, vocab]
        router_logits = router_logits.to(router.device)  # 确保在 router 的设备上

            # 用同样的 shift_labels
        router_lm_loss = loss_fct(
                router_logits.contiguous().view(-1, router_logits.size(-1)),
                shift_labels.view(-1)
        )

            # 总loss = MoE加权loss + router本身的loss
        total_loss = loss + router_lm_loss
        #total_loss = loss
        del out1
        del out2
        del out3
        del out4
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
parser.add_argument("--llm4", type=str)
parser.add_argument("--max_new_token", type=int, default=400)
parser.add_argument("--idx", type=int, default=-1)

parser.add_argument("--llm_gpu_1", type=str, default="cuda:0")
parser.add_argument("--llm_gpu_2", type=str, default="cuda:0")
parser.add_argument("--llm_gpu_3", type=str, default="cuda:1")
parser.add_argument("--llm_gpu_4", type=str, default="cuda:1")
parser.add_argument("--rm_gpu", type=str, default="cuda:1")
parser.add_argument("--recover", action='store_true', default = False)

parser.add_argument("--config", type=str)

parser.add_argument("--out_file", type=str)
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
idx = args.idx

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
    print("Running HuggingFaceH4/ultrafeedback_binarized")
    train_ds = load_dataset("HuggingFaceH4/ultrafeedback_binarized", split="train_prefs")
    test_ds = load_dataset("HuggingFaceH4/ultrafeedback_binarized", split=args.split)
    train_ds = train_ds.filter(lambda example: len(example["prompt"]) + len(example["chosen"][1]["content"]) <= 800)
    train_ds = [ 
        "\n\nUser: " + example["prompt"] + "\n\nAssistant: " + example["chosen"][1]["content"]
        for example in train_ds
    ]
    test_ds = test_ds.filter(lambda example: len(example["prompt"])+ len(example["chosen"][1]["content"]) <= 800)
    test_ds = [ 
        "\n\nUser: " + example["prompt"] + "\n\nAssistant: " + example["chosen"][1]["content"]
        for example in test_ds
    ]
    
    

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
    



end_idx = int(len(test_ds) * (args.run_percent/100.))
print(f"[INFO]: {end_idx=}, {len(test_ds)=}")

#truncated_ds = test_ds[0:end_idx]
random.seed(42)
random.shuffle(test_ds)
truncated_ds = test_ds[chunk * end_idx:(chunk+1) * end_idx]
#random.seed(42)
#truncated_ds = random.sample(test_ds, end_idx)

print(f"{len(truncated_ds)=}")

print(f"[INFO]: Loading models ({args.llm1=}, {args.llm2=} {args.rm_model=})")
print("collab:", args.collab)
llm_list = [args.llm1, args.llm2, args.llm3, args.llm4]
llm_gpu_list = [args.llm_gpu_1, args.llm_gpu_2, args.llm_gpu_3, args.llm_gpu_4]
search = ARGS(idx=idx, llm_list=llm_list, rm=args.rm_model, number=args.number, expname = args.expname, base_model=args.base_model, router_base_model=args.router_base_model, llama_base_model=args.tokenizer_base_model, sw_path=args.sw_path, router_path=args.router_path, llm_gpu_list=llm_gpu_list, collab=args.collab, rm_gpu=args.rm_gpu)
print(f"[INFO]: Done")

train_dataset = Dataset.from_dict({"text": train_ds})
#train_dataset = train_dataset.select(range(10))
eval_dataset = Dataset.from_dict({"text": truncated_ds})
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

for llm in [search.LLM1, search.LLM2, search.LLM3, search.LLM4]:
    for param in llm.parameters():
        param.requires_grad = False


# 使用示例
#search.router = search.router.float()

training_args = TrainingArguments(
    output_dir='/fsx/nuoyax/checkpoints/ultrafeedback/router-directlysft',
    per_device_train_batch_size=1,  # 根据显存调整
    num_train_epochs=2,
    logging_steps=10,
    save_steps=500,
    evaluation_strategy='steps',
    eval_steps=50,
    save_total_limit=2,
    learning_rate=1e-4,
    report_to=[],
    max_grad_norm=1.0,
)

trainer = RouterSFTTrainer(
    model=search.router,   # 只训练router参数
    args=training_args,
    train_dataset=train_dataset,  
    eval_dataset=eval_dataset,
    tokenizer=search.tokenizer1,
    dataset_text_field="text",
    search_obj=search,
)

trainer.train()

search.router = search.router.merge_and_unload()
print("saving:")

search.router.save_pretrained("/fsx/nuoyax/checkpoints/ultrafeedback/router-directlysft/final_checkpoint")


