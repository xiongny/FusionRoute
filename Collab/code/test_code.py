

import torch
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM, AutoModelForSequenceClassification
from tqdm import tqdm

# === 选择模型 ===
#policy_model_name = "rombodawg/Llama-3-8B-Instruct-Coder"
#policy_model_name = "MergeBench/Llama-3.1-8B_math"
#policy_model_name = "meta-llama/Llama-3.1-8B-Instruct"
#policy_model_name = "MergeBench/Llama-3.1-8B-Instruct_instruction"
policy_model_name = "MergeBench/Llama-3.1-8B_coding"
tokenizer_name = "meta-llama/Llama-3.1-8B-Instruct"
reward_model_name = "reciprocate/mistral-7b-gsm8k-code-rm"
save_path = "result/coding_mbpp.jsonl"
print("model_name:", policy_model_name)
print("save_path:", save_path)

# === 加载模型和 tokenizer ===
policy_tokenizer = AutoTokenizer.from_pretrained(tokenizer_name, use_fast=False)
policy_model = AutoModelForCausalLM.from_pretrained(
    policy_model_name, torch_dtype=torch.bfloat16, device_map="auto"
)
policy_model.eval()

reward_tokenizer = AutoTokenizer.from_pretrained(reward_model_name)
reward_model = AutoModelForSequenceClassification.from_pretrained(
    reward_model_name, torch_dtype=torch.bfloat16, device_map="auto"
)
reward_model.eval()

# === 加载 MBPP 数据集 ===
dataset = load_dataset("google-research-datasets/mbpp",   split="test")  # 只用前10个样本以加快测试
dataset = dataset.select(range(200))

# === 构造 Prompt -> 生成代码 -> 打分 ===
def generate_code(prompt, max_tokens=256):
    input_text = f"Below is an instruction that describes a task, Write a response that appropriately completes the request. \n\nInstruction: {prompt} \n\n"
    inputs = policy_tokenizer(input_text, return_tensors="pt").to(policy_model.device)
    with torch.no_grad():
        outputs = policy_model.generate(
            **inputs,
            max_new_tokens=max_tokens,
            do_sample=True,
            temperature=0.7,
            pad_token_id=policy_tokenizer.eos_token_id
        )
    generated = policy_tokenizer.decode(outputs[0], skip_special_tokens=True)
    return generated[len(input_text):]
    

def score_code(prompt, code):
    full_input = f"<|prompter|>\n{prompt}\n<|assistant|>\n{code}"
    inputs = reward_tokenizer(full_input, return_tensors="pt", truncation=True, max_length=2048).to(reward_model.device)
    with torch.no_grad():
        reward = reward_model(**inputs).logits.item()
    return reward

import json
from tqdm import tqdm

results = []
total_reward = 0.0

with open(save_path, "w", encoding="utf-8") as fout:
    for idx, example in tqdm(enumerate(dataset)):
        prompt = example["text"]
        example_id = example["task_id"] if "task_id" in example else example.get("id", None)

        code = generate_code(prompt)
        print("code:", code)
        reward = score_code(prompt, code)

        total_reward += reward

        # 只写 prompt, code, id 到文件
        fout.write(json.dumps({
            "id": idx,
            "prompt": prompt,
            "response": code
        }) + "\n")

# === 打印平均 reward ===
avg_reward = total_reward / len(dataset)
print(f"\n🔥 Average Reward on MBPP[:{len(dataset)}]: {avg_reward:.4f}")
with open(save_path, "a", encoding="utf-8") as fout:
    # 写之前的jsonl内容（假设在之前循环里写了很多行）

    # 写这行统计信息到文件（换行分隔）
    fout.write(f"\n Average Reward on MBPP[:{len(dataset)}]: {avg_reward:.4f}\n")



# import torch
# from datasets import load_dataset
# from transformers import AutoTokenizer, AutoModelForCausalLM, AutoModelForSequenceClassification
# from tqdm import tqdm
# import json

# # === 选择模型 ===
# policy_model_name = "meta-llama/Llama-3.1-8B-Instruct"
# tokenizer_name = "meta-llama/Llama-3.1-8B-Instruct"
# reward_model_name = "reciprocate/mistral-7b-gsm8k-code-rm"
# save_path = "result/base_humaneval.jsonl"

# print("model_name:", policy_model_name)
# print("save_path:", save_path)

# # === 加载模型和 tokenizer ===
# policy_tokenizer = AutoTokenizer.from_pretrained(tokenizer_name, use_fast=False)
# policy_model = AutoModelForCausalLM.from_pretrained(
#     policy_model_name, torch_dtype=torch.bfloat16, device_map="auto"
# )
# policy_model.eval()

# reward_tokenizer = AutoTokenizer.from_pretrained(reward_model_name)
# reward_model = AutoModelForSequenceClassification.from_pretrained(
#     reward_model_name, torch_dtype=torch.bfloat16, device_map="auto"
# )
# reward_model.eval()

# # === 加载 HumanEval 数据集 ===
# dataset = load_dataset("openai_humaneval", split="test")
# dataset = dataset.select(range(164))  # 所有 HumanEval 任务

# # === 生成代码 ===
# def generate_code(prompt, max_tokens=256):
#     # HumanEval的prompt就是一个函数开头
#     inputs = policy_tokenizer(prompt, return_tensors="pt").to(policy_model.device)
#     with torch.no_grad():
#         outputs = policy_model.generate(
#             **inputs,
#             max_new_tokens=max_tokens,
#             do_sample=True,
#             temperature=0.7,
#             pad_token_id=policy_tokenizer.eos_token_id
#         )
#     generated = policy_tokenizer.decode(outputs[0], skip_special_tokens=True)
#     return generated[len(prompt):]  # 去掉 prompt 部分，保留补全

# # === 打分 ===
# def score_code(prompt, code):
#     full_input = f"<|prompter|>\n{prompt}\n<|assistant|>\n{code}"
#     inputs = reward_tokenizer(full_input, return_tensors="pt", truncation=True, max_length=2048).to(reward_model.device)
#     with torch.no_grad():
#         reward = reward_model(**inputs).logits.item()
#     return reward

# # === 主循环 ===
# results = []
# total_reward = 0.0

# with open(save_path, "w", encoding="utf-8") as fout:
#     for idx, example in tqdm(enumerate(dataset), total=len(dataset)):
#         prompt = example["prompt"]
#         task_id = example["task_id"]

#         code = generate_code(prompt)
#         reward = score_code(prompt, code)

#         print("code:", code)

#         total_reward += reward

#         fout.write(json.dumps({
#             "id": task_id,
#             "prompt": prompt,
#             "response": code
#         }) + "\n")

# # === 打印并保存平均 reward ===
# avg_reward = total_reward / len(dataset)
# print(f"\n🔥 Average Reward on HumanEval[:{len(dataset)}]: {avg_reward:.4f}")
# with open(save_path, "a", encoding="utf-8") as fout:
#     fout.write(f"\n Average Reward on HumanEval[:{len(dataset)}]: {avg_reward:.4f}\n")
