# from datasets import load_dataset
# from transformers import AutoTokenizer, AutoModelForCausalLM, AutoModelForSequenceClassification
# from tqdm import tqdm
# import torch

# # 1. 加载 TriviaQA 数据集（这里用'setup'分为train/test/dev，也可以根据需要换）
# dataset = load_dataset("mandarjoshi/trivia_qa", "rc", split="test")
# #dataset = dataset.select(range(10))

# # 2. 加载 reward 模型和 tokenizer
# rm_name = "Skywork/Skywork-Reward-V2-Llama-3.1-8B"
# policy_model_name = "MergeBench/Llama-3.1-8B_math"
# tokenizer_name = "meta-llama/Llama-3.1-8B-Instruct"
# save_path="result/math_qa.jsonl"

# policy_tokenizer = AutoTokenizer.from_pretrained(tokenizer_name, use_fast=False)
# policy_model = AutoModelForCausalLM.from_pretrained(
#     policy_model_name, torch_dtype=torch.bfloat16, device_map="auto"
# )
# policy_model.eval()

# rm_tokenizer = AutoTokenizer.from_pretrained(rm_name, use_fast=False)
# rm = AutoModelForSequenceClassification.from_pretrained(rm_name)
# rm.eval()
# device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# rm.to(device)

# # 3. 定义reward计算函数
# def compute_reward(question, answer):
#     # reward模型输入格式示例：拼接question和answer
#     input_text = f"Question: {question}\nAnswer: {answer}"
#     inputs = tokenizer(input_text, return_tensors="pt", truncation=True, max_length=512).to(device)
#     with torch.no_grad():
#         outputs = rm(**inputs)
#     # 假设输出是回归分数（单个标量），或者二分类logits，按具体模型改
#     scores = outputs.logits.squeeze().cpu().item()
#     return scores

# def generate_code(prompt, max_tokens=256):
#     input_text = f"Below is an instruction that describes a task, Write a response that appropriately completes the request. \n\nInstruction: {prompt} \n\n"
#     inputs = policy_tokenizer(input_text, return_tensors="pt").to(policy_model.device)
#     with torch.no_grad():
#         outputs = policy_model.generate(
#             **inputs,
#             max_new_tokens=max_tokens,
#             do_sample=True,
#             temperature=0.7,
#             pad_token_id=policy_tokenizer.eos_token_id
#         )
#     generated = policy_tokenizer.decode(outputs[0], skip_special_tokens=True)
#     return generated[len(input_text):]

# # 4. evaluate过程
# def evaluate(dataset, max_samples=100, save_path="math.jsonl"):
#     total_reward = 0
#     results = []

#     for i, example in enumerate(tqdm(dataset.select(range(max_samples)))):
#         question = example["question"]

#         # 直接调用已有的 generate_code 生成答案
#         pred_answer = generate_code(question).strip()

#         # 直接调用已有的 compute_reward 计算reward
#         reward = compute_reward(question, pred_answer)
#         total_reward += reward

#         results.append({
#             "id": i,
#             "prompt": question,
#             "response": pred_answer,
#         })

#         print(f"\nSample {i+1}:")
#         print(f"Question: {question}")
#         print(f"Predicted Answer: {pred_answer}")
#         print(f"Reward: {reward:.4f}")

#     avg_reward = total_reward / max_samples if max_samples > 0 else 0
#     print(f"\n🔥 Average Reward on TriviaQA [{max_samples}] samples: {avg_reward:.4f}")
#     with open(save_path, "w", encoding="utf-8") as f:
#         for item in results:
#             f.write(json.dumps(item, ensure_ascii=False) + "\n")
#         f.write(f"\n Average Reward on QA[:{len(dataset)}]: {avg_reward:.4f}\n")

        

#     return results




# results = evaluate(dataset, max_samples=3, save_path=save_path)




import json
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM, AutoModelForSequenceClassification
from tqdm import tqdm
import torch

# 1. 加载 OpenInstruct 数据集（这里用默认 split "train" 或 "test"，你可以根据需要选）
dataset = load_dataset("hakurei/open-instruct-v1", split="train")  # Huggingface 上的 openinstruct 数据集

# 2. 加载 reward 模型和 tokenizer
rm_name = "Skywork/Skywork-Reward-V2-Llama-3.1-8B"
#policy_model_name = "MergeBench/Llama-3.1-8B_math"
#policy_model_name = "MergeBench/Llama-3.1-8B-Instruct_instruction"
policy_model_name = "MergeBench/Llama-3.1-8B_coding"
#policy_model_name = "meta-llama/Llama-3.1-8B-Instruct"
#policy_model_name = "rombodawg/Llama-3-8B-Instruct-Coder"
tokenizer_name = "meta-llama/Llama-3.1-8B-Instruct"
save_path = "result/coding_openinstruct.jsonl"
print("model_name:", policy_model_name)
print("save_path:", save_path)

policy_tokenizer = AutoTokenizer.from_pretrained(tokenizer_name, use_fast=False)
policy_model = AutoModelForCausalLM.from_pretrained(
    policy_model_name, torch_dtype=torch.bfloat16, device_map="auto"
)
policy_model.eval()

rm_tokenizer = AutoTokenizer.from_pretrained(rm_name)
print("rm_tokenizer:", type(rm_tokenizer))
rm = AutoModelForSequenceClassification.from_pretrained(rm_name)
rm.eval()
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
rm.to(device)

# 3. 定义reward计算函数
def compute_reward(question, answer):
    input_text = f"Question: {question}\nAnswer: {answer}"
    print("rm_tokenizer:", type(rm_tokenizer))
    inputs = rm_tokenizer(input_text, return_tensors="pt", truncation=True, max_length=512).to(device)
    with torch.no_grad():
        outputs = rm(**inputs)
    scores = outputs.logits.squeeze().cpu().item()
    return scores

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

# 4. evaluate过程
def evaluate(dataset, max_samples=100, save_path="openinstruct_eval.jsonl"):
    total_reward = 0
    results = []

    # OpenInstruct的字段通常是 'instruction'，有时还带 'input' 和 'output'，这里只用 'instruction'
    for i, example in enumerate(tqdm(dataset.select(range(max_samples)))):
        prompt = example["instruction"] + example["input"]

        pred_answer = generate_code(prompt).strip()
        reward = compute_reward(prompt, pred_answer)
        total_reward += reward

        results.append({
            "id": i,
            "prompt": prompt,
            "response": pred_answer,
        })

        print(f"\nSample {i+1}:")
        print(f"Instruction: {prompt}")
        print(f"Predicted Response: {pred_answer}")
        print(f"Reward: {reward:.4f}")

    avg_reward = total_reward / max_samples if max_samples > 0 else 0
    print(f"\n🔥 Average Reward on OpenInstruct [{max_samples}] samples: {avg_reward:.4f}")

    with open(save_path, "w", encoding="utf-8") as f:
        for item in results:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
        f.write(f"\n Average Reward on OpenInstruct[:{max_samples}]: {avg_reward:.4f}\n")

    return results

results = evaluate(dataset, max_samples=200, save_path=save_path)

