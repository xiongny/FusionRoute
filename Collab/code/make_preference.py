from datasets import load_from_disk, Dataset
from transformers import AutoTokenizer, AutoModelForCausalLM, AutoModelForSequenceClassification
import torch
from tqdm import tqdm
import argparse
import threading

parser = argparse.ArgumentParser()
parser.add_argument("--dataset", type=str, required=True)
parser.add_argument("--llm1", type=str, required=True)
parser.add_argument("--llm2", type=str, required=True)
parser.add_argument("--llm3", type=str, required=True)
parser.add_argument("--reward", type=str, required=True)
parser.add_argument("--output_path", type=str, required=True)
parser.add_argument("--batch_size", type=int, default=16)
args = parser.parse_args()

# === 加载数据 ===
dataset = load_from_disk(args.dataset)["train"].select(range(10000))
prompts = dataset["prompt"]
completions = dataset["completion"]

# === 加载 LLMs 到不同 GPU ===
llm_names = [args.llm1, args.llm2, args.llm3]
devices = ["cuda:0", "cuda:1", "cuda:2"]

llms = []
tokenizer_list = []
for name, device in zip(llm_names, devices):
    tokenizer = AutoTokenizer.from_pretrained(name, padding_side="left")
    tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(name, device_map={"": device}, torch_dtype=torch.bfloat16).eval()
    tokenizer_list.append(tokenizer)
    llms.append(model)

# === 加载 reward model 到 GPU:3 ===
rm_tokenizer = AutoTokenizer.from_pretrained(args.reward)
reward_model = AutoModelForSequenceClassification.from_pretrained(
    args.reward, device_map={"": "cuda:3"}, torch_dtype=torch.bfloat16
).eval()

# === 生成函数（支持 batch）===
def generate_batch(model, tokenizer, prompts, max_new_tokens=400):
    inputs = tokenizer(prompts, return_tensors="pt", padding=True, truncation=True).to(model.device)
    with torch.no_grad():
        outputs = model.generate(
            input_ids=inputs["input_ids"],
            attention_mask=inputs["attention_mask"],
            max_new_tokens=max_new_tokens,
            do_sample=False,
        )
    generations = []
    for i in range(len(prompts)):
        input_len = inputs["input_ids"].shape[1]
        generated = outputs[i][input_len:]
        generations.append(tokenizer.decode(generated, skip_special_tokens=True))
    return generations

# === reward 打分 ===
def reward_batch(prompts, responses):
    texts = [p + r for p, r in zip(prompts, responses)]
    inputs = rm_tokenizer(texts, return_tensors="pt", padding=True, truncation=True, max_length=1024).to("cuda:3")
    with torch.no_grad():
        scores = reward_model(**inputs).logits.squeeze(-1)
    return scores.tolist()

# === 多线程生成 ===
def thread_fn(llm, tok, prompt_batch, output_list, idx):
    output_list[idx] = generate_batch(llm, tok, prompt_batch)

# === 主循环 ===
new_data = {"prompt": [], "chosen": [], "rejected": []}
B = args.batch_size

for i in tqdm(range(0, len(prompts), B)):
    prompt_batch = prompts[i:i+B]
    comp_batch = completions[i:i+B]

    output_list = [None] * len(llms)
    threads = []

    for idx, (llm, tok) in enumerate(zip(llms, tokenizer_list)):
        t = threading.Thread(target=thread_fn, args=(llm, tok, prompt_batch, output_list, idx))
        threads.append(t)
        t.start()

    for t in threads:
        t.join()

    # 加入原始completion
    output_list.append(comp_batch)

    # [batch_size][num_candidates]
    all_responses = list(map(list, zip(*output_list)))

    for prompt, candidates in zip(prompt_batch, all_responses):
        scores = reward_batch([prompt]*len(candidates), candidates)
        sorted_idx = torch.tensor(scores).argsort(descending=True)
        chosen = candidates[sorted_idx[0].item()]
        rejected = candidates[sorted_idx[2].item()]  # 用第二高分作为 rejected
        print("reward:", scores)
        print("prompt:", prompt, chosen)

        new_data["prompt"].append(prompt)
        new_data["chosen"].append(chosen)
        new_data["rejected"].append(rejected)

# === 保存结果 ===
new_dataset = Dataset.from_dict(new_data)
new_dataset.save_to_disk(args.output_path)
print(f"✅ Saved to {args.output_path}")
