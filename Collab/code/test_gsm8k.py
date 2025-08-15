import re
import torch
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM

# Step 1: Load model and tokenizer (change to your model path if needed)
#model_name = "MergeBench/Llama-3.1-8B_math"  # or your own model path
#model_name = "rombodawg/rombos_Replete-Coder-Llama3-8B"
#model_name = "rombodawg/Llama-3-8B-Instruct-Coder"

#model_name = "meta-llama/Llama-3.1-8B-Instruct"
model_name = "MergeBench/Llama-3.1-8B_coding"
#model_name = "MergeBench/Llama-3.1-8B-Instruct_instruction"
tokenizer_name = "meta-llama/Llama-3.1-8B-Instruct"
save_path = "result/coding_gsm8k.jsonl"
tokenizer = AutoTokenizer.from_pretrained(tokenizer_name, use_fast=False)
print("model_name:", model_name)
print("save_path:", save_path)

model = AutoModelForCausalLM.from_pretrained(
    model_name,
    device_map="auto",
    torch_dtype=torch.float16
)
model.eval()

# Step 2: Load GSM8K validation set (1319 examples)
dataset = load_dataset("openai/gsm8k", "main", split="test")

# Step 3: Prompt formatting
def make_prompt(question):
    return f"""Below is an instruction that describes a task, Write a response that appropriately completes the request." \n\nInstruction: {question} \n\n """

# Step 4: Extract numeric answer from model output
def extract_answer(text):
    # Match "The answer is ..." with number
    match = re.search(r"The answer is (\d+\.?\d*)", text)
    if match:
        return match.group(1)
    # Fallback: use last number
    numbers = re.findall(r"[-+]?\d*\.?\d+", text)
    return numbers[-1] if numbers else None

# Step 5: Run inference on a single question
@torch.no_grad()
def generate_answer(question, max_new_tokens=256):
    prompt = make_prompt(question)
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    outputs = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        temperature=0.7
    )
    full_output = tokenizer.decode(outputs[0], skip_special_tokens=True)
    return full_output[len(prompt):]  # remove prompt from generated text

# Step 6: Evaluation loop
import json

def evaluate(n_samples=100, save_path="gsm8k_predictions.jsonl"):
    correct = 0
    results = []

    for i, item in enumerate(dataset.select(range(n_samples))):
        question, gold = item["question"], item["answer"]
        prediction = generate_answer(question)
        pred_answer = extract_answer(prediction)
        gold_answer = extract_answer(gold)

        is_correct = pred_answer is not None and pred_answer.replace(",", "") == gold_answer.replace(",", "")
        correct += is_correct

        result = {
            "id": i,
            "prompt": question,
            "response": prediction,
        }
        results.append(result)

        print(f"\n--- Sample {i+1} ---")
        print(f"Question: {question}")
        print(f"Gold Answer: {gold_answer} | Predicted Answer: {pred_answer}")
        print("✅ Correct" if is_correct else "❌ Incorrect")

    accuracy = correct / n_samples
    print(f"\nFinal Accuracy over {n_samples} samples: {accuracy:.2%}")

    # 保存为 JSONL 文件
    with open(save_path, "w", encoding="utf-8") as f:
        for item in results:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")


# Run
if __name__ == "__main__":
    evaluate(n_samples=200, save_path=save_path)  # You can change this to 20 or 1000
