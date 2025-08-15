import re
import torch
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM
import json

dataset = load_dataset("openai/gsm8k", "main", split="test")

def extract_answer(text):
    #Match "The answer is ..." with number
    match = re.search(r"The answer is (\d+\.?\d*)", text)
    if match:
        return match.group(1)
    # Fallback: use last number
    numbers = re.findall(r"[-+]?\d*\.?\d+", text)
    return numbers[-1] if numbers else None

def evaluate(n_samples=100, read_path="result/llamainstruct_instruct_gsm8k.jsonl"):
    correct = 0
    results = []
    read_results = []
    with open(read_path, "r", encoding="utf-8") as f:
        for line in f:
            read_results.append(json.loads(line))

    for i, item in enumerate(dataset.select(range(n_samples))):
        question, gold = item["question"], item["answer"]
        pred_answer = read_results[i]["response"]
        pred_answer = re.split("\n\nProblem:", pred_answer, flags=re.IGNORECASE)[0]
        pred_answer = re.split("\n\nQuestion:", pred_answer, flags=re.IGNORECASE)[0]
        pred_answer = re.split("### system:", pred_answer, flags=re.IGNORECASE)[0]
        #if read_path == "result/code_gsm8k.jsonl":
        #pred_answer = re.split("answer is", pred_answer, flags=re.IGNORECASE)[0]

        pred_answer = extract_answer(pred_answer)
        
        
        gold_answer = extract_answer(gold)

        is_correct = pred_answer is not None and pred_answer.replace(",", "") == gold_answer.replace(",", "")
        correct += is_correct

        
        print(f"\n--- Sample {i+1} ---")
        #print(f"Question: {question}")
        print(f"Gold Answer: {gold_answer} | Predicted Answer: {pred_answer}")
        print("✅ Correct" if is_correct else "❌ Incorrect")

    accuracy = correct / n_samples
    print(f"\nFinal Accuracy over {n_samples} samples: {accuracy:.2%}")

evaluate(n_samples=200, read_path="result/llamainstruct_instruct_gsm8k.jsonl")


