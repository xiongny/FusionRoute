from datasets import load_dataset
import json


dataset = load_dataset("openai/openai_humaneval")

with open("humaneval_test.jsonl", "w") as f:
    
    for sample in dataset["test"]:
        
        f.write(json.dumps(sample) + "\n")

print("Saved humaneval_test.jsonl with", len(dataset["test"]), "examples")
