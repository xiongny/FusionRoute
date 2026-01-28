import json
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch



file1 = "result/mergebench_gemma2/base_model/codemodel_math500.jsonl"
file2 = "result/mergebench_gemma2/base_model/mathmodel_math500.jsonl"
file3 = "result/mergebench_gemma2/base_model/instructmodel_math500.jsonl"
output_file = "result/mergebench_gemma2/base_model/seq_select_math500.jsonl"
reward_model_name = "weqweasdas/RM-Gemma-2B"
#reward_model_name = "Ray2333/reward-model-Mistral-7B-instruct-Unified-Feedback" 
device ="cuda"


def load_jsonl_as_list(path):
    data = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f: 
            data.append(json.loads(line.strip()))
    return data


data1 = load_jsonl_as_list(file1)[0] 
data2 = load_jsonl_as_list(file2)[0]
data3 = load_jsonl_as_list(file3)[0]

assert len(data1) == len(data2) == len(data3)



tokenizer = AutoTokenizer.from_pretrained(reward_model_name)
model = AutoModelForSequenceClassification.from_pretrained(reward_model_name).to(device)
model.eval()



@torch.no_grad()
def get_reward(text):
    inputs = tokenizer(text, return_tensors="pt", truncation=True).to(device)
    outputs = model(**inputs)
    reward = outputs.logits.squeeze().item() 
    return reward



result = []
for i in tqdm(range(len(data1))):
    cands = [data1[i], data2[i], data3[i]]
    scores = [get_reward(c["response"]) for c in cands]

    best = cands[scores.index(max(scores))]
    best["reward"] = max(scores) 
    result.append(best)



with open(output_file, "w", encoding="utf-8") as f:
    f.write(json.dumps(result, ensure_ascii=False) + "\n")


print(f"Save {len(result)} sentences to {output_file}")
