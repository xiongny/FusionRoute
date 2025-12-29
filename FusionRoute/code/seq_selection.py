import json
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch



file1 = "result/mergebench_gemma2/base_model/codemodel_math500.jsonl"
file2 = "result/mergebench_gemma2/base_model/mathmodel_math500.jsonl"
file3 = "result/mergebench_gemma2/base_model/instructmodel_math500.jsonl"
output_file = "result/mergebench_gemma2/base_model/seq_select_math500.jsonl"
reward_model_name = "weqweasdas/RM-Gemma-2B"
#reward_model_name = "Ray2333/reward-model-Mistral-7B-instruct-Unified-Feedback"   # !!!修改为你的reward model路径!!!
device ="cuda"


# --------------------  加载文件 (每行为list)  --------------------
def load_jsonl_as_list(path):
    data = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:                        # 每行读取成 list
            data.append(json.loads(line.strip()))
    return data


data1 = load_jsonl_as_list(file1)[0]  # 第一行即500个
data2 = load_jsonl_as_list(file2)[0]
data3 = load_jsonl_as_list(file3)[0]

assert len(data1) == len(data2) == len(data3)


# --------------------  加载reward model  --------------------
tokenizer = AutoTokenizer.from_pretrained(reward_model_name)
model = AutoModelForSequenceClassification.from_pretrained(reward_model_name).to(device)
model.eval()


# --------------------  reward 计算函数  --------------------
@torch.no_grad()
def get_reward(text):
    inputs = tokenizer(text, return_tensors="pt", truncation=True).to(device)
    outputs = model(**inputs)
    reward = outputs.logits.squeeze().item()   # 不同模型可能需要根据 output 结构调整
    return reward


# --------------------  遍历对齐index选择reward最高response  --------------------
result = []
for i in tqdm(range(len(data1))):
    cands = [data1[i], data2[i], data3[i]]
    scores = [get_reward(c["response"]) for c in cands]

    best = cands[scores.index(max(scores))]
    best["reward"] = max(scores)  # 也可写入score便于调试
    result.append(best)


# --------------------  写出到seq_select.jsonl --------------------
with open(output_file, "w", encoding="utf-8") as f:
    f.write(json.dumps(result, ensure_ascii=False) + "\n")


print(f"已完成! 共输出 {len(result)} 条到 {output_file}")
