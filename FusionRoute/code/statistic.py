import json
from collections import Counter
import matplotlib.pyplot as plt

with open("result/base/routercombine_fixed_0.jsonl", "r", encoding="utf-8") as f:
    data = json.load(f)  # 注意是 load 不是 loads

counter = Counter()

for item in data:
    #print(item)
    for model_index in item["model_index"]:
        model_id = model_index[0]
        counter[model_id] += 1

# 输出
bg_colors = {
    0: (255/255, 220/255, 220/255),
    1: (200/255, 220/255, 255/255),
    2: (220/255, 255/255, 220/255),
    3: (255/255, 255/255, 200/255),  # 浅黄
    4: (255/255, 200/255, 255/255),  # 浅粉紫
    5: (200/255, 255/255, 255/255),  # 浅青
}

colors = [bg_colors[i] for i in range(6)]
total = sum(counter.values())

for i in range(3):  # 如果你只关心 0、1、2
    percentage = counter[i] / total * 100 if total > 0 else 0
    print(f"{i}: {counter[i]} ({percentage:.2f}%)")

#total = sum(counter)

# 计算百分比

# 画直方图
ct_list = [8.91, 5.71, 12.36, 13.85, 12.76, 14.43]
plt.bar(range(6), ct_list, tick_label=["math", "code", "instruction", "Collab", "Fine-tune", "Ours"], color=colors)
plt.xlabel('Agents')
plt.ylabel('Reward')
plt.title('Comparison')
plt.ylim(5, None)
plt.savefig("histogram.png")

