from datasets import load_dataset, Dataset, DatasetDict
import argparse

# 1. 加载

parser = argparse.ArgumentParser()
parser.add_argument("--dataset", type=str, required=True, help="Dataset name or path")
parser.add_argument("--output_path", type=str, required=True, help="Where to save processed dataset")
args = parser.parse_args()

ds = load_dataset(args.dataset, split="train")

# Get the categories of the source dataset
# ['airoboros2.2', 'CamelAI', 'caseus_custom', ...]

# Filter for a subset
ds_filtered = ds.filter(lambda x : x["source"] in ["metamath", "EvolInstruct_70k", "airoboros2.2"], num_proc=4)
train_dataset = ds_filtered.filter(lambda example: len(example["prompt"])  <= 300)

print("After Filetring:", len(train_dataset))
train_dataset = train_dataset.shuffle()
test_dataset_tmp = train_dataset.select(range(500))

train_dataset = train_dataset.select(range(500, len(train_dataset)))


test_dataset = test_dataset_tmp

def format_example(example):
    prompt = "Below is an instruction that describes a task, Write a response that appropriately completes the request. \n\nInstruction: " + example["prompt"]+ "\n\nAssistant:" 
    #print(example)
    chosen = example["chosen"][1]["content"]
    rejected = example["rejected"][1]["content"]

    

    return {
        "prompt": prompt,  # 假设原本是 instruction + input
        "chosen": chosen,
        "rejected": rejected,
    }

train_dataset = train_dataset.map(format_example)

keep_columns = ["prompt","chosen", "rejected"]
columns_to_remove = [col for col in train_dataset.column_names if col not in keep_columns]
train_dataset = train_dataset.remove_columns(columns_to_remove)



test_dataset = test_dataset.map(format_example)
keep_columns = ["prompt", "chosen", "rejected"]
columns_to_remove = [col for col in test_dataset.column_names if col not in keep_columns]
test_dataset = test_dataset.remove_columns(columns_to_remove)

# max_length=2048
# train_dataset = train_dataset.filter(
#     lambda x: (len(x["text"])<= max_length)
# )
# test_dataset = test_dataset.filter(
#     lambda x: (len(x["text"])<= max_length)
# )


print(test_dataset[0]["prompt"])
print(test_dataset[0]["chosen"])
print(test_dataset[0]["rejected"])


dataset = DatasetDict({
    "train": train_dataset,
    "test": test_dataset
})



#4. 保存
dataset.save_to_disk(args.output_path)




