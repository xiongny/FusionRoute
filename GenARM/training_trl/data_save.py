from datasets import load_dataset, Dataset, DatasetDict
import argparse
from transformers import AutoTokenizer, AutoModelForCausalLM

# 1. 加载

parser = argparse.ArgumentParser()
parser.add_argument("--dataset", type=str, required=True, help="Dataset name or path")
parser.add_argument("--output_path", type=str, required=True, help="Where to save processed dataset")
parser.add_argument("--tokenizer_path", type=str)
args = parser.parse_args()


train_dataset = load_dataset(args.dataset, split="train")
example = train_dataset[10]
print(len(example["conversations"][0]["value"]) +  len(example["conversations"][1]["value"]))
train_dataset = train_dataset.filter(lambda example: len(example["conversations"]) > 1 and len(example["conversations"][0]["value"]) +  len(example["conversations"][1]["value"])<=1024)
#test_dataset = load_dataset(args.dataset, "main", split="test")
#print(len(train_dataset))
#train_dataset = train_dataset.select(range(min(len(train_dataset), 10000)))
print("After Filetring:", len(train_dataset))
train_dataset = train_dataset.shuffle()
test_dataset_tmp = train_dataset.select(range(500))
tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_path)

train_dataset = train_dataset.select(range(500, len(train_dataset)))

test_dataset = test_dataset_tmp
# test_dataset = load_dataset(args.dataset,split="train")
# test_dataset = test_dataset.shuffle()
# print("test_dataset:", test_dataset)
# test_dataset = test_dataset.select(range(100))
# from datasets import concatenate_datasets

# combined_dataset = concatenate_datasets([train_dataset1, train_dataset2])
# train_dataset = combined_dataset

#train_dataset = train_test["train"]
#test_dataset = train_test["test"]

print(len(train_dataset), len(test_dataset))
#print(train_dataset[0])




#print(test_dataset[1]["input"], test_dataset[1]["chosen"], test_dataset[1]["rejected"])



# 3. 如果需要构造 prompt/chosen/rejected 格式：
def format_example(example):
    #prompt = "Below is an instruction that describes a task, Write a response that appropriately completes the request. \n\nInstruction: " + example["prompt"]+ "\n\nAssistant:" 
    #print(example)
    prompt = example["conversations"][0]["value"]
    conversation = [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": prompt},
        ]

    current_prompt = tokenizer.apply_chat_template(
            conversation,
            tokenize=False,
            add_generation_prompt=False  # 训练/打分时用 False
        )
    
    completion = example["conversations"][1]["value"]
    ##print("completion:", completion)
    #text = "Below is an instruction that describes a task, Write a response that appropriately completes the request. \n\nInstruction: " + example["prompt"] + "\n\nAssistant:" + example["response"]
    text = current_prompt + completion
    

    return {
        "prompt": current_prompt,  # 假设原本是 instruction + input
        "completion": completion,
        "text": text,
    }

train_dataset = train_dataset.map(format_example)

keep_columns = ["prompt", "text", "completion"]
columns_to_remove = [col for col in train_dataset.column_names if col not in keep_columns]
train_dataset = train_dataset.remove_columns(columns_to_remove)



test_dataset = test_dataset.map(format_example)
keep_columns = ["prompt", "text", "completion"]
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
print(test_dataset[0]["completion"])
print(test_dataset[0]["text"])


dataset = DatasetDict({
    "train": train_dataset,
    "test": test_dataset
})



#4. 保存
dataset.save_to_disk(args.output_path)
