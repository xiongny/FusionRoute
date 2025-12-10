from datasets import load_from_disk, concatenate_datasets, DatasetDict


pb_ds = load_from_disk("/fsx/nuoyax/dataset/pb_train")
oh_ds = load_from_disk("/fsx/nuoyax/dataset/openhermes_format")

pb_train = pb_ds["train"].select(range(min(len(pb_ds["train"]),50000)))
oh_train = oh_ds["train"].select(range(min(len(oh_ds["train"]),50000)))

# test 保留全部
pb_test = pb_ds["test"]
oh_test = oh_ds["test"]

print(pb_ds.column_names)
print(oh_ds.column_names)

def convert_pb(example):
    return {
        "prompt": example["prompt"],
        "chosen": example["completion"],     # completion -> chosen
        "rejected": "N/A",                   # SFT 没有 rejected
        "label": "sft"
    }

def convert_oh(example):
    return {
        "prompt": example["prompt"],
        "chosen": example["chosen"],
        "rejected": example["rejected"],
        "label": "dpo"
    }

pb_train_converted = pb_train.map(convert_pb, remove_columns=pb_train.column_names)
oh_train_converted = oh_train.map(convert_oh, remove_columns=oh_train.column_names)

pb_test_converted = pb_test.map(convert_pb, remove_columns=pb_test.column_names)
oh_test_converted = oh_test.map(convert_oh, remove_columns=oh_test.column_names)

merged_train = concatenate_datasets([pb_train_converted, oh_train_converted])
merged_train = merged_train.shuffle(seed=42)

merged_test = concatenate_datasets([pb_test_converted, oh_test_converted])

# 6. 重新组装成 DatasetDict
merged_ds = DatasetDict({
    "train": merged_train,
    "test": merged_test
})

print(merged_ds["train"][:10])
merged_ds.save_to_disk("/fsx/nuoyax/dataset/pb_oh_mix")


#print(mixed_dataset["train"][0]["prompt"])