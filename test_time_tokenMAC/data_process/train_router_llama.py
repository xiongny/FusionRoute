from dataclasses import dataclass, asdict
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union
from accelerate import Accelerator
import torch
from torch import nn
from transformers import AutoTokenizer, AutoModelForCausalLM, Trainer, TrainingArguments, LlamaForCausalLM
from datasets import Dataset, load_from_disk
from peft import PeftConfig, PeftModel, LoraConfig, get_peft_model
from train_router import RouterTrainer
from trl import DPOTrainer, DPOConfig
from trl.commands.cli_utils import TrlParser
import os

IGNORE_INDEX = -100

class Router(LlamaForCausalLM):
    def __init__(self, config, n=4):
        super().__init__(config)
        self.n = n
        # self.weight_proj =  nn.Sequential(
        #     nn.Linear(config.hidden_size, config.hidden_size // 4),
        #     nn.ReLU(),
        #     nn.Linear(config.hidden_size // 4, n),
        # )
        self.weight_proj = nn.Linear(config.hidden_size, n) # n is the number of LLMs.
        #print("weight_proj.requires_grad:", self.weight_proj.weight.requires_grad)

    def forward(self, input_ids, attention_mask=None,  output_hidden_states=True, scores=None, **kwargs):
        outputs = super().forward(
            input_ids, attention_mask=attention_mask,  output_hidden_states=True, **kwargs
        )
        #print("output.logits", outputs.logits.requires_grad, outputs.hidden_states[-1].requires_grad)
        last_hidden = outputs.hidden_states[-1]  # [batch, seq_len, hidden_size]
        #print("last_hidden.requires_grad:", last_hidden.requires_grad)
        scores = self.weight_proj(last_hidden)  # [batch, seq_len, n]

        return outputs, scores




@dataclass
class ScriptArguments:
    """
    The arguments for the DPO/ARM training script.

    NOTE: other training arguments, such as learning rate and beta, should be set in the command line.
    They are included in DPOConfig, not here. ScriptArguments below are arguments that are not included in DPOConfig.
    """
    # used by DPO or ARM
    algorithm: Optional[str] = field(default="arm", metadata={"help": "algorithm to use [dpo, arm]"})
    model_name_or_path: Optional[str] = field(
        default="./sft/final_checkpoint",
        metadata={"help": "the location of the to-be-finetuned model name or path"},
    )
    tokenizer_path: Optional[str] = field(
        default="./sft/final_checkpoint",
        metadata={"help": "the location of the tokenizer"},
    )
    dataset_name: Optional[str] = field(
        default="./sft/final_checkpoint",
        metadata={"help": "the location of the dataset"},
    )
    base_model: Optional[str] = field(
        default="./sft/final_checkpoint",
        metadata={"help": "the location of the base_model"},
    )


    # dataset
    preference_dataset: Optional[str] = field(
        default="HH_RLHF", metadata={"help": "the name of the preference dataset, which should be \
        in [\"HH_RLHF\", \"PKU_SafeRLHF_Harmlessness\", \"PKU_SafeRLHF_Helpfulness\"]. The specific HF dataset name is hard coded in preprocessing functions."},
    )

    # training
    optimizer_type: Optional[str] = field(default="paged_adamw_32bit", metadata={"help": "the optimizer type"})

    # model
    lora_alpha: Optional[float] = field(default=16, metadata={"help": "the lora alpha parameter"})
    lora_dropout: Optional[float] = field(default=0.05, metadata={"help": "the lora dropout parameter"})
    lora_r: Optional[int] = field(default=8, metadata={"help": "the lora r parameter"})

    load_in_4bit: Optional[bool] = field(default=True, metadata={"help": "whether to load the model in 4bit"})
    model_dtype: Optional[str] = field(
        default="float16", metadata={"help": "model_dtype[float16, bfloat16, float] for loading."}
    )

    # others
    sanity_check: Optional[bool] = field(default=False, metadata={"help": "only train on 1000 samples"})
    ignore_bias_buffers: Optional[bool] = field(
        default=False,
        metadata={
            "help": "fix for DDP issues with LM bias/mask buffers - invalid scalar type,`inplace operation. See"
            "https://github.com/huggingface/transformers/issues/22482#issuecomment-1595790992"
        },
    )


@dataclass
class DataCollatorForSupervisedDataset(object):
    """Collate examples for supervised fine-tuning."""

    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        

    def __call__(self, instances: Sequence[Dict]) -> Dict[str, torch.Tensor]:
        # See the explanation of the code here in the __getitem__ of the dataset class
        input_ids, scores = tuple(
            [instance[key] for instance in instances] for key in ("input_ids", "scores")
        )
        labels = input_ids.copy()
        

        # We need to have left padding during training
        input_ids = torch.nn.utils.rnn.pad_sequence(
            [torch.tensor(ele).flip(dims=[0]) for ele in input_ids], batch_first=True, padding_value=self.tokenizer.pad_token_id
        ).flip(dims=[1])
        labels = torch.nn.utils.rnn.pad_sequence(
            [torch.tensor(ele).flip(dims=[0]) for ele in labels], batch_first=True, padding_value=IGNORE_INDEX
        ).flip(dims=[1])
        scores = torch.nn.utils.rnn.pad_sequence(
            [torch.tensor(ele).flip(dims=[0]) for ele in scores], batch_first=True, padding_value=IGNORE_INDEX
        ).flip(dims=[1])

        return dict(
            input_ids=input_ids,
            labels=labels,
            scores=scores,
            attention_mask=input_ids.ne(self.tokenizer.pad_token_id),
        )


# class SupervisedDataset(Dataset):
#     """Dataset for supervised fine-tuning."""

#     def __init__(self, data_path: str):
        

#         data_dict = load_from_disk(data_path)
#         #print(data_dict._info)
#         self._info = data_dict._info

#         self.input_ids = data_dict["input_ids"]
#         self.labels = self.input_ids.copy()
#         self.scores = data_dict["scores"]

#     def __len__(self):
#         return len(self.input_ids)

#     def __getitem__(self, i) -> Dict[str, torch.Tensor]:
#         # TODO: WARNING: this is an ugly hack to pass the reference probs to the data collator
#         # Because huaggingface trainer will filter out the arguments that are not in the signature of
#         # the model, so we need to "fake" the labels to be the reference probs
#         # While it works, we should find a better way to do this in the future
#         # Also see the data collator below
#         return dict(
#             input_ids=self.input_ids[i],
#             labels=(self.labels[i], self.scores[i]),
#         )

# def make_supervised_data_module(tokenizer, dataset_name) -> Dict:
#     """Make dataset and collator for supervised fine-tuning."""
#     train_dataset = SupervisedDataset(data_path=dataset_name)
#     data_collator = DataCollatorForSupervisedDataset(tokenizer=tokenizer)
#     #print(train_dataset[0].keys(), data_collator)
#     return dict(train_dataset=train_dataset, eval_dataset=None, data_collator=data_collator)

def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = logits.argmax(axis=-1)            # 多分类
    return accuracy_metric.compute(predictions=preds, references=labels)

if __name__ == "__main__":
    parser = TrlParser((ScriptArguments, TrainingArguments))
    script_args, training_args = parser.parse_args_and_config()

    ### Load Tokenizer and Model
    tokenizer_path = script_args.tokenizer_path
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)
    tokenizer.pad_token = tokenizer.eos_token

    base_model = script_args.base_model

    
    #rm_path = script_args.model_name_or_path
    model = Router.from_pretrained(base_model, n=4, device_map={"": Accelerator().local_process_index})
    rm = model
    # peft_config = PeftConfig.from_pretrained(rm_path)
    # rm = PeftModel.from_pretrained(model, rm_path, device_map={"": Accelerator().local_process_index})
    #rm = model
    rm.config.output_hidden_states = True
    rm.train()
    

    #### Load Dataset

    dataset_name = script_args.dataset_name
    dataset = load_from_disk(dataset_name)
    #print(dataset[0])
    
    total_len = len(dataset)
    train_dataset = dataset.select(range(0,total_len-100))
    eval_dataset = dataset.select(range(total_len - 100, total_len))
    #scores = [train_dataset[i]["scores"] for i in range(5)]
    #print(scores)


    #data_module = make_supervised_data_module(tokenizer=tokenizer, dataset_name = dataset_name)
    #print("data_module:", data_module)

    peft_config = LoraConfig(
        r=script_args.lora_r,
        lora_alpha=script_args.lora_alpha,
        lora_dropout=script_args.lora_dropout,
        target_modules=[
            "q_proj",
            "v_proj",
            "k_proj",
            "out_proj",
            "fc_in",
            "fc_out",
            "wte",
        ],
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, peft_config)
    for name, param in model.named_parameters():
        if "weight_proj" in name:
            param.requires_grad = True  # full-finetune
        elif "lora_" in name:
            param.requires_grad = True  # LoRA adapter
        else:
            param.requires_grad = False  # 其他冻结
    print('\n**********************************')
    print('Using Router Trainer')
    print('**********************************\n')

    data_collator = DataCollatorForSupervisedDataset(tokenizer=tokenizer)
    
    trainer = RouterTrainer(
        model=model,
        tokenizer=tokenizer,
        args=training_args,
        #peft_config = peft_config,
        train_dataset = train_dataset,
        data_collator = data_collator,
        eval_dataset = eval_dataset,
        max_seq_length=2048,
        #**data_module,
    )

    # 5. train
    trainer.train()
    trainer.save_model(training_args.output_dir)

    # 6. save
    output_dir = os.path.join(training_args.output_dir, "final_checkpoint")
        # merge LoRA adapter into base model
    merged_model = trainer.model#.merge_and_unload()

    # 保存合并后的完整模型，包括 base + LoRA + weight_proj（只要 weight_proj 是 base model 的一部分）
    merged_model.save_pretrained(output_dir)

    #trainer.model.save_pretrained(output_dir)
    torch.save(merged_model.weight_proj.state_dict(), f"{output_dir}/weight_proj_full.pth")
    





