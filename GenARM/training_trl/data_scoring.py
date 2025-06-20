import datasets
import torch
import transformers
from tqdm import tqdm
from transformers import (
    LlamaTokenizer,
    LlamaTokenizerFast,
    set_seed
)
import logging
from peft import PeftModel, PeftConfig
import os
import random
import sys
from datasets import Dataset

import os
from dataclasses import dataclass, field
from typing import Dict, Optional
import torch
from accelerate import Accelerator
from datasets import Dataset, load_dataset
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed
from trl import DPOTrainer, DPOConfig
from trl.commands.cli_utils import TrlParser



try:
    from transformers import CodeLlamaTokenizer, CodeLlamaTokenizerFast
except ImportError:
    print("You might install transformers >= 4.33.")

# logging.basicConfig(
#     format="%(asctime)s - %(levelname)s - %(message)s", level=logging.INFO
# )
# logger = logging.getLogger(__name__)
IGNORE_INDEX = -100



def score_dataset_items_with_model(data_dict, tokenizer, model_list, rm_model):
    """
    This function will add a new column to the data_dict called "output_prob"
    which represents the probability of the next token in the sequence according the input model.
    """

    logging.info("Scoring inputs with regular model...")
    # data_dict = data_dict.map(score_examples, batched=True, batch_size=1) # This is slow since it has to hash the function

    #reference_log_probs = []
    scores = []
    # reference_entropy = []
    #reference_max_prob = []
    # reference_nll_loss = []

    with torch.no_grad():
        for i in tqdm(range(len(data_dict))):
            examples = data_dict[i : i + 1]
            input_ids = [
                torch.LongTensor(instance) for instance in examples["input_ids"]
            ]
            labels = [torch.LongTensor(instance) for instance in examples["input_ids"]]
            # A list of LongTensors

            input_ids = torch.nn.utils.rnn.pad_sequence(
                input_ids, batch_first=True, padding_value=tokenizer.pad_token_id
            )

            labels = torch.nn.utils.rnn.pad_sequence(
                labels, batch_first=True, padding_value=IGNORE_INDEX
            )

            model_inputs = dict(
                input_ids=input_ids,
                attention_mask=input_ids.ne(tokenizer.pad_token_id),
            )

            # fmt: off
            model_output_list = []
            #rm_output_lis
            model_inputs = {k: v.to(rm_model.device) for k, v in model_inputs.items()}

            rm_outputs = rm_model(**model_inputs)
            rm_shift_logits = rm_outputs.logits[..., :-1, :].contiguous() #[batch_size, seq_len-1, vocab_size]
            rm_shift_logits = rm_shift_logits.unsqueeze(0) #[1, batch_size, seq_len-1, vocab_size]
            #model_output_list.append(rm_shift_logits)
            for model in model_list:
                model_inputs = {k: v.to(model.device) for k, v in model_inputs.items()}

                model_outputs = model(**model_inputs)
                model_shift_logits = model_outputs.logits[..., :-1, :].contiguous()
                model_output_list.append(model_shift_logits)
            model_output_list = torch.stack(model_output_list, dim = 0)
            #print(type(model_output_list))
            #print(type(rm_shift_logits))

            model_output_list = model_output_list + rm_shift_logits 
            #print("len(model_output_list):", len(model_output_list), model_output_list[0].shape)   #[len, batch_size, seq_len-1, vocab_size]
            model_output_list = model_output_list.permute(1, 2, 0, 3) #[batch_size, seq_len-1, len, vocab_size]
            # ref_shift_logits = model_outputs.logits[..., :-1, :].contiguous() # [batch_size, seq_len, vocab_size]
            # ref_shift_log_probs = torch.log_softmax(ref_shift_logits, dim=-1)
            # ref_log_probs_flat = ref_shift_log_probs.view(-1, ref_shift_log_probs.size(-1)) # [batch_size * seq_len, vocab_size]

            # Compute Entropy
            # ref_probs_flat = torch.exp(ref_log_probs_flat)
            # p_log_p = ref_probs_flat * ref_log_probs_flat
            # entropy = -p_log_p.mean(dim=-1)

            # Get max prob
            # max_prob = ref_log_probs_flat.max(dim=-1)[0]

            shift_labels = labels[..., 1:].contiguous() # [batch_size, seq_len-1]

            # ref_nll_loss = torch.nn.functional.nll_loss(
            #     ref_log_probs_flat, 
            #     shift_labels.view(-1,), reduction='none')
            
            # When there's a padding token, it is originally set to -100 by default
            # Here we want to set it to 0 such that we can use it as an index in the gather function
            padding_mask = shift_labels == IGNORE_INDEX


            # We want to remove the padded tokens from the output
            output_flat = model_output_list.reshape(-1, model_output_list.shape[-2], model_output_list.shape[-1]) #[batch_size*(seq_len-1), len, vocab]

            padding_mask_flat = padding_mask.reshape(-1) #[batch_size * (seq_len-1), 1]

            #padding_mask_repeated = padding_mask_flat.repeat(model_output_list.shape[0]) #[len, batch_size*() seq_len-1)]

            final_output =  output_flat[~padding_mask_flat] # remove the padded tokens
            final_output, indices = torch.max(final_output, dim=-1)
            #print("final_output:", final_output)
            final_output = torch.softmax(final_output, dim=1)
            final_output = final_output.detach().tolist()
            #print("final_output:", final_output)
            #print("final_output:", len(final_output))
            scores.append(final_output)
            #print("i:", i, "len:", len(scores))
            # shift_labels[padding_mask] = 0 

            # ref_log_prob_flat = torch.gather(ref_log_probs_flat, 1, shift_labels.reshape(-1,).unsqueeze(-1)) # [batch_size * seq_len, 1]
            
            # ref_log_prob = ref_log_prob_flat.view_as(shift_labels).detach().to('cpu').float() # [batch_size, seq_len]
            # # entropy = entropy.view_as(shift_labels).detach().to('cpu').float()
            # max_prob = max_prob.view_as(shift_labels).detach().to('cpu').float()
            # # ref_nll_loss = ref_nll_loss.view_as(shift_labels).detach().cpu().float()
            # padding_mask = padding_mask.detach().to('cpu')

            
            # ref_log_prob = [row[~padding_mask[idx]].numpy().tolist() for idx, row in enumerate(ref_log_prob)]
            # reference_log_probs.extend(ref_log_prob)

            # entropy = [row[~padding_mask[idx]].numpy().tolist() for idx, row in enumerate(entropy)]
            # reference_entropy.extend(entropy)

            # max_prob = [row[~padding_mask[idx]].numpy().tolist() for idx, row in enumerate(max_prob)]
            # reference_max_prob.extend(max_prob)

            # ref_nll_loss = [row[~padding_mask[idx]].numpy().tolist() for idx, row in enumerate(ref_nll_loss)]
            # reference_nll_loss.extend(ref_nll_loss)
            # fmt: on
    #print(len(scores)==len(data_dict))
    data_dict = data_dict.add_column("scores", scores)
    # data_dict = data_dict.add_column("reference_entropy", reference_entropy)
    #data_dict = data_dict.add_column("reference_max_prob", reference_max_prob)
    # data_dict = data_dict.add_column("reference_nll_loss", reference_nll_loss)

    # Some checks
    for example in data_dict:
        assert len(example["scores"]) == len(example["input_ids"]) - 1

    return data_dict


def get_HH_RLHF(
    tokenizer, 
    split: str = "train",
    sanity_check: bool = False,
    num_proc=4,
) -> Dataset:
    """Load the HH-RLHF dataset "Dahoas/full-hh-rlhf" from Hugging Face and convert it to the necessary format.

    The dataset is converted to a dictionary with the following structure:
    {
        'prompt': List[str],
        'chosen': List[str],
        'rejected': List[str],
    }
    """ 
    dataset = load_dataset(
        "Dahoas/full-hh-rlhf",
        split=split,
        use_auth_token=True,
        num_proc=num_proc,
    )
    original_columns = dataset.column_names

    if sanity_check:
        dataset = dataset.select(range(min(len(dataset), 1000)))

    def return_prompt_and_responses(sample) -> Dict[str, str]:
        response_list = [s1 + " " + s2 for s1, s2 in zip(sample["prompt"], sample["chosen"])]
        encoded = tokenizer(
            response_list,
            padding=False,
            truncation=True,
            return_tensors=None,  
        )


        return {
            "prompt": sample["prompt"],
            "chosen": sample["chosen"],
            "response": response_list,
            "input_ids": encoded["input_ids"],  
        }

    return dataset.map(
        return_prompt_and_responses,
        batched=True,
        num_proc=num_proc,
        remove_columns=original_columns,
    )


if __name__ == "__main__":
    # parser = TrlParser((ScriptArguments, ARMConfig))
    # script_args, training_args = parser.parse_args_and_config()

    #assert script_args.preference_dataset in ["HH_RLHF", "PKU_SafeRLHF_Harmlessness", "PKU_SafeRLHF_Helpfulness"], f"Invalid preference dataset: {script_args.preference_dataset}"
    
    set_seed(42)
    max_length = 1024
    
    llm1 = "allenai/tulu-2-7b"
    llm2 = "meta-llama/Llama-2-7b-chat-hf"
    torch_dtype = torch.float16
    llm1_model = AutoModelForCausalLM.from_pretrained(
        llm1,
        torch_dtype=torch_dtype,
        device_map={"": Accelerator().local_process_index},
    )
    llm2_model = AutoModelForCausalLM.from_pretrained(
        llm2,
        torch_dtype=torch_dtype,
        device_map={"": Accelerator().local_process_index},
    )
    model_list = [llm1_model, llm2_model]
    rm = "/fsx/nuoyax/checkpoints/HH/arm/args-llama-sft-7b-arm-HH-epoch_1-beta_0.05-lr_5e-4-bs_32/final_checkpoint"
    base_model = "argsearch/llama-7b-sft-float32"
    llama_base_model = "meta-llama/Llama-2-7b-chat-hf"
    base_model = AutoModelForCausalLM.from_pretrained(base_model, torch_dtype=torch_dtype, device_map={"": Accelerator().local_process_index})
    peft_config = PeftConfig.from_pretrained(rm)
    rm_model = PeftModel.from_pretrained(base_model, rm)
    tokenizer = AutoTokenizer.from_pretrained(llama_base_model, padding_side="left")
    tokenizer.pad_token_id = tokenizer.eos_token_id





    train_dataset = get_HH_RLHF(tokenizer, split="train", sanity_check=False) 
    eval_dataset = get_HH_RLHF(tokenizer, split="test", sanity_check=True)

    train_dataset = train_dataset.filter(
        lambda x: len(x["response"]) <= max_length
    )
    eval_dataset = eval_dataset.filter(
        lambda x: len(x["response"]) <= max_length
    )
    print(f'After filtering. Train data size: {train_dataset.num_rows}, Test data size: {eval_dataset.num_rows}\n')




    train_dataset_dict = train_dataset[:]
    print("train_dataset_dict_key:", train_dataset_dict.keys())
    scored_train_data = score_dataset_items_with_model(train_dataset, tokenizer, model_list, rm_model)
    print(type(scored_train_data))

    #data_0 = scored_train_data[0]["scores"]
    #print("data_0:", data_0)

    scored_train_data.save_to_disk("/fsx/nuoyax/dataset/HH_scored_allenai_llama27b_ARGS")



