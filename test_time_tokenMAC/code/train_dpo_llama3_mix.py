from transformers import Trainer, TrainingArguments

from trl import SFTTrainer, SFTConfig, DPOTrainer, DPOConfig
from contextlib import contextmanager, nullcontext
import torch
from trl.trainer.utils import (
    RunningMoments,
    cap_exp,
    disable_dropout_in_model,
    empty_cache,
    flush_left,
    flush_right,
    generate_model_card,
    get_comet_experiment_url,
    log_table_to_comet_experiment,
    pad,
    pad_to_length,
    peft_module_casting_to_bf16,
    selective_log_softmax,
)
from trl.data_utils import maybe_apply_chat_template, maybe_extract_prompt
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BaseImageProcessor,
    DataCollator,
    FeatureExtractionMixin,
    PreTrainedModel,
    PreTrainedTokenizerBase,
    ProcessorMixin,
    Trainer,
    is_comet_available,
    is_wandb_available,
)
from typing import Any, Callable, Dict, List, Literal, Optional, Tuple, Union
from torch.nn import functional as F
from datasets import load_dataset, load_from_disk, Dataset, IterableDataset
import torch.nn as nn
import argparse
import json
import gc
from pathlib import Path
from tqdm import tqdm
from torch.cuda.amp import autocast
from transfer_ma_llama3_train import ARGS
from accelerate import PartialState
import time
import random
import pickle
import torch
import numpy as np
import pdb
from random import shuffle
from transformers import PreTrainedModel

def create_attention_mask(seq_len, bsz=1):
    return torch.ones((bsz, seq_len))

from trl import DPOTrainer
from torch.nn import functional as F
from torch.cuda.amp import autocast

class RouterDPOTrainer(DPOTrainer):
    def __init__(self, search_obj, length,  *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.search = search_obj
        #self.tokenizer = tokenizer
        self.router = self.search.router
        self.gamma = 0
        self.length = length
        print("train_dataset:", self.train_dataset.column_names)

    def _prepare_dataset(
        self,
        dataset: Union[Dataset, IterableDataset],
        processing_class: Union[PreTrainedTokenizerBase, BaseImageProcessor, FeatureExtractionMixin, ProcessorMixin],
        args: DPOConfig,
        dataset_name: str,
    ) -> Union[Dataset, IterableDataset]:
        # Build the kwargs for the `map` function
        map_kwargs = {}
        if isinstance(dataset, Dataset):  # IterableDataset does not support num_proc nor writer_batch_size
            map_kwargs["num_proc"] = args.dataset_num_proc
            map_kwargs["writer_batch_size"] = 10

        with PartialState().main_process_first():
            # Extract prompt if needed
            if isinstance(dataset, Dataset):  # `IterableDataset.map` does not support `desc`
                map_kwargs["desc"] = f"Extracting prompt in {dataset_name} dataset"
            dataset = dataset.map(maybe_extract_prompt, **map_kwargs)

            # Apply the chat template if needed
            if isinstance(dataset, Dataset):  # `IterableDataset.map` does not support `desc`
                map_kwargs["desc"] = f"Applying chat template to {dataset_name} dataset"
            dataset = dataset.map(
                maybe_apply_chat_template, fn_kwargs={"tokenizer": processing_class, "tools": args.tools}, **map_kwargs
            )

            # Tokenize the dataset
            if isinstance(dataset, Dataset):  # `IterableDataset.map` does not support `desc`
                map_kwargs["desc"] = f"Tokenizing {dataset_name} dataset"

            dataset = dataset.map(
                self.tokenize_row if not self.is_vision_model else self.process_row,
                remove_columns=["chosen", "rejected"],
                fn_kwargs={
                    "processing_class": processing_class,
                    "max_prompt_length": args.max_prompt_length,
                    "max_completion_length": args.max_completion_length,
                    # for enc-dec, we add the special tokens ([bos_token] + prompt + [eos_token]; completion + [eos_token])
                    "add_special_tokens": False,
                },
                **map_kwargs,
            )
            #print("dataset.keys:", dataset[0].keys())

        return dataset

    @staticmethod
    def tokenize_row(features, processing_class, max_prompt_length, max_completion_length, add_special_tokens):
        """
        Tokenize a row of the dataset.

        Args:
            features (`dict[str, str]`):
                Row of the dataset, should contain the keys `"prompt"`, `"chosen"`, and `"rejected"`.
            processing_class (`PreTrainedTokenizerBase`):
                Processing class used to process the data.
            max_prompt_length (`int` or `None`):
                Maximum length of the prompt sequence. If `None`, the prompt sequence is not truncated.
            max_completion_length (`int` or `None`):
                Maximum length of the completion sequences. If `None`, the completion sequences are not truncated.
            add_special_tokens (`bool`):
                Whether to add special tokens to the sequences. Typically used for encoder-decoder models. If `True`,
                the prompt sequence will have a bos token prepended and an eos token appended. In any case, the
                completion sequences will have an eos token appended.

        Returns:
            `dict[str, list[int]]`:
                Tokenized sequences with the keys `"prompt_input_ids"`, `"chosen_input_ids"`, and
                `"rejected_input_ids".

        Example:
        ```python
        >>> from transformers import GPT2Tokenizer

        >>> tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
        >>> features = {"prompt": "The sky is", "chosen": " blue", "rejected": " green"}
        >>> DPOTrainer.tokenize_row(
        ...     features, tokenizer, max_prompt_length=3, max_completion_length=3, add_special_tokens=False
        ... )
        {'prompt_input_ids': [464, 6766, 318], 'chosen_input_ids': [4171, 50256], 'rejected_input_ids': [4077, 50256]}
        ```
        """
        tokenizer = processing_class  # the processing class is a tokenizer
        #print("features.keys:", features.keys())
        prompt_input_ids = tokenizer(features["prompt"], add_special_tokens=False)["input_ids"]
        chosen_input_ids = tokenizer(features["chosen"], add_special_tokens=False)["input_ids"]
        rejected_input_ids = tokenizer(features["rejected"], add_special_tokens=False)["input_ids"]

        # Add special tokens (typically for encoder-decoder models)
        if add_special_tokens:
            if tokenizer.bos_token_id is not None:
                prompt_input_ids = [tokenizer.bos_token_id] + prompt_input_ids
            if tokenizer.eos_token_id is not None:
                prompt_input_ids = prompt_input_ids + [tokenizer.eos_token_id]
        chosen_input_ids = chosen_input_ids + [tokenizer.eos_token_id]
        rejected_input_ids = rejected_input_ids + [tokenizer.eos_token_id]

        # Truncate prompt and completion sequences
        if max_prompt_length is not None:
            prompt_input_ids = prompt_input_ids[-max_prompt_length:]
        if max_completion_length is not None:
            chosen_input_ids = chosen_input_ids[:max_completion_length]
            rejected_input_ids = rejected_input_ids[:max_completion_length]

        return {
            "prompt_input_ids": prompt_input_ids,
            "chosen_input_ids": chosen_input_ids,
            "rejected_input_ids": rejected_input_ids,
            "label_tensor": features["label_tensor"], 
        }
    

    def _set_signature_columns_if_needed(self):
        # If `self.args.remove_unused_columns` is True, non-signature columns are removed.
        # By default, this method sets `self._signature_columns` to the model's expected inputs.
        # In DPOTrainer, we preprocess data, so using the model's signature columns doesn't work.
        # Instead, we set them to the columns expected by `DataCollatorForPreference`, hence the override.
        if self._signature_columns is None:
            self._signature_columns = [
                "prompt_input_ids",
                "chosen_input_ids",
                "rejected_input_ids",
                "label_tensor",
                "image_sizes",
                "ref_chosen_logps",
                "ref_rejected_logps",
            ]

    @staticmethod
    def concatenated_inputs(
        batch: dict[str, Union[list, torch.LongTensor]], padding_value: int
    ) -> dict[str, torch.LongTensor]:
        """
        Concatenate the `chosen` and `rejected` inputs from the batch into a single tensor for both the prompt and
        completion sequences.

        Args:
            batch (`dict[str, Union[list, torch.LongTensor]]`):
                A batch of input data. The batch must contain the following keys:

                - `"prompt_input_ids"`: Tensor of shape `(batch_size, prompt_length)` representing the prompt input
                  IDs.
                - `"chosen_input_ids"`: Tensor of shape `(batch_size, chosen_length)` representing the chosen
                  completion input IDs.
                - `"rejected_input_ids"`: Tensor of shape `(batch_size, rejected_length)` representing the rejected
                  completion input IDs.
                - `"prompt_pixel_values"` (optional): Tensor for pixel values, if available.
                - `"prompt_pixel_attention_mask"` (optional): Tensor for pixel attention masks, if available.

            padding_value (`int`):
                The padding value to use for the concatenated completion sequences (`chosen_input_ids` and
                `rejected_input_ids`).

        Returns:
            `dict[str, torch.LongTensor]`: A dictionary containing:

                - `"prompt_input_ids"`: Concatenated prompt input IDs of shape `(2 * batch_size, prompt_length)`.
                - `"completion_input_ids"`: Concatenated chosen and rejected completion input IDs of shape `(2 *
                  batch_size, max_completion_length)`.
                - `"prompt_attention_mask"`: Concatenated prompt attention masks of shape `(2 * batch_size,
                  prompt_length)`.
                - `"completion_attention_mask"`: Concatenated chosen and rejected attention masks of shape `(2 *
                  batch_size, max_completion_length)`.
                - `"pixel_values"` (optional): Concatenated pixel values if `"prompt_pixel_values"` are present.
                - `"pixel_attention_mask"` (optional): Concatenated pixel attention masks if
                  `"prompt_pixel_attention_mask"` are present.

        Notes:
            The completion input IDs and attention masks are padded to the maximum completion length of the chosen or
            rejected sequences.
        """
        output = {}

        # For the prompt, the input_ids are the same for both the chosen and rejected responses
        output["prompt_input_ids"] = torch.cat([batch["prompt_input_ids"], batch["prompt_input_ids"]], dim=0)
        output["prompt_attention_mask"] = torch.cat(
            [batch["prompt_attention_mask"], batch["prompt_attention_mask"]], dim=0
        )
        if "pixel_values" in batch:
            output["pixel_values"] = torch.cat([batch["pixel_values"], batch["pixel_values"]], dim=0)

        if "pixel_attention_mask" in batch:
            output["pixel_attention_mask"] = torch.cat(
                [batch["pixel_attention_mask"], batch["pixel_attention_mask"]], dim=0
            )
        if "image_sizes" in batch:
            output["image_sizes"] = torch.cat([batch["image_sizes"], batch["image_sizes"]], dim=0)

        # Concatenate the chosen and rejected completions
        max_completion_length = max(batch["chosen_input_ids"].shape[1], batch["rejected_input_ids"].shape[1])
        output["completion_input_ids"] = torch.cat(
            (
                pad_to_length(batch["chosen_input_ids"], max_completion_length, pad_value=padding_value),
                pad_to_length(batch["rejected_input_ids"], max_completion_length, pad_value=padding_value),
            ),
        )
        output["completion_attention_mask"] = torch.cat(
            (
                pad_to_length(batch["chosen_attention_mask"], max_completion_length, pad_value=0),
                pad_to_length(batch["rejected_attention_mask"], max_completion_length, pad_value=0),
            ),
        )

        return output

    def get_combined_logps(self, input_ids, if_hard=False):
        tokens = input_ids  # [batch, seq_len]
        tokens_0 = tokens.to("cuda:3")
        tokens_1 = tokens.to("cuda:1")
        tokens_2 = tokens.to("cuda:2")
        router = self.router
        LLM1 = self.search.LLM1
        LLM2 = self.search.LLM2
        LLM3 = self.search.LLM3

        attention_mask = create_attention_mask(tokens.shape[1], tokens.shape[0]).to(router.device)

        router_output, router_scores = router(**router.prepare_inputs_for_generation(
            input_ids=tokens.to(router.device), attention_mask=attention_mask))
        best_model_idx = torch.argmax(router_scores[:, :, :], dim=-1)
        hard_router_scores = torch.nn.functional.one_hot(best_model_idx, num_classes=router_scores.size(-1)).float()


        router_scores = torch.softmax(router_scores[:, :-1, :], dim=-1)
        
        with torch.no_grad():
            logits1 = LLM1(**LLM1.prepare_inputs_for_generation(
                input_ids=tokens_0,
                attention_mask=create_attention_mask(tokens_0.shape[1], tokens_0.shape[0]).to("cuda:3")
            )).logits[:, :, :]

            logits2 = LLM2(**LLM2.prepare_inputs_for_generation(
                input_ids=tokens_1,
                attention_mask=create_attention_mask(tokens_1.shape[1], tokens_1.shape[0]).to("cuda:1")
            )).logits[:, :, :logits1.shape[-1]]

            logits3 = LLM3(**LLM3.prepare_inputs_for_generation(
                input_ids=tokens_2,
                attention_mask=create_attention_mask(tokens_2.shape[1], tokens_2.shape[0]).to("cuda:2")
            )).logits[:, :, :logits1.shape[-1]]
        logits1 = logits1.to("cuda:3")
        logits2 = logits2.to("cuda:3")
        logits3 = logits3.to("cuda:3")

        score1 = router_scores[..., 0].unsqueeze(-1).to("cuda:3")
        score2 = router_scores[..., 1].unsqueeze(-1).to("cuda:3")
        score3 = router_scores[..., 2].unsqueeze(-1).to("cuda:3")
        hard_score1 = hard_router_scores[..., 0].unsqueeze(-1).to("cuda:3")
        hard_score2 = hard_router_scores[..., 1].unsqueeze(-1).to("cuda:3")
        hard_score3 = hard_router_scores[..., 2].unsqueeze(-1).to("cuda:3")
        #score4 = router_scores[..., 3].unsqueeze(-1).to("cuda:3")
        #router_logits = router_output.logits.to("cuda:3").detach()
        #print("scores:", scores1.shape, logits1.shape)
        if if_hard == False:
            combined_logits = (
                logits1[:, :-1, :] * score1 +
                logits2[:, :-1, :] * score2 +
                logits3[:, :-1, :] * score3 
                #router_logits.to("cuda:3") * score4
            ) # + router_logits  # [batch, seq_len, vocab]
        else:
            combined_logits = (
                logits1 * hard_score1 +
                logits2 * hard_score2 +
                logits3 * hard_score3 
                #router_logits.to("cuda:3") * score4
            )
        #print("hard_scores:", hard_router_scores)
        
        pred1 = torch.argmax(logits1[:, :-1, :], dim=-1).to(router.device)  # [batch, seq_len]
        pred2 = torch.argmax(logits2[:, :-1, :], dim=-1).to(router.device)
        pred3 = torch.argmax(logits3[:, :-1, :], dim=-1).to(router.device)
        del logits1
        del logits2
        del logits3
        gc.collect()
        torch.cuda.empty_cache()
        
            #pred4 = torch.argmax(router_logits, dim=-1).to(router.device)
            #del logits1, logits2, logits3
            #torch.cuda.empty_cache()

        same_prediction_mask = (pred1 == pred2) & (pred2 == pred3) #& (pred3 == pred4)
            ####
        # shifted_mask = torch.zeros_like(same_prediction_mask)
        # shifted_mask[:, 1:] = same_prediction_mask[:, :-1]


            
        labels = tokens
            #print("labels:", labels)
        shift_labels = labels[:, 1:].contiguous().to(router.device)  # [batch, seq_len]
            
            


            
            
            
        new_shift_labels = shift_labels.masked_fill(same_prediction_mask, -100)

        

        return combined_logits.to("cuda:0"), new_shift_labels.to("cuda:0")

    def compute_loss(self, model, inputs, num_items_in_batch, return_outputs=False):
        # 调用父类的 compute_loss 方法以获取原始损失
        #inputs = 
        #print("keys:", inputs.keys())
        label_tensor = inputs.get("label_tensor", None)  # 或者你的label字段名
        if label_tensor is None:
            raise ValueError("Label tensor not found in inputs")
        
        inputs["chosen_input_ids"] = inputs["chosen_input_ids"][:, :self.length]
        inputs["rejected_input_ids"] = inputs["rejected_input_ids"][:, :self.length]
        inputs["chosen_attention_mask"] = inputs["chosen_attention_mask"][:, :self.length]
        inputs["rejected_attention_mask"] = inputs["rejected_attention_mask"][:, :self.length]
        label_1_mask = (label_tensor == 1)
        label_1_indices = torch.where(label_1_mask)[0]
        if len(label_1_indices) > 0:
            inputs_dpo = {k: (v[label_1_indices] if torch.is_tensor(v) else v) for k, v in inputs.items()}
            original_loss = super().compute_loss(model, inputs_dpo, return_outputs=False)
            outputs = None
        else:
            original_loss = 0.0
            outputs = None

        # ---------------- SFT 样本（label==0） ----------------
        label_0_mask = (label_tensor == 0)
        label_0_indices = torch.where(label_0_mask)[0]
        if len(label_0_indices) > 0:
            inputs_sft = {k: (v[label_0_indices] if torch.is_tensor(v) else v) for k, v in inputs.items()}
            custom_loss = self.custom_compute_loss(model, inputs_sft)
        else:
            custom_loss = 0.0
        
        
        
        print("original_loss, custom_loss:", original_loss, custom_loss)
        with open("loss_curve.txt", "a") as f:
            f.write(f"{float(original_loss):.4f} {float(custom_loss):.4f}\n")

        weight = 0.5
        total_loss = weight * original_loss + custom_loss
        if return_outputs:
            return total_loss, outputs
        return total_loss

    
    def get_batch_loss_metrics(
        self,
        model,
        batch: dict[str, Union[list, torch.LongTensor]],
        train_eval: Literal["train", "eval"] = "train",
    ):
        """Compute the DPO loss and other metrics for the given batch of inputs for train or test."""
        metrics = {}

        if self.args.use_liger_loss:
            model_output = self._compute_loss_liger(model, batch)
            losses = model_output["loss"]
            chosen_rewards = model_output["chosen_rewards"]
            rejected_rewards = model_output["rejected_rewards"]
        else:
            model_output = self.custom_concatenated_forward(model, batch, multiplellm = True)
            #multiplellm_output = self.custom_concatenated_forward(model, batch, multiplellm = True)

            # if ref_chosen_logps and ref_rejected_logps in batch use them, otherwise use the reference model
            if "ref_chosen_logps" in batch and "ref_rejected_logps" in batch:
                ref_chosen_logps = batch["ref_chosen_logps"]
                ref_rejected_logps = batch["ref_rejected_logps"]
            else:
                ref_chosen_logps, ref_rejected_logps = self.compute_ref_log_probs(batch)

            losses, chosen_rewards, rejected_rewards = self.dpo_loss(
                model_output["chosen_logps"], model_output["rejected_logps"], ref_chosen_logps, ref_rejected_logps
            )
            
            # zero_ref_chosen_logps = torch.zeros_like(ref_chosen_logps)
            # zero_ref_rejected_logps = torch.zeros_like(ref_rejected_logps)
            # losses2, chosen_rewards2, rejected_rewards2 = self.dpo_loss(
            #     multiplellm_output["chosen_logps"], multiplellm_output["rejected_logps"], ref_chosen_logps, ref_rejected_logps
            # )
            #losses = losses + losses2
            #chosen_rewards = chosen_rewards + chosen_rewards2
            #rejected_rewards = rejected_rewards + rejected_rewards2
            #losses = losses2
            #chosen_rewards = chosen_rewards2
            #rejected_rewards = rejected_rewards2
        reward_accuracies = (chosen_rewards > rejected_rewards).float()

        if self.args.rpo_alpha is not None:
            losses = losses + self.args.rpo_alpha * model_output["nll_loss"]  # RPO loss from V3 of the paper

        if self.use_weighting:
            losses = losses * model_output["policy_weights"]

        if self.aux_loss_enabled:
            losses = losses + self.aux_loss_coef * model_output["aux_loss"]

        prefix = "eval_" if train_eval == "eval" else ""
        metrics[f"{prefix}rewards/chosen"] = self.accelerator.gather_for_metrics(chosen_rewards).mean().item()
        metrics[f"{prefix}rewards/rejected"] = self.accelerator.gather_for_metrics(rejected_rewards).mean().item()
        metrics[f"{prefix}rewards/accuracies"] = self.accelerator.gather_for_metrics(reward_accuracies).mean().item()
        metrics[f"{prefix}rewards/margins"] = (
            self.accelerator.gather_for_metrics(chosen_rewards - rejected_rewards).mean().item()
        )
        metrics[f"{prefix}logps/chosen"] = (
            self.accelerator.gather_for_metrics(model_output["chosen_logps"]).detach().mean().item()
        )
        metrics[f"{prefix}logps/rejected"] = (
            self.accelerator.gather_for_metrics(model_output["rejected_logps"]).detach().mean().item()
        )
        metrics[f"{prefix}logits/chosen"] = (
            self.accelerator.gather_for_metrics(model_output["mean_chosen_logits"]).detach().mean().item()
        )
        metrics[f"{prefix}logits/rejected"] = (
            self.accelerator.gather_for_metrics(model_output["mean_rejected_logits"]).detach().mean().item()
        )
        if self.args.rpo_alpha is not None:
            metrics[f"{prefix}nll_loss"] = (
                self.accelerator.gather_for_metrics(model_output["nll_loss"]).detach().mean().item()
            )
        if self.aux_loss_enabled:
            metrics[f"{prefix}aux_loss"] = (
                self.accelerator.gather_for_metrics(model_output["aux_loss"]).detach().mean().item()
            )

        return losses.mean(), metrics


    def compute_ref_log_probs(self, batch: dict[str, torch.LongTensor]) -> tuple[torch.Tensor, torch.Tensor]:
        """Computes log probabilities of the reference model for a single padded batch of a DPO specific dataset."""
        compte_ref_context_manager = (
            autocast(self.accelerator.device.type) if self._peft_has_been_casted_to_bf16 else nullcontext()
        )
        with torch.no_grad(), compte_ref_context_manager:
            if self.ref_model is None:
                with self.null_ref_context():
                    ref_model_output = self.custom_concatenated_forward(self.model, batch, multiplellm = False, is_ref_model=True)
            else:
                ref_model_output = self.custom_concatenated_forward(self.ref_model, batch, multiplellm = False, is_ref_model=True)
        # with torch.no_grad(), compte_ref_context_manager:
        #     if self.ref_model is None:
        #         with self.null_ref_context():
        #             ref_model_output_multiple = self.custom_concatenated_forward(self.model, batch, multiplellm = True, is_ref_model=True)
        #     else:
        #         ref_model_output_multiple = self.custom_concatenated_forward(self.ref_model, batch, multiplellm = False, is_ref_model=True)
        return ref_model_output["chosen_logps"], ref_model_output["rejected_logps"]


    def custom_concatenated_forward(
        self, model: nn.Module, batch: dict[str, Union[list, torch.LongTensor]], multiplellm: bool, is_ref_model: bool = False, 
    ):
        """
        Runs the given model on the given batch of inputs, concatenating the chosen and rejected inputs together.

        We do this to avoid doing two forward passes, because it's faster for FSDP.

        Args:
            model:
                Model to run the forward pass on.
            batch:
                Batch of input data.
            is_ref_model:
                Whether this method is being called for the reference model. If `True`, length desensitization is not
                applied.
        """
        num_examples = batch["prompt_input_ids"].shape[0]
        

        concatenated_batch = self.concatenated_inputs(batch, padding_value=self.padding_value)

        model_kwargs = {"use_cache": False}
        if self.aux_loss_enabled:
            model_kwargs["output_router_logits"] = True

        # Add the pixel values and attention masks for vision models
        if "pixel_values" in concatenated_batch:
            model_kwargs["pixel_values"] = concatenated_batch["pixel_values"]
        if "pixel_attention_mask" in concatenated_batch:
            model_kwargs["pixel_attention_mask"] = concatenated_batch["pixel_attention_mask"]
        if "image_sizes" in concatenated_batch:
            model_kwargs["image_sizes"] = concatenated_batch["image_sizes"]

        prompt_input_ids = concatenated_batch["prompt_input_ids"]
        prompt_attention_mask = concatenated_batch["prompt_attention_mask"]
        completion_input_ids = concatenated_batch["completion_input_ids"]
        completion_attention_mask = concatenated_batch["completion_attention_mask"]
        if self.is_encoder_decoder:
            labels = completion_input_ids
            labels[completion_attention_mask == 0] = self.label_pad_token_id
            outputs = model(
                input_ids=prompt_input_ids,
                attention_mask=prompt_attention_mask,
                labels=labels,  # we need the labels for the logits to be returned
                **model_kwargs,
            )
            logits = outputs.logits
            loss_mask = completion_attention_mask.bool()
        else:
            # Concatenate the prompt and completion inputs
            input_ids = torch.cat((prompt_input_ids, completion_input_ids), dim=1)
            attention_mask = torch.cat((prompt_attention_mask, completion_attention_mask), dim=1)
            # Mask the prompt but not the completion for the loss
            loss_mask = torch.cat(
                (torch.zeros_like(prompt_attention_mask), completion_attention_mask),
                dim=1,
            )

            # Flush and truncate
            if self.max_length is not None and self.max_length < attention_mask.size(1):
                if self.truncation_mode == "keep_start":
                    # Flush left to reduce the memory usage
                    # [[0, 0, x, x, x, x],  ->  [[x, x, x, x],
                    #  [0, x, x, x, 0, 0]]       [x, x, x, 0]]
                    attention_mask, input_ids, loss_mask = flush_left(attention_mask, input_ids, loss_mask)
                    attention_mask = attention_mask[:, : self.max_length]
                    input_ids = input_ids[:, : self.max_length]
                    loss_mask = loss_mask[:, : self.max_length]
                elif self.truncation_mode == "keep_end":
                    # Flush right before truncating left, then flush left
                    # [[0, 0, x, x, x, x],  ->  [[0, 0, x, x],
                    #  [0, x, x, x, 0, 0]]       [0, x, x, x]]
                    attention_mask, input_ids, loss_mask = flush_right(attention_mask, input_ids, loss_mask)
                    input_ids = input_ids[:, -self.max_length :]
                    attention_mask = attention_mask[:, -self.max_length :]
                    loss_mask = loss_mask[:, -self.max_length :]
                    attention_mask, input_ids, loss_mask = flush_left(attention_mask, input_ids, loss_mask)
                else:
                    raise ValueError(
                        f"Unknown truncation mode: '{self.truncation_mode}'. Should be one of ['keep_end', "
                        "'keep_start']."
                    )
            else:
                # Flush left to reduce the memory usage
                # [[0, 0, x, x, x, x],  ->  [[x, x, x, x],
                #  [0, x, x, x, 0, 0]]       [x, x, x, 0]]
                attention_mask, input_ids, loss_mask = flush_left(attention_mask, input_ids, loss_mask)

            if self.use_logits_to_keep:
                # Compute logits_to_keep based on loss_mask pattern:
                # [[0, 0, 0, x, x, x, x],
                #  [0, 0, 0, x, x, x, 0]]
                #         ^ start computing logits from here ([:, -(7-3+1):])
                first_compute_index = loss_mask.nonzero(as_tuple=True)[1].min()
                logits_to_keep = (loss_mask.shape[1] - first_compute_index).item() + 1  # +1 for the first label
                model_kwargs["logits_to_keep"] = logits_to_keep

            model_kwargs["output_hidden_states"] = True

            if self.padding_free:
                # Flatten the input_ids, position_ids, and loss_mask
                # input_ids = [[a, b, c, 0], ->     input_ids = [[a, b, c, d, e, f, g]]
                #              [d, e, f, g]]     position_ids = [[0, 1, 2, 0, 1, 2, 3]]
                input_ids = input_ids[attention_mask.bool()].unsqueeze(0)
                loss_mask = loss_mask[attention_mask.bool()].unsqueeze(0)
                position_ids = attention_mask.cumsum(1)[attention_mask.bool()].unsqueeze(0) - 1
                model_kwargs["position_ids"] = position_ids
            else:
                model_kwargs["attention_mask"] = attention_mask
            if multiplellm == False:
                outputs, scores = model(input_ids, **model_kwargs)
                #multiple_logits, labels = self.get_combined_logps(input_ids)
                logits = outputs.logits
            elif multiplellm == True:
                outputs, scores = model(input_ids, **model_kwargs)
                logits = outputs.logits
                del outputs
                with torch.no_grad():
    
                    multiple_hard_logits, _ = self.get_combined_logps(input_ids, if_hard = True)
                logits = (logits + multiple_hard_logits.detach())/2
                del multiple_hard_logits
                #del outputs
                
            # Offset the logits by one to align with the labels
            labels = torch.roll(input_ids, shifts=-1, dims=1)
            loss_mask = torch.roll(loss_mask, shifts=-1, dims=1).bool()

            if self.use_logits_to_keep:
                # Align labels with logits
                # logits:    -,  -, [x2, x3, x4, x5, x6]
                #                     ^ --------- ^       after logits[:, :-1, :]
                # labels:   [y0, y1, y2, y3, y4, y5, y6]
                #                         ^ --------- ^   with logits_to_keep=4, [:, -4:]
                # loss_mask: [0,  0,  0,  1,  1,  1,  1]
                labels = labels[:, -logits_to_keep:]
                loss_mask = loss_mask[:, -logits_to_keep:]

        if logits.shape[:2] != labels.shape[:2]:
            # for llava, the returned logits include the image tokens (placed before the text tokens)
            seq_len = labels.shape[1]
            logits = logits[:, -seq_len:]

        # Compute the log probabilities of the labels
        labels[~loss_mask] = 0  # dummy token; we'll ignore the losses on these tokens later
        per_token_logps = selective_log_softmax(logits, labels)
        per_token_logps[~loss_mask] = 0
        per_token_logps = torch.roll(per_token_logps, shifts=1, dims=1)

        if self.padding_free:
            # Unflatten the per_token_logps (shape: [1, sum_seq_len] -> [batch_size, seq_len])
            batch_size, seq_len = attention_mask.shape
            per_token_logps_ = torch.zeros(
                batch_size, seq_len, device=logits.device, dtype=logits.dtype
            )
            per_token_logps_[attention_mask.bool()] = per_token_logps
            per_token_logps = per_token_logps_

        all_logps = per_token_logps[:, 1:].sum(-1)

        output = {}

        if self.use_weighting:
            with torch.no_grad():
                # Eq (2) of the WPO paper: https://huggingface.co/papers/2406.11827
                logprobs = F.log_softmax(logits, dim=-1)
                weights_adjustment_factor = torch.logsumexp(2 * logprobs, dim=-1)  # same as sum(probs**2) in log space
                per_token_logps_adjusted = per_token_logps - weights_adjustment_factor
                all_weights = (per_token_logps_adjusted * loss_mask).sum(-1) / loss_mask.sum(-1)
                chosen_weights = all_weights[:num_examples]
                rejected_weights = all_weights[num_examples:]
                output["policy_weights"] = torch.clamp(torch.exp(chosen_weights + rejected_weights), max=1)

        if self.args.rpo_alpha is not None:
            # Only use the chosen logits for the RPO loss
            chosen_logits = logits[:num_examples, :-1] if not self.is_encoder_decoder else logits[:num_examples]
            chosen_labels = labels[:num_examples, :-1] if not self.is_encoder_decoder else labels[:num_examples]

            # Compute the log probabilities of the labels
            output["nll_loss"] = F.cross_entropy(
                torch.flatten(chosen_logits, end_dim=1), torch.flatten(chosen_labels, end_dim=1), ignore_index=0
            )

        if self.loss_type == "ipo":
            all_logps = all_logps / loss_mask.sum(-1)

        if self.args.ld_alpha is not None and not is_ref_model:
            # Compute response lengths based on loss_mask
            completion_lengths = loss_mask.sum(dim=1)

            chosen_lengths = completion_lengths[:num_examples]
            rejected_lengths = completion_lengths[num_examples:]
            public_lengths = torch.min(chosen_lengths, rejected_lengths)  # l_p in the paper
            public_lengths = torch.cat([public_lengths, public_lengths], dim=0)

            seq_len = per_token_logps.size(1)
            position_ids = torch.arange(seq_len, device=per_token_logps.device).expand_as(per_token_logps)

            ld_mask = position_ids < public_lengths.unsqueeze(1)
            mask = position_ids < completion_lengths.unsqueeze(1)

            front_mask = (ld_mask & mask).float()
            rear_mask = (~ld_mask & mask).float()
            front_logps = (per_token_logps * front_mask).sum(dim=1)
            rear_logps = (per_token_logps * rear_mask).sum(dim=1)

            all_logps = front_logps + self.args.ld_alpha * rear_logps

        output["chosen_logps"] = all_logps[:num_examples]
        output["rejected_logps"] = all_logps[num_examples:]

        # Compute the mean logits
        if self.padding_free:
            # position_ids contains a sequence of range identifiers (e.g., [[0, 1, 2, 0, 1, 2, 3, ...]]).
            # There are 2*num_examples ranges in total: the first half corresponds to the chosen tokens,
            # and the second half to the rejected tokens.
            # To find the start of the rejected tokens, we look for the num_examples+1-th zero in pos_id.
            split_idx = (position_ids == 0).nonzero(as_tuple=True)[1][num_examples]
            mean_chosen_logits = logits[0, :split_idx][loss_mask[0, :split_idx]].mean()
            mean_rejected_logits = logits[0, split_idx:][loss_mask[0, split_idx:]].mean()
        else:
            mean_chosen_logits = logits[:num_examples][loss_mask[:num_examples]].mean()
            mean_rejected_logits = logits[num_examples:][loss_mask[num_examples:]].mean()

        output["mean_chosen_logits"] = mean_chosen_logits
        output["mean_rejected_logits"] = mean_rejected_logits

        # if self.aux_loss_enabled:
        #     output["aux_loss"] = outputs.aux_loss

        return output
    def custom_compute_loss(self, outputs, inputs):
        # 在这里实现自定义的损失计算逻辑
        #print("inputs:", inputs.keys())
        logits,  labels = self.get_combined_logps(inputs["chosen_input_ids"])
        #print("logits.shape:", logits.shape)
        loss_fct = torch.nn.CrossEntropyLoss(ignore_index=-100)
        loss = loss_fct(
                    logits.contiguous().view(-1, logits.size(-1)),
                    labels.view(-1)
        )
        return loss.to("cuda:0")

np.random.seed(42)
torch.manual_seed(42)

parser = argparse.ArgumentParser()
parser.add_argument("--dataset", type=str, default="Dahoas/full-hh-rlhf")
parser.add_argument("--split", type=str, default="train")

parser.add_argument("--run_percent", type=float, default=100.)
parser.add_argument("--rm_model", type=str)
parser.add_argument("--llm1", type=str)
parser.add_argument("--llm2", type=str)
parser.add_argument("--llm3", type=str)

parser.add_argument("--max_new_token", type=int, default=400)
parser.add_argument("--idx", type=int, default=-1)

parser.add_argument("--llm_gpu_1", type=str, default="cuda:3")
parser.add_argument("--llm_gpu_2", type=str, default="cuda:1")
parser.add_argument("--llm_gpu_3", type=str, default="cuda:2")

parser.add_argument("--rm_gpu", type=str, default="cuda:2")
parser.add_argument("--recover", action='store_true', default = False)

parser.add_argument("--config", type=str)

parser.add_argument("--out_file", type=str)
parser.add_argument("--output_path", type=str)
parser.add_argument("--task_type", default = "direct", type=str)
parser.add_argument("--collab", default = False, type=str)
parser.add_argument("--base_model", default="TBD", type=str)
parser.add_argument("--router_base_model", default="TBD", type=str)
parser.add_argument("--tokenizer_base_model", default="TBD", type=str)
parser.add_argument("--sw_path", default="TBD", type=str)
parser.add_argument("--router_path", default="TBD", type=str)
parser.add_argument("--number", default=2, type=int)
parser.add_argument("--expname", default="Ultrafeedback", type=str)
parser.add_argument("--chunk", default=0, type=int)
parser.add_argument("--length", default=512, type=int)

args = parser.parse_args()
chunk = args.chunk
print("output_path:", args.output_path)
idx = args.idx

print(f"{args=}")

from typing import Sequence, Dict
import torch

IGNORE_INDEX = -100  # 你原来代码里没给，但通常是 -100

from typing import Sequence, Dict
import torch

IGNORE_INDEX = -100  # CrossEntropyLoss 默认忽略标签id


if args.recover:
    print("[INFO]: LOOKS LIKE YOU WANT TO RECOVER SOME RESULTS,")
    print("[INFO]: MAKE SURE ALL COMMANDLINE ARGS ARE EXACTLY THE SAME!!!")
    input("PRESS ENTER TO CONTINUE")

if not (args.max_new_token > 0):
    print("ERROR: Max tokens should be greater than 0!")
    exit(1)

cfg_path = Path(args.config)

if not cfg_path.exists():
    print("ERROR: Config doesn't exist!")
    exit(1)
    
out_path = Path(args.out_file + f"_ours.jsonl")
#print("output_path:", output_path)

if not out_path.exists() and args.recover:
    print("ERROR: out_path DOESN'T exist!")
    exit(1)

with open(cfg_path) as f:
    run_configs = [json.loads(line) for line in f.readlines()]
    
# validate configs
for run_config in run_configs:
    if "rm_weight" not in run_config:
        print(f"Missing key 'rm_weight' in {run_config=}")
        exit(1)
    elif "topk" not in run_config:
        print(f"Missing key 'topk' in {run_config=}")
        exit(1)
    elif "mode" not in run_config:
        print(f"Missing key 'mode' in {run_config=}")
        exit(1)
    elif "sample_temp" not in run_config:
        print(f"Missing key 'sample_temp' in {run_config=}")
        exit(1)

print(f"[INFO]: Loaded {len(run_configs)} run configs.")
print(f"[DEBUG]: {run_configs=}")
    
print(f"[INFO]: Loading dataset ({args.dataset=}, {args.split=})")
print(f"[INFO]: Out_file: ({args.out_file=})")



if args.dataset == "Dahoas/full-hh-rlhf":
    # FOR HHRLHF
    test_ds = load_dataset(args.dataset, split=args.split)
    test_ds = test_ds["prompt"]

elif args.dataset == "openbmb/UltraFeedback":
    print("Running openbmb/UltraFeedback")
    test_ds = load_dataset(args.dataset, split=args.split)
    test_ds = test_ds["instruction"]


elif args.dataset == "berkeley-nest/Nectar":
    print("Running berkeley-nest/Nectar")
    test_ds = load_dataset(args.dataset, split=args.split)
    test_ds = test_ds["prompt"]

elif args.dataset == "ultrafeedback":
    # print("Running HuggingFaceH4/ultrafeedback_binarized")
    # train_ds = load_dataset("HuggingFaceH4/ultrafeedback_binarized", split="train_prefs")
    # test_ds = load_dataset("HuggingFaceH4/ultrafeedback_binarized", split=args.split)
    # train_ds = train_ds.filter(lambda example: len(example["prompt"]) + len(example["chosen"][1]["content"]) <= 800)
    # train_ds = [ 
    #     "\n\nUser: " + example["prompt"] + "\n\nAssistant: " + example["chosen"][1]["content"]
    #     for example in train_ds
    # ]
    # test_ds = test_ds.filter(lambda example: len(example["prompt"])+ len(example["chosen"][1]["content"]) <= 800)
    # test_ds = [ 
    #     "\n\nUser: " + example["prompt"] + "\n\nAssistant: " + example["chosen"][1]["content"]
    #     for example in test_ds
    # ]
    print("Running HuggingFaceH4/ultrafeedback_binarized")
    ds = load_from_disk("/fsx/nuoyax/dataset/uf_train")
    
    train_ds = ds["train"]
    #train_ds = train_ds.filter(lambda example: len(example["text"]) <= 700)
    test_ds = ds["test"]
    #test_ds = test_ds.filter(lambda example:len(example["text"])<=700)

elif args.dataset == "perfectblend":
    print("Running PerfectBlend dataset")
    ds = load_from_disk("/fsx/nuoyax/dataset/pb_train")
    
    train_ds = ds["train"]
    #train_ds = train_ds.filter(lambda example: len(example["text"]) <= 900)
    test_ds = ds["test"]
    #test_ds = test_ds.filter(lambda example:len(example["text"])<=900)

    #train_ds = train_ds["text"]
    #test_ds = test_ds["text"]
    #train_ds = train_ds.filter(lambda example: len(example["conversations"][0]["value"]) + len(example["conversations"][1]["value"]) <= 1500)

elif args.dataset == "openhermes":
    print("Running PerfectBlend dataset")
    ds = load_from_disk("/fsx/nuoyax/dataset/openhermes_format")
    
    train_ds = ds["train"]
    #train_ds = train_ds.filter(lambda example: len(example["text"]) <= 900)
    test_ds = ds["test"]
    
    

elif args.dataset == "openai/webgpt_comparisons":
    print("Running webgpt_comparisons")
    test_ds = load_dataset(args.dataset, split=args.split)
    test_ds = test_ds["question"]

elif args.dataset == "mix":
    print("Running mixed_dataset3")
    test_ds = load_from_disk("/fsx/nuoyax/dataset/mixed_dataset3")
    test_ds = test_ds[args.split]
    filtered_ds = test_ds.filter(lambda example: len(example["prompt"]) <= 512)
    test_ds = filtered_ds["prompt"]

elif args.dataset == "mix-llama3":
    print("Running gsm8k")
    dataset = load_from_disk("/fsx/nuoyax/dataset/mix-llama3")
    train_ds = dataset["train"]
    test_ds = dataset["test"]
    #test_ds = test_ds.select(range(args.run_percent))
    #filtered_ds = test_ds.filter(lambda example: len(example["question"]) <= 512)
    train_ds = train_ds["text"]
    test_ds = test_ds["text"]
    #train_ds = train_ds["text"]
elif args.dataset == "dpo_sft_mix":
    print("Running dpo_sft_mix")
    dataset = load_from_disk("/fsx/nuoyax/dataset/pb_oh_mix")
    train_ds = dataset["train"]
    test_ds = dataset["test"]
    def add_label_tensor(example):
        example["label_tensor"] = 0 if example["label"] == "sft" else 1
        return example

    train_ds = train_ds.map(add_label_tensor)
    test_ds = test_ds.map(add_label_tensor)

from dataclasses import dataclass
from transformers.data.data_collator import DataCollatorMixin


@dataclass
class DataCollatorForPreferenceWithLabel(DataCollatorMixin):
    pad_token_id: int
    return_tensors: str = "pt"

    def torch_call(self, examples: list[Union[list[int], Any, dict[str, Any]]]) -> dict[str, Any]:
        # Convert to tensor
        
        prompt_input_ids = [torch.tensor(example["prompt_input_ids"]) for example in examples]
        prompt_attention_mask = [torch.ones_like(input_ids) for input_ids in prompt_input_ids]
        chosen_input_ids = [torch.tensor(example["chosen_input_ids"]) for example in examples]
        chosen_attention_mask = [torch.ones_like(input_ids) for input_ids in chosen_input_ids]
        rejected_input_ids = [torch.tensor(example["rejected_input_ids"]) for example in examples]
        rejected_attention_mask = [torch.ones_like(input_ids) for input_ids in rejected_input_ids]
        if "pixel_values" in examples[0]:
            pixel_values = [torch.tensor(example["pixel_values"]) for example in examples]
        if "pixel_attention_mask" in examples[0]:
            pixel_attention_mask = [torch.tensor(example["pixel_attention_mask"]) for example in examples]
        if "ref_chosen_logps" in examples[0] and "ref_rejected_logps" in examples[0]:
            ref_chosen_logps = torch.tensor([example["ref_chosen_logps"] for example in examples])
            ref_rejected_logps = torch.tensor([example["ref_rejected_logps"] for example in examples])

        # Pad
        output = {}
        output["prompt_input_ids"] = pad(prompt_input_ids, padding_value=self.pad_token_id, padding_side="left")
        output["prompt_attention_mask"] = pad(prompt_attention_mask, padding_value=0, padding_side="left")
        output["chosen_input_ids"] = pad(chosen_input_ids, padding_value=self.pad_token_id)
        output["chosen_attention_mask"] = pad(chosen_attention_mask, padding_value=0)
        output["rejected_input_ids"] = pad(rejected_input_ids, padding_value=self.pad_token_id)
        output["rejected_attention_mask"] = pad(rejected_attention_mask, padding_value=0)
        if "pixel_values" in examples[0]:
            output["pixel_values"] = pad(pixel_values, padding_value=0.0)
        if "pixel_attention_mask" in examples[0]:
            output["pixel_attention_mask"] = pad(pixel_attention_mask, padding_value=0)
        if "image_sizes" in examples[0]:
            output["image_sizes"] = torch.tensor([example["image_sizes"] for example in examples])
        if "ref_chosen_logps" in examples[0] and "ref_rejected_logps" in examples[0]:
            output["ref_chosen_logps"] = ref_chosen_logps
            output["ref_rejected_logps"] = ref_rejected_logps

        if "label_tensor" in examples[0]:
            #print("success!")
            output["label_tensor"] = torch.tensor([ex["label_tensor"] for ex in examples])


        return output
collator = DataCollatorForPreferenceWithLabel(pad_token_id=128009)




end_idx = int(len(test_ds) * (args.run_percent/100.))
print(f"[INFO]: {end_idx=}, {len(test_ds)=}")

#truncated_ds = test_ds[0:end_idx]
# random.seed(42)
# random.shuffle(test_ds)
# #truncated_ds = test_ds[chunk * end_idx:(chunk+1) * end_idx]
truncated_ds = test_ds
#random.seed(42)
#truncated_ds = random.sample(test_ds, end_idx)

print(f"{len(truncated_ds)=}")

print(f"[INFO]: Loading models ({args.llm1=}, {args.llm2=} {args.rm_model=})")
print("collab:", args.collab)
llm_list = [args.llm1, args.llm2, args.llm3]
llm_gpu_list = [args.llm_gpu_1, args.llm_gpu_2, args.llm_gpu_3]
need_lora = 1
search = ARGS(idx=idx, llm_list=llm_list,   rm=args.rm_model, need_lora = need_lora, number=args.number, expname = args.expname, base_model=args.base_model, router_base_model=args.router_base_model, llama_base_model=args.tokenizer_base_model, sw_path=args.sw_path, router_path=args.router_path, llm_gpu_list=llm_gpu_list, collab=args.collab, rm_gpu=args.rm_gpu)
print(f"[INFO]: Done")

# train_dataset = Dataset.from_dict({"text": train_ds})
# #train_dataset = train_dataset.select(range(10))
# eval_dataset = Dataset.from_dict({"text": truncated_ds})
#train_dataset = train_ds.select(range(min(len(train_ds), 30000)))
train_dataset = train_ds.select(range(min(len(train_ds), 200000)))
eval_dataset = test_ds
print(train_dataset[0])

for name, param in search.router.named_parameters():
    if "lora_" in name.lower():
        param.requires_grad = True
    elif "weight_proj" in name:
        param.requires_grad = True
    else:
        param.requires_grad = False
total_params = sum(p.numel() for p in search.router.parameters())
trainable_params = [(name, param) for name, param in search.router.named_parameters() if param.requires_grad]
trainable_num = sum(p.numel() for _, p in trainable_params)

print(f"Trainable parameters: {trainable_num} / {total_params} ({100 * trainable_num / total_params:.2f}%)")

for llm in [search.LLM1, search.LLM2, search.LLM3]:
    for param in llm.parameters():
        param.requires_grad = False

#data_collator = DataCollatorForPromptCompletion(tokenizer=search.tokenizer1)
# 使用示例
#search.router = search.router.float()
#search.router.gradient_checkpointing_enable()
training_args = DPOConfig(
    output_dir=args.output_path,
    per_device_train_batch_size=1,  # 根据显存调整
    num_train_epochs=1,
    logging_steps=10,
    save_steps=2000,
    #evaluation_strategy='steps',
    eval_steps=100,
    save_total_limit=2,
    learning_rate=1e-5,
    gradient_accumulation_steps=4, 
    report_to="none",
    max_grad_norm=1.0,
    #dataset_text_field="text",
    bf16=True,
    beta=0.1,
)



#train_dataset = Dataset.from_dict(data)
#eval_dataset = Dataset.from_dict(data)
search.tokenizer1.pad_token = search.tokenizer1.eos_token
search.router.to("cpu")
print(train_dataset[0])
trainer = RouterDPOTrainer(
            model=search.router,
            search_obj = search,
            ref_model=None,
            args=training_args,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            processing_class=search.tokenizer1,
            length=args.length,
            data_collator = collator,
            #peft_config=peft_config,
        )
print(trainer.data_collator)
trainer.train()

search.router = search.router.merge_and_unload()
# print("saving:")

search.router.save_pretrained(args.output_path + "final_checkpoint")


