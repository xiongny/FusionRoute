import torch
from torch import nn
from transformers import AutoTokenizer, AutoModelForCausalLM, Trainer, TrainingArguments, LlamaForCausalLM
from datasets import Dataset, load_from_disk
from peft import PeftConfig, PeftModel, LoraConfig


class Router(LlamaForCausalLM):
    def __init__(self, config, n=2):
        super().__init__(config)
        self.n = n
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