import torch
from torch import nn
from transformers import AutoTokenizer, AutoModelForCausalLM, Trainer, TrainingArguments, LlamaForCausalLM, Qwen2ForCausalLM, Gemma2ForCausalLM
from datasets import Dataset, load_from_disk
from peft import PeftConfig, PeftModel, LoraConfig


class Router(LlamaForCausalLM):
    def __init__(self, config, n=3):
        super().__init__(config)
        self.n = n
        # self.weight_proj =  nn.Sequential(
        #     nn.Linear(config.hidden_size, config.hidden_size),
        #     nn.ReLU(),
        #     nn.Linear(config.hidden_size, n)
        # ) # n is the number of LLMs.
        self.weight_proj = nn.Linear(config.hidden_size, self.n)
        #print("weight_proj.requires_grad:", self.weight_proj.weight.requires_grad)

    def forward(self, input_ids, attention_mask=None,  output_hidden_states=True, scores=None, **kwargs):
        outputs = super().forward(
            input_ids, attention_mask=attention_mask,  output_hidden_states=True, **kwargs
        )
        
        last_hidden = outputs.hidden_states[-1]  # [batch, seq_len, hidden_size]
        
        scores = self.weight_proj(last_hidden)  # [batch, seq_len, n]

        return outputs, scores



class QwenRouter(Qwen2ForCausalLM):
    def __init__(self, config, n=3):
        super().__init__(config)
        self.n = n
        # self.weight_proj =  nn.Sequential(
        #     nn.Linear(config.hidden_size, config.hidden_size),
        #     nn.ReLU(),
        #     nn.Linear(config.hidden_size, n)
        # ) # n is the number of LLMs.
        self.weight_proj = nn.Linear(config.hidden_size, self.n)
        #print("weight_proj.requires_grad:", self.weight_proj.weight.requires_grad)

    def forward(self, input_ids, attention_mask=None,  output_hidden_states=True, scores=None, **kwargs):
        outputs = super().forward(
            input_ids, attention_mask=attention_mask,  output_hidden_states=True, **kwargs
        )
        
        last_hidden = outputs.hidden_states[-1]  # [batch, seq_len, hidden_size]
        
        scores = self.weight_proj(last_hidden)  # [batch, seq_len, n]

        return outputs, scores



# class GemmaRouter(nn.Module):
#     def __init__(self, base_model, n=3):
#         super().__init__()
#         self.base_model = base_model  # 已加载的 gemma
#         self.n = n
#         self.weight_proj = nn.Linear(base_model.config.hidden_size, n)
#         self.device = base_model.device

#     def forward(self, input_ids, attention_mask=None, **kwargs):
#         outputs = self.base_model(
#             input_ids=input_ids,
#             attention_mask=attention_mask,
#             output_hidden_states=True,
#             **kwargs
#         )
#         last_hidden = outputs.hidden_states[-1]
#         scores = self.weight_proj(last_hidden)
#         return outputs, scores

class GemmaRouter(Gemma2ForCausalLM):
    def __init__(self, config, n=3):
        super().__init__(config)
        self.n = n
        # self.weight_proj =  nn.Sequential(
        #     nn.Linear(config.hidden_size, config.hidden_size),
        #     nn.ReLU(),
        #     nn.Linear(config.hidden_size, n)
        # ) # n is the number of LLMs.
        base_model = Gemma2ForCausalLM.from_pretrained(config._name_or_path)
        self.load_state_dict(base_model.state_dict(), strict=False)
        self.weight_proj = nn.Linear(config.hidden_size, self.n)
        #print("weight_proj.requires_grad:", self.weight_proj.weight.requires_grad)

    def forward(self, input_ids, attention_mask=None,  output_hidden_states=True, scores=None, **kwargs):
        outputs = super().forward(
            input_ids, attention_mask=attention_mask,  output_hidden_states=True, **kwargs
        )
        
        last_hidden = outputs.hidden_states[-1]  # [batch, seq_len, hidden_size]
        
        scores = self.weight_proj(last_hidden)  # [batch, seq_len, n]

        return outputs, scores