import sys
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import datasets
import torch
import transformers
from torch.utils.data import Dataset
from tqdm import tqdm
from transformers import Trainer
from trl import SFTTrainer

IGNORE_INDEX = -100

class RouterTrainer(SFTTrainer):
    # def forward(self, input_ids, attention_mask=None, labels=None, scores=None, **kwargs):
    #     outputs = super().forward(
    #         input_ids=input_ids,
    #         attention_mask=attention_mask,
    #         labels=labels,
    #         output_hidden_states=True,
    #         **kwargs
    #     )
    #     return outputs
    def compute_loss(self, model, inputs, return_outputs=False):
        labels = inputs.pop("labels")
        scores = inputs.pop("scores") 
        #print("scores:", scores.shape) 

        outputs, output_scores = model(**inputs)
        logits = outputs.logits 
        output_scores = output_scores[..., :-1, :]
        #print("output_scores:", output_scores.shape)
        mask = ~(scores == IGNORE_INDEX).all(dim=-1)
        #mask = mask.unsqueeze(-1)

        scores = scores[mask].view(-1, 2)
        output_scores = output_scores[mask].view(-1,2)
        #print("scores:", scores[0, :])
        
        output_scores = torch.softmax(output_scores, dim=-1)
        #print("output_scores:", output_scores[0,:])
        assert scores.shape == output_scores.shape

        #print("output_scores.requires_grad:", output_scores.requires_grad)


        shift_logits = logits[..., :-1, :].contiguous()
        shift_labels = labels[..., 1:].contiguous()
        #shift_weights = weights[..., 1:].contiguous()

        loss_fct = torch.nn.CrossEntropyLoss(reduction='none')

        loss_fct2 = torch.nn.MSELoss()
        
        loss = loss_fct(shift_logits.view(-1, shift_logits.size(-1)),
                        shift_labels.view(-1)).mean()
        score_loss = loss_fct2(scores, output_scores)
        #print("score_loss:", score_loss)
        #weighted_loss = loss * shift_weights.view(-1)

        total_loss = loss + score_loss
        #print("total_loss:", total_loss)
        return (total_loss, outputs) if return_outputs else total_loss