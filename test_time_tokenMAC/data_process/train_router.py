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

def score_accuracy(trainer, eval_dataloader = None):
    """
    返回 {'score_acc': 0.xxxx}
    — trainer: 已经构建好的 RouterTrainer
    — eval_dataloader: 可选；不传就用 trainer 默认的
    """
    model = trainer.model
    model.eval()
    if eval_dataloader is None:
        eval_dataloader = trainer.get_eval_dataloader()

    correct = 0
    total   = 0

    for batch in eval_dataloader:
        batch = {k: v.to(trainer.args.device) for k, v in batch.items()}

        scores = batch.pop("scores")               # (B, L, K) —— K 不再固定 2
        with torch.no_grad():
            outputs, output_scores = model(**batch)
        output_scores = output_scores[..., :-1, :] # 与训练时保持一致

        # 只保留非 IGNORE_INDEX 的 token
        mask = ~(scores == IGNORE_INDEX).all(dim=-1)        # (B, L)
        num_choices = scores.size(-1)                       # = K
        scores = scores[mask].reshape(-1, num_choices)      # (N, K)
        output_scores = output_scores[mask].reshape(-1, num_choices)

        mask = ~(scores == 0.25).all(dim=-1)
        #print("output_scores:", output_scores[0,:])
        assert scores.shape == output_scores.shape
        scores = scores[mask]
        output_scores = output_scores[mask]

        # 取 argmax 比较 —— 支持 K≥2
        preds_mask   = output_scores == output_scores.max(dim=-1, keepdim=True).values
        targets_mask = scores == scores.max(dim=-1, keepdim=True).values

        # 按行(and) 后 any()，只要有交集就算对
        correct += (preds_mask & targets_mask).any(dim=-1).sum().item()
        total   += preds_mask.size(0)

    acc = correct / total
    return {f"eval_score_acc": acc}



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
        num_choices = scores.size(-1)
        output_scores = output_scores[..., :-1, :]


        #print("output_scores:", output_scores.shape)
        mask = ~(scores == IGNORE_INDEX).all(dim=-1)
        #mask = mask.unsqueeze(-1)

        scores = scores[mask].view(-1, num_choices)
        output_scores = output_scores[mask].view(-1,num_choices)
        #print("scores:", scores[0, :])
        
        output_scores = torch.softmax(output_scores, dim=-1)
        mask = ~(scores == 0.25).all(dim=-1)
        #print("output_scores:", output_scores[0,:])
        assert scores.shape == output_scores.shape
        scores = scores[mask]
        output_scores = output_scores[mask]

        #print("output_scores.requires_grad:", output_scores.requires_grad)


        shift_logits = logits[..., :-1, :].contiguous()
        shift_labels = labels[..., 1:].contiguous()
        #shift_weights = weights[..., 1:].contiguous()

        loss_fct = torch.nn.CrossEntropyLoss(reduction='none')

        
        max_val, _ = scores.max(dim=-1, keepdim=True)
        #multi_hard_label = (scores == max_val).float()  
        multi_mask = (scores == max_val).float()
        multi_count = multi_mask.sum(dim=-1, keepdim=True)  # [batch, 1]

        
        multi_hard_label = multi_mask / multi_count
        loss_fct2 = torch.nn.BCEWithLogitsLoss()


        
        loss = loss_fct(shift_logits.view(-1, shift_logits.size(-1)),
                        shift_labels.view(-1)).mean()
        score_loss = loss_fct2(output_scores, multi_hard_label)
        loss_fct3 = torch.nn.MSELoss()
        #mse_loss = loss_fct3(scores, output_scores)
        score_loss = score_loss.mean()
        #print("score_loss:", score_loss)
        #print("scores:", scores, output_scores)
        #print("score_loss:", score_loss)
        #weighted_loss = loss * shift_weights.view(-1)

        total_loss = score_loss #+ score_loss
        #total_loss = mse_loss
        #print("total_loss:", total_loss)
        return (total_loss, outputs) if return_outputs else total_loss

    def evaluate(self, eval_dataset=None, ignore_keys=None, metric_key_prefix="eval"):
        # 先跑父类的评估（可选：想要 loss/CE 等指标就保留）
        metrics = super().evaluate(eval_dataset, ignore_keys, metric_key_prefix)
        # 再加 score_acc
        accu = score_accuracy(self)
        print("Score_accuracy:", accu)
        metrics.update(accu)
        return metrics