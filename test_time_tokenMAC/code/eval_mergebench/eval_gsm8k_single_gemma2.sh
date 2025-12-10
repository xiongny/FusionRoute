#!/bin/bash
#SBATCH --job-name=myjob_s
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=24:00:00

source /home/nuoyax/anaconda3/bin/activate llama3
cd /home/nuoyax/token-level-MAC/Collab/code
export TORCH_COMPILE_DISABLE=1
export HF_home=/fsx/nuoyax/hf_home

#dataset="gsm8k"
#dataset="HuggingFaceH4/ultrafeedback_binarized"
#model="MergeBench/gemma-2-2b-it_math"

#model="MergeBench/gemma-2-2b-it_coding"
#model="google/gemma-2-2b-it"
#model="MergeBench/gemma-2-2b-it_instruction"
#model="/fsx/nuoyax/models/gemma-2-2b-it_merged_final_mergebench/TA_scaling_coef_1.0_p_0.9"
#model="/fsx/nuoyax/checkpoints/gemma2/mergebenchinstructgemma/dpo-gemma2/dpo/gemma2-DPO-dpo-HH-epoch_1-beta_0.1-lr_1e-5-bs_32/final_checkpoint"
model="/fsx/nuoyax/checkpoints/gemma2/mergebenchinstructgemma/sft-gemma2/sft/gemma2-SFT-sft-HH-epoch_1-beta_0.1-lr_1e-5-bs_32/final_checkpoint"
#model="/fsx/nuoyax/models/gemma-2-2b-it_merged_final_mergebench/TaskArithmetic_scaling_coef_1.0"
#model="/fsx/nuoyax/checkpoints/gemma2/dpo-gemma2/dpo/gemma2-DPO-dpo-HH-epoch_1-beta_0.1-lr_1e-5-bs_32/final_checkpoint"
tokenizer_path="google/gemma-2-2b-it"


#output_path="result/mergebench/sft/finetune/router8B-metallama3.1-8B-noninstruct/TA_ifeval.jsonl"
#output_path="result/mergebench_qwen3/sft/finetune/baseTaskArithmetic_1.0_ifeval.jsonl"
#output_path="result/mergebench_gemma2/mergebench-instruct/sft/finetune_gsm8k.jsonl"
python eval_mergebench/eval_gsm8k_single.py --dataset="gsm8k" --output_path="result/mergebench_gemma2/mergebench-instruct/sft/finetune_gsm8k.jsonl" --model=$model --tokenizer_path=$tokenizer_path
python eval_mergebench/eval_gsm8k_single.py --dataset="MATH500" --output_path="result/mergebench_gemma2/mergebench-instruct/sft/finetune_math500.jsonl" --model=$model --tokenizer_path=$tokenizer_path
python eval_mergebench/eval_MBPP_single.py --dataset="MBPP" --output_path="result/mergebench_gemma2/mergebench-instruct/sft/finetune_MBPP.jsonl" --model=$model --tokenizer_path=$tokenizer_path
python eval_mergebench/eval_humaneval_single.py --dataset="humaneval" --output_path="result/mergebench_gemma2/mergebench-instruct/sft/finetune_humaneval.jsonl" --model=$model --tokenizer_path=$tokenizer_path
python eval_mergebench/eval_ifeval_single.py --dataset="Ifeval" --output_path="result/mergebench_gemma2/mergebench-instruct/sft/finetune_ifeval.jsonl" --model=$model --tokenizer_path=$tokenizer_path
