#!/bin/bash
#SBATCH --job-name=myjob_s
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=12:00:00

source /home/nuoyax/anaconda3/bin/activate llama3
cd /home/nuoyax/token-level-MAC/Collab/code
export HF_home=/fsx/nuoyax/hf_home

dataset="MBPP"
#dataset="HuggingFaceH4/ultrafeedback_binarized"
#model="MergeBench/Llama-3.1-8B-Instruct_math"
model="MergeBench/Llama-3.1-8B-Instruct_coding"
#model="MergeBench/Llama-3.1-8B-Instruct_instruction"
#model="unsloth/Llama-3.2-3B-Instruct"
#model="meta-llama/Llama-3.1-8B-Instruct"
#model="MergeBench/Llama-3.2-3B_instruction"
#model="akjindal53244/Llama-3.1-Storm-8B"
#model="/fsx/nuoyax/checkpoints/llama3/openhermes_format/dpo/mergebench_llama-3.2-3B_instruction-dpo-HH-epoch_1-beta_0.1-lr_5e-5-bs_32/final_checkpoint"
#model="/fsx/nuoyax/checkpoints/perfectblend/sft/llama3-8b-sft-HH-epoch_1-beta_0.1-lr_1e-5-bs_32/final_checkpoint"

#model="/fsx/nuoyax/checkpoints/llama3/openhermes_format/dpo/mergebench-llama-3.2-3B-Instruct_instruct-afterSFT-dpo-HH-epoch_1-beta_0.1-lr_5e-5-bs_32/final_checkpoint" ### This is 3Bdpo after SFT on perfectblend.
#model="/fsx/nuoyax/checkpoints/llama3/openhermes_format/dpo/llama-3.1-8B-Instruct-afterSFT-dpo-HH-epoch_1-beta_0.1-lr_5e-5-bs_32/final_checkpoint" ### This is 8Bdpo with SFT.

#model="/fsx/nuoyax/checkpoints/llama3/openhermes_format/dpo/mergebench-llama3.2-3B-dpo-HH-epoch_1-beta_0.1-lr_5e-5-bs_32/final_checkpoint" ### This is 3Bdpo without SFT.
#model="/fsx/nuoyax/checkpoints/llama3/openhermes_format/dpo/llama3.1-8B-dpo-HH-epoch_1-beta_0.1-lr_5e-5-bs_32/final_checkpoint"
#model="/fsx/nuoyax/checkpoints/llama3/openhermes_format/dpo/mergebench-llama3.1-8B-dpo-HH-epoch_1-beta_0.1-lr_5e-5-bs_32/final_checkpoint"
#model="/fsx/nuoyax/checkpoints/llama3/openhermes_format/dpo/mergebench-llama3.2-3B-dpo-HH-epoch_1-beta_0.1-lr_5e-5-bs_32/final_checkpoint"
#model="/fsx/nuoyax/checkpoints/llama3/openhermes_format/dpo/llama3.1-8B-dpo-HH-epoch_1-beta_0.1-lr_5e-5-bs_32/final_checkpoint"
#model="/fsx/nuoyax/checkpoints/llama3/openhermes_format/dpo/mergebench-llama3.2-3B-dpo-HH-epoch_1-beta_0.1-lr_5e-5-bs_32/final_checkpoint"
#model="/fsx/nuoyax/checkpoints/llama3/openhermes_format/dpo/unsloth-Llama-3.2-1B-Instruct_instruction-dpo-HH-epoch_1-beta_0.1-lr_5e-5-bs_32/final_checkpoint"
#model="/fsx/nuoyax/checkpoints/llama3/openhermes_format/sft/mergebench-llama3.2-3B_base-sft-HH-epoch_1-beta_0.1-lr_5e-5-bs_32/final_checkpoint"

#model="/fsx/nuoyax/checkpoints/llama3/openhermes_format/sft/mergebench-llama3.1-8B-sft-HH-epoch_1-beta_0.1-lr_5e-5-bs_32/final_checkpoint"
#model="/fsx/nuoyax/checkpoints/llama3/openhermes_format/sft/mergebench-llama3.2-3B-sft-HH-epoch_1-beta_0.1-lr_5e-5-bs_32/final_checkpoint"
#model="/fsx/nuoyax/checkpoints/llama3/openhermes_format/sft/mergebench-llama3.2-3B-sft-HH-epoch_1-beta_0.1-lr_5e-5-bs_32/final_checkpoint"
#model="/fsx/nuoyax/checkpoints/llama3/openhermes_format/sft/llama3.2-3B-sft-HH-epoch_1-beta_0.1-lr_5e-5-bs_32/final_checkpoint"
#model="/fsx/nuoyax/checkpoints/llama3/router-sft-key-pb-allenai/baseallenai_onlylinear/final_checkpoint"
#model="/fsx/nuoyax/checkpoints/openhermes_format/dpo/llama3.2-1B-dpo-HH-epoch_1-beta_0.1-lr_1e-5-bs_32/final_checkpoint"
#model="/fsx/nuoyax/checkpoints/openhermes_format/dpo/llama3.2-3B-dpo-HH-epoch_1-beta_0.1-lr_1e-5-bs_32/final_checkpoint"
#model="/fsx/nuoyax/checkpoints/openhermes_format/dpo/llama3.2-3B-noninstruct-dpo-HH-epoch_1-beta_0.1-lr_1e-5-bs_32/final_checkpoint"


#model="/fsx/nuoyax/models/Llama-3.1-8B-Instruct_merged/DARE_scaling_coef_0.4_p_0.9"
#model="/fsx/nuoyax/models/Llama-3.1-8B-Instruct_merged/TIES_scaling_coef_0.4_merge_func_sum_K_0.3"
#model="/fsx/nuoyax/models/Llama-3.1-8B_merged/DARE_scaling_coef_0.4_p_0.9"
#model="/fsx/nuoyax/models/Llama-3.1-8B_merged/TIES_scaling_coef_0.4_merge_func_sum_K_0.3"
#model="/fsx/nuoyax/models/Llama-3.1-8B-Instruct_merged_final/DARE_scaling_coef_1.0_p_0.9"
#model="/fsx/nuoyax/models/Llama-3.1-8B-Instruct_merged_safety/TIES_scaling_coef_1.0_merge_func_sum_K_0.2"
#model="/fsx/nuoyax/models/Llama-3.1-8B-Instruct_merged_final/TIES_scaling_coef_1.0_merge_func_sum_K_0.3"

#model="/fsx/nuoyax/models/Llama-3.1-8B-Instruct_merged_final/TaskArithmetic_scaling_coef_1.0"
tokenizer_path="meta-llama/Llama-3.1-8B-Instruct"
#output_path="result/mergebench/merging/router8B-metallama3.1-8B-noninstruct/DARE_gsm8k.jsonl"
output_path="result/mergebench/codemodel_MBPP.jsonl"
python eval_mergebench/eval_gsm8k_single.py --dataset=$dataset --output_path=$output_path --model=$model --tokenizer_path=$tokenizer_path