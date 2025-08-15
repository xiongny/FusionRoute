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

dataset="openhermes"
#dataset="HuggingFaceH4/ultrafeedback_binarized"
#model="MergeBench/Llama-3.1-8B_coding"
#model="MergeBench/Llama-3.1-8B-Instruct_instruction"
#model="unsloth/Llama-3.2-3B-Instruct"
#model="meta-llama/Llama-3.1-8B-Instruct"
#model="MergeBench/Llama-3.2-3B_instruction"
#model="/fsx/nuoyax/checkpoints/llama3/openhermes_format/dpo/mergebench_llama-3.2-3B_instruction-dpo-HH-epoch_1-beta_0.1-lr_5e-5-bs_32/final_checkpoint"

#model="/fsx/nuoyax/checkpoints/llama3/openhermes_format/dpo/mergebench-llama3.1-8B-dpo-HH-epoch_1-beta_0.1-lr_5e-5-bs_32/final_checkpoint"
#model="/fsx/nuoyax/checkpoints/llama3/openhermes_format/dpo/mergebench-llama3.2-3B-dpo-HH-epoch_1-beta_0.1-lr_5e-5-bs_32/final_checkpoint"
#model="/fsx/nuoyax/checkpoints/llama3/openhermes_format/dpo/llama3.1-8B-dpo-HH-epoch_1-beta_0.1-lr_5e-5-bs_32/final_checkpoint"
#model="/fsx/nuoyax/checkpoints/llama3/openhermes_format/dpo/mergebench-llama3.2-3B-dpo-HH-epoch_1-beta_0.1-lr_5e-5-bs_32/final_checkpoint"
#model="/fsx/nuoyax/checkpoints/llama3/openhermes_format/dpo/unsloth-Llama-3.2-1B-Instruct_instruction-dpo-HH-epoch_1-beta_0.1-lr_5e-5-bs_32/final_checkpoint"
model="/fsx/nuoyax/checkpoints/llama3/openhermes_format/sft/mergebench-llama3.2-3B_base-sft-HH-epoch_1-beta_0.1-lr_5e-5-bs_32/final_checkpoint"

#model="/fsx/nuoyax/checkpoints/llama3/openhermes_format/sft/mergebench-llama3.1-8B-sft-HH-epoch_1-beta_0.1-lr_5e-5-bs_32/final_checkpoint"
#model="/fsx/nuoyax/checkpoints/llama3/openhermes_format/sft/mergebench-llama3.2-3B-sft-HH-epoch_1-beta_0.1-lr_5e-5-bs_32/final_checkpoint"
#model="/fsx/nuoyax/checkpoints/llama3/openhermes_format/sft/mergebench-llama3.2-3B-sft-HH-epoch_1-beta_0.1-lr_5e-5-bs_32/final_checkpoint"
#model="/fsx/nuoyax/checkpoints/llama3/openhermes_format/sft/llama3.2-3B-sft-HH-epoch_1-beta_0.1-lr_5e-5-bs_32/final_checkpoint"
#model="/fsx/nuoyax/checkpoints/llama3/router-sft-key-pb-allenai/baseallenai_onlylinear/final_checkpoint"
#model="/fsx/nuoyax/checkpoints/openhermes_format/dpo/llama3.2-1B-dpo-HH-epoch_1-beta_0.1-lr_1e-5-bs_32/final_checkpoint"
#model="/fsx/nuoyax/checkpoints/openhermes_format/dpo/llama3.2-3B-dpo-HH-epoch_1-beta_0.1-lr_1e-5-bs_32/final_checkpoint"
#model="/fsx/nuoyax/checkpoints/openhermes_format/dpo/llama3.2-3B-noninstruct-dpo-HH-epoch_1-beta_0.1-lr_1e-5-bs_32/final_checkpoint"
output_path="result/llama3.2-3B/(base)instruct-mergebench-sft-oh.jsonl"

python run_llama3_single.py --dataset=$dataset --output_path=$output_path --model=$model