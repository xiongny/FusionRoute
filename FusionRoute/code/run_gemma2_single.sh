#!/bin/bash
#SBATCH --job-name=myjob_s
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=12:00:00

source /home/nuoyax/anaconda3/bin/activate llama3
cd /home/nuoyax/token-level-MAC/test_time_tokenMAC/code
export TORCH_COMPILE_DISABLE=1
export HF_home=/fsx/nuoyax/hf_home

dataset="perfectblend"
#dataset="openhermes"
#dataset="HuggingFaceH4/ultrafeedback_binarized"
#model="/fsx/nuoyax/models/gemma-2-2b-it_merged_final_mergebench/DARE_scaling_coef_1.0_p_0.9"

#model2="/fsx/nuoyax/models/gemma-2-2b-it_merged_final_mergebench/TaskArithmetic_scaling_coef_1.0"
#model="/fsx/nuoyax/checkpoints/gemma2/mergebenchinstructgemma/dpo-gemma2/dpo/gemma2-DPO-dpo-HH-epoch_1-beta_0.1-lr_1e-5-bs_32/final_checkpoint"


model="MergeBench/gemma-2-2b-it_instruction"
tokenizer_path="google/gemma-2-2b-it"
output_path="result/winrate_final/gemma2/basemodel/instructmodel_pb.jsonl"
#output_path2="result/winrate_final/gemma2/finetune/dpo_finetune_oh.jsonl"
python run_llama3_single.py --dataset="perfectblend" --output_path=$output_path --model=$model --tokenizer_path=$tokenizer_path
#python run_llama3_single.py --dataset="openhermes" --output_path=$output_path2 --model=$model --tokenizer_path=$tokenizer_path