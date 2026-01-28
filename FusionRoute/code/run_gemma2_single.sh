#!/bin/bash
#SBATCH --job-name=myjob_s
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=12:00:00

source /home/nuoyax/anaconda3/bin/activate llama3
cd /home/nuoyax/FusionRoute/FusionRoute/code
export TORCH_COMPILE_DISABLE=1
export HF_home=/fsx/nuoyax/hf_home

dataset="perfectblend"

model="MergeBench/gemma-2-2b-it_instruction"
tokenizer_path="google/gemma-2-2b-it"
output_path="result/winrate_final/gemma2/basemodel/instructmodel_pb.jsonl"
python run_llama3_single.py --dataset="perfectblend" --output_path=$output_path --model=$model --tokenizer_path=$tokenizer_path
