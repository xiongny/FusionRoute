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
export HF_home=/fsx/nuoyax/hf_home

dataset="MBPP"

model="MergeBench/Llama-3.1-8B-Instruct_coding"
tokenizer_path="meta-llama/Llama-3.1-8B-Instruct"
output_path="result/mergebench/codemodel_MBPP.jsonl"
python eval_mergebench/eval_gsm8k_single.py --dataset=$dataset --output_path=$output_path --model=$model --tokenizer_path=$tokenizer_path