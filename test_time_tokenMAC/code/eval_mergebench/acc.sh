#!/bin/bash
#SBATCH --job-name=myjob_s
#SBATCH --partition=learnai
#SBATCH --account=all
#SBATCH --gres=gpu:4
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=24:00:00

source /home/nuoyax/anaconda3/bin/activate llama3
cd /home/nuoyax/token-level-MAC/Collab/code
export HF_home=/fsx/nuoyax/hf_home

dataset="humaneval"
#response_file="result/mergebench_qwen3/sft/router8B-metallama3.1-8B/routercombine_humaneval.jsonl"
#response_file="result/mergebench_gemma2/mergebench-instruct/sft_dpo/routercombine_weight1_combinetraining_humaneval.jsonl"
#response_file="result/mergebench/sft/router8B-metallama3.1-8B/onlymodel_humaneval.jsonl"
response_file="result/mergebench/seq_select_humaneval.jsonl"
#response_file="result/mergebench_gemma2/merging/TA_humaneval.jsonl"
#response_file="result/mergebench/sft_dpo/8bdpo_humaneval.jsonl"
#response_file="result/mergebench/sft/router8B-metallama3.1-8B-combine/combinetraining_humaneval.jsonl"
#response_file="result/mergebench/dpo/instructmathmodel_humaneval.jsonl"
#response_file="result/mergebench/dpo/collab_humaneval_1.jsonl"
#response_file="result/mergebench/sft_dpo/router-8B-mix/routercombine_weight0.5_combinetraining_humaneval.jsonl"
#response_file="result/mergebench/sft/router8B-metallama3.1-8B/routercombine_humaneval.jsonl"
#response_file="result/mergebench/sft_dpo/router-8B/onlymodel_math.jsonl"
python eval_mergebench/acc_humaneval.py --dataset=$dataset --response_file=$response_file