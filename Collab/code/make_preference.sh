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

llm1="MergeBench/Llama-3.1-8B_math"
llm2="MergeBench/Llama-3.1-8B_coding"
llm3="MergeBench/Llama-3.1-8B-Instruct_instruction"
reward_model="Skywork/Skywork-Reward-V2-Llama-3.1-8B"

dataset="/fsx/nuoyax/dataset/pb_train"
#dataset="HuggingFaceH4/ultrafeedback_binarized"
output_path="/fsx/nuoyax/dataset/pb_train_pref"


python make_preference.py --dataset=$dataset --output_path=$output_path --llm1=$llm1 --llm2=$llm2 --llm3=$llm3 --reward=$reward_model