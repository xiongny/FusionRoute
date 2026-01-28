#!/bin/bash
#SBATCH --job-name=myjob_s
#SBATCH --partition=learnai
#SBATCH --gres=gpu:4
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=24:00:00

source /home/nuoyax/anaconda3/bin/activate llama3
cd /home/nuoyax/FusionRoute/FusionRoute/code
export HF_home=/fsx/nuoyax/hf_home
llm1="MergeBench/Llama-3.1-8B-Instruct_math"
llm2="MergeBench/Llama-3.1-8B-Instruct_coding"
llm3="meta-llama/Llama-3.1-8B-Instruct"

out_file="result/mergebench/sft_dpo/router-8B-mix/onlymodel_gsm8k"


dataset="gsm8k"
collab="router"
#expname="router_combine"
expname="only_model"
base_model="meta-llama/Llama-3.1-8B-Instruct"
router_base_model="meta-llama/Llama-3.1-8B-Instruct"
tokenizer_base_model="meta-llama/Llama-3.1-8B-Instruct"

rm_model="Ray2333/reward-model-Mistral-7B-instruct-Unified-Feedback"
router_path="/fsx/nuoyax/checkpoints/llama3/router-dpo-sft-mix-key/router8B-allinstructversion-weight3-combinetraining-metallama3.1-8B-afterSFT-mergebench/final_checkpoint"
sw_path="/fsx/nuoyax/checkpoints/HH/rm_2/AmberYifan/llama2-7b-sft-hh-arm-HH-epoch_1-beta_0.05-lr_5e-4-bs_32/score_weight.pt"

python eval_mergebench/eval_gsm8k.py --n 3 --run_percent 200 --number 1 --chunk 0 --expname=$expname --config="example.config" --llm1=$llm1 --llm2=$llm2 --llm3=$llm3 \
    --rm_model=$rm_model --router_base_model=$router_base_model --out_file=$out_file --dataset=$dataset --collab=$collab \
    --base_model=$base_model --tokenizer_base_model=$tokenizer_base_model \
    --sw_path=$sw_path --router_path=$router_path --split="test_prefs"