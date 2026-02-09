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
out_file="result/winrate_final/8Bsft/llama_routercombine_pb"
dataset="perfectblend"
collab="router"  ### You can use collab="collab" for COLLAB experiment. 

expname="router_combine"  ### You can choose "router_combine", "only_model", "router_model"
### router_combine: combine the router logits with model logits
### only_model: only use model logits
### router_model: only use router logits


base_model="meta-llama/Llama-3.1-8B-Instruct"
router_base_model="meta-llama/Llama-3.1-8B-Instruct"
tokenizer_base_model="meta-llama/Llama-3.1-8B-Instruct"


rm_model="Ray2333/reward-model-Mistral-7B-instruct-Unified-Feedback"

router_path="/fsx/nuoyax/checkpoints/llama3/router-sft-pb/router8B-allinstructversion-metallama3.1-8B/final_checkpoint"
sw_path=" "

python run_llama3.py --n 3 --run_percent 200 --number 1 --chunk 0 --expname=$expname --config="example.config" --llm1=$llm1 --llm2=$llm2 --llm3=$llm3 \
    --rm_model=$rm_model --router_base_model=$router_base_model --out_file=$out_file --dataset=$dataset --collab=$collab \
    --base_model=$base_model --tokenizer_base_model=$tokenizer_base_model \
    --sw_path=$sw_path --router_path=$router_path --split="test_prefs"