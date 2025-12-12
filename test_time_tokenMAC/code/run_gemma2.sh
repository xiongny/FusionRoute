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
cd /home/nuoyax/token-level-MAC/test_time_tokenMAC/code
export HF_home=/fsx/nuoyax/hf_home

llm1="MergeBench/gemma-2-2b-it_math"

llm2="MergeBench/gemma-2-2b-it_coding"
llm3="MergeBench/gemma-2-2b-it_instruction"
#llm3="akjindal53244/Llama-3.1-Storm-8B"
#llm3="MergeBench/Llama-3.1-8B_instruction"
#llm3="MergeBench/Llama-3.1-8B-Instruct_instruction"
#out_file="result/base/routercombine_llama_pb2_test"
out_file="result/winrate_final/gemma2/sftdpomix/mergebenchinstruct_combinetraining_pb_onlymodel"
#out_file="result/winrate_final/gemma2/sftdpomix/mergebenchinstruct_weight1_pb"
#out_file="result/dpo/routercombine_allinstruct_dpolinear_combineDPO_3.23B_oh.jsonl"
#out_file="result/dpo/routercombine_mergebench_oh_router3.23B_sftlinear_oh"
#out_file="run_outs_test/test"
dataset="perfectblend"
#dataset="openhermes"
#dataset="perfectblend"
#dataset="Dahoas/full-hh-rlhf"
collab="router"
expname="only_model"

#base_model="argsearch/llama-7b-sft-float32"
base_model="google/gemma-2-2b-it"
router_base_model="google/gemma-2-2b-it"
#router_base_model="TinyLlama/TinyLlama-1.1B-Chat-v1.0"
#router_base_model="meta-llama/Llama-2-7b-chat-hf"
tokenizer_base_model="google/gemma-2-2b-it"

#rm_model="Ray2333/reward-model-Mistral-7B-instruct-Unified-Feedback"
rm_model="weqweasdas/RM-Gemma-2B"
#rm_model="Skywork/Skywork-Reward-V2-Llama-3.1-8B"


#router_path="/fsx/nuoyax/checkpoints/gemma2/router-sft-pb/router2B-weight3-allinstructversion-mergebenchgemma2binstruct/final_checkpoint"
#router_path="/fsx/nuoyax/checkpoints/gemma2/router-dpo-sft-mix-key/router2B-weight3-allinstructversion-afterSFT-mergebenchinstruct/final_checkpoint"
router_path="/fsx/nuoyax/checkpoints/gemma2/router-dpo-sft-mix-key/router2B-weight3-combinetraining-allinstructversion-afterSFT-mergebenchinstruct/final_checkpoint"
#router_path="/fsx/nuoyax/checkpoints/gemma2/router-dpo-sft-mix-key/router2B-weight1-combinetraining-allinstructversion-afterSFT-mergebenchinstruct/final_checkpoint"
#router_path="/fsx/nuoyax/checkpoints/gemma2/router-dpo-sft-mix-key/router2B-weight1-allinstructversion-afterSFT-mergebenchinstruct/final_checkpoint"
sw_path="/fsx/nuoyax/checkpoints/HH/rm_2/AmberYifan/llama2-7b-sft-hh-arm-HH-epoch_1-beta_0.05-lr_5e-4-bs_32/score_weight.pt"

python run_llama3.py --n 3 --run_percent 200 --number 1 --chunk 0 --expname=$expname --config="example.config" --llm1=$llm1 --llm2=$llm2 --llm3=$llm3 \
    --rm_model=$rm_model --router_base_model=$router_base_model --out_file=$out_file --dataset=$dataset --collab=$collab \
    --base_model=$base_model --tokenizer_base_model=$tokenizer_base_model \
    --sw_path=$sw_path --router_path=$router_path --split="test_prefs"