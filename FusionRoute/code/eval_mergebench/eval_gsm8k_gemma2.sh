#!/bin/bash
#SBATCH --job-name=myjob_s
#SBATCH --gres=gpu:4
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=24:00:00

export TORCH_COMPILE_DISABLE=1

source /home/nuoyax/anaconda3/bin/activate llama3
cd /home/nuoyax/token-level-MAC/Collab/code
export HF_home=/fsx/nuoyax/hf_home
llm1="MergeBench/gemma-2-2b-it_math"

llm2="MergeBench/gemma-2-2b-it_coding"
llm3="MergeBench/gemma-2-2b-it_instruction"
#llm3="google/gemma-2-2b-it"
#out_file="result/base/routercombine_llama_pb2_test"
#out_file="result/mergebench/sft_dpo/allnoninstructversion-metallama3.1-8B/router8B_math"
out_file="result/mergebench_gemma2/mergebench-instruct/sft_dpo/onlymodel_math500"
#out_file="result/mergebench/sft/router8B-noninstruct-metallama3.1-8B-full/routercombine_gsm8k"
#out_file="result/mergebench/sft/router-8B-mix-afterTIES/routercombine_gsm8k"
#out_file="result/dpo/routercombine_allinstruct_dpolinear_combineDPO_3.23B_oh.jsonl"
#out_file="result/dpo/routercombine_mergebench_oh_router3.23B_sftlinear_oh"
#out_file="run_outs_test/test"
#dataset="openhermes"
dataset="MATH500"
#dataset="Dahoas/full-hh-rlhf"
collab="router"
#expname="router_combine"
expname="only_model"
#base_model="argsearch/llama-7b-sft-float32"
base_model="google/gemma-2-2b-it"
router_base_model="google/gemma-2-2b-it"
tokenizer_base_model="google/gemma-2-2b-it"


#rm_model="Ray2333/reward-model-Mistral-7B-instruct-Unified-Feedback"
rm_model="weqweasdas/RM-Gemma-2B"
#router_path="/fsx/nuoyax/checkpoints/gemma2/router-sft-pb/router2B-weight3-allinstructversion/final_checkpoint"
#router_path="/fsx/nuoyax/checkpoints/gemma2/router-dpo-sft-mix-key/router2B-weight1-allinstructversion-afterSFT/final_checkpoint"
router_path="/fsx/nuoyax/checkpoints/gemma2/router-sft-pb/router2B-weight3-allinstructversion-mergebenchgemma2binstruct/final_checkpoint"
#router_path="/fsx/nuoyax/checkpoints/gemma2/router-dpo-sft-mix-key/router2B-weight1-allinstructversion-afterSFT-mergebenchinstruct/final_checkpoint"
#router_path="/fsx/nuoyax/checkpoints/gemma2/router-dpo-sft-mix-key/router2B-weight1-combinetraining-allinstructversion-afterSFT-mergebenchinstruct/final_checkpoint"
sw_path="/fsx/nuoyax/checkpoints/HH/rm_2/AmberYifan/llama2-7b-sft-hh-arm-HH-epoch_1-beta_0.05-lr_5e-4-bs_32/score_weight.pt"

python eval_mergebench/eval_gsm8k.py --n 3 --run_percent 200 --number 1 --chunk 0 --expname=$expname --config="example.config" --llm1=$llm1 --llm2=$llm2 --llm3=$llm3 \
    --rm_model=$rm_model --router_base_model=$router_base_model --out_file=$out_file --dataset=$dataset --collab=$collab \
    --base_model=$base_model --tokenizer_base_model=$tokenizer_base_model \
    --sw_path=$sw_path --router_path=$router_path --split="test_prefs"