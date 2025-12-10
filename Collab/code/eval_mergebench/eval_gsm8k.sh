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
cd /home/nuoyax/token-level-MAC/Collab/code
export HF_home=/fsx/nuoyax/hf_home
# llm1="PKU-Alignment/beaver-7b-v3.0"
# llm2="meta-llama/Llama-2-7b-chat-hf"
# llm3="codellama/CodeLlama-7b-Instruct-hf"
# #llm4="EleutherAI/llemma_7b"
# llm4="meta-math/MetaMath-Llemma-7B"
#llm1="/fsx/nuoyax/checkpoints/llama3/router-sft-key-pb-allenai/onlysft_fixed/final_checkpoint"
#llm1="MergeBench/Llama-3.1-8B_math"
llm1="MergeBench/Llama-3.1-8B-Instruct_math"
#llm1="/fsx/nuoyax/checkpoints/perfectblend/sft/llama3-8b-sft-HH-epoch_1-beta_0.1-lr_1e-5-bs_32/final_checkpoint"
#llm2="MergeBench/Llama-3.1-8B_coding"
llm2="MergeBench/Llama-3.1-8B-Instruct_coding"
#llm3="MergeBench/Llama-3.1-8B-Instruct_instruction"
#llm3="allenai/Llama-3.1-Tulu-3.1-8B"
llm3="meta-llama/Llama-3.1-8B-Instruct"
#llm3="akjindal53244/Llama-3.1-Storm-8B"
#llm3="MergeBench/Llama-3.1-8B_instruction"
#llm3="MergeBench/Llama-3.1-8B-Instruct_instruction"
#out_file="result/base/routercombine_llama_pb2_test"
#out_file="result/mergebench/sft_dpo/allnoninstructversion-metallama3.1-8B/router8B_math"
out_file="result/mergebench/sft_dpo/router-8B-mix/onlymodel_gsm8k"
#out_file="result/mergebench/sft/router8B-noninstruct-metallama3.1-8B-full/routercombine_gsm8k"
#out_file="result/mergebench/sft/router-8B-mix-afterTIES/routercombine_gsm8k"
#out_file="result/dpo/routercombine_allinstruct_dpolinear_combineDPO_3.23B_oh.jsonl"
#out_file="result/dpo/routercombine_mergebench_oh_router3.23B_sftlinear_oh"
#out_file="run_outs_test/test"
#dataset="openhermes"
dataset="gsm8k"
#dataset="Dahoas/full-hh-rlhf"
collab="router"
#expname="router_combine"
expname="only_model"
#base_model="argsearch/llama-7b-sft-float32"
base_model="meta-llama/Llama-3.1-8B-Instruct"
router_base_model="meta-llama/Llama-3.1-8B-Instruct"
#router_base_model="TinyLlama/TinyLlama-1.1B-Chat-v1.0"
#router_base_model="meta-llama/Llama-2-7b-chat-hf"
tokenizer_base_model="meta-llama/Llama-3.1-8B-Instruct"
#rm_model="/fsx/nuoyax/checkpoints/HH/arm/args-llama-sft-7b-arm-HH-epoch_1-beta_0.05-lr_5e-4-bs_32/final_checkpoint"
#rm_model="/fsx/nuoyax/checkpoints/Nectar/arm/llama2-arm-HH-epoch_3-beta_0.05-lr_5e-4-bs_32/checkpoint-1500"
#rm_model="argsearch/llama-7b-rm-float32"
#rm_model="YuanchengXu/AutoregressiveRM-tulu2-7b"

rm_model="Ray2333/reward-model-Mistral-7B-instruct-Unified-Feedback"
#rm_model="Skywork/Skywork-Reward-V2-Llama-3.1-8B"

#router_path="/fsx/nuoyax/checkpoints/llama3/router-sft-key-pb-baseinstruct/final_checkpoint"
#router_path="/fsx/nuoyax/checkpoints/llama3/router-sft-key-pb-baseinstruct/twostage_onlylinear/final_checkpoint"
#router_path="/fsx/nuoyax/checkpoints/llama3/router-sft-key-pb-allenai/twostage_onlylinear/final_checkpoint"
#router_path="/fsx/nuoyax/checkpoints/llama3/router-dpo-key-pb-allenai/twostage_onlylinear/final_checkpoint"
#router_path="/fsx/nuoyax/checkpoints/llama3/router-dpo-key-pb-baseinstruct/twostage_onlylinear/final_checkpoint"
#router_path="/fsx/nuoyax/checkpoints/llama3/router-sft-key-pb-allenai/router_fixed/final_checkpoint"
#router_path="/fsx/nuoyax/checkpoints/llama3/router-sft-key-pb-allenai/combinetraining/final_checkpoint"
#router_path="/fsx/nuoyax/checkpoints/llama3/router-sft-key-pb-allenai/dpo3B_onlylinear/final_checkpoint"
#router_path="/fsx/nuoyax/checkpoints/llama3/router-sft-key-pb-baseinstruct/router_fixed/final_checkpoint"
#router_path="/fsx/nuoyax/checkpoints/llama3/router-sft-key-pb-baseinstruct/combinetraining/final_checkpoint"
#router_path="/fsx/nuoyax/checkpoints/llama3/router-sft-key-pb-allenai/dpo1B_onlylinear/checkpoint-12500"
#router_path="/fsx/nuoyax/checkpoints/llama3/router-sft-key-pb-allenai/twostage/final_checkpoint"
#router_path="/fsx/nuoyax/checkpoints/llama3/router-sft-key-pb-baseinstruct/router_new_basemergebench/final_checkpoint"
#router_path="/fsx/nuoyax/checkpoints/llama3/router-sft-key-pb-llama/router_new_basellama/final_checkpoint"
######router_path="/fsx/nuoyax/checkpoints/llama3/router-sft-key-pb-llama/router_basellama/final_checkpoint"
#router_path="/fsx/nuoyax/checkpoints/llama3/router-sft-key-pb-instruct/router_baseinstruct/final_checkpoint"
#router_path="/fsx/nuoyax/checkpoints/llama3/router-dpo-key-oh/mergebench-llama3.2-3B-Instruct_instruction-beta0.01_lr1e-5/final_checkpoint"
#router_path="/fsx/nuoyax/checkpoints/llama3/router-dpo-key-oh/mergebench-llama3.2-1B-Instruct_instruction-beta0.01_lr1e-5-linear/checkpoint-625"
#router_path="/fsx/nuoyax/checkpoints/llama3/router-dpo-key-oh/router_sftlinear/checkpoint-2500"
#router_path="/fsx/nuoyax/checkpoints/llama3/router-dpo-key-oh/mergebench-llama3.2-3B-Instruct_instruction-beta0.01_lr1e-5/final_checkpoint"
#router_path="/fsx/nuoyax/checkpoints/llama3/router-sft-key-pb-baseinstruct/dpo3B-onlylinear/final_checkpoint"
#router_path="/fsx/nuoyax/checkpoints/llama3/router-dpo-key-oh/router3B_sftlinear_mergebench/final_checkpoint"
#router_path="/fsx/nuoyax/checkpoints/llama3/router-dpo-key-oh/router3B_sftlinear_mergebench-allinstruct/final_checkpoint"
#router_path="/fsx/nuoyax/checkpoints/llama3/router-dpo-key-oh/router3B_sftlinear_dpocombine_mergebench-allinstructfinal_checkpoint" ### This is DPO+SFT linear combine
#router_path="/fsx/nuoyax/checkpoints/llama3/router-dpo-key-oh/router3B_dpolinear_dpocombine_mergebench-allinstructfinal_checkpoint" ### This is DPO+DPO linear combine
#router_path="/fsx/nuoyax/checkpoints/llama3/router-dpo-key-oh/router3B_dpolinear_mergebench-allinstruct/final_checkpoint"
#router_path="/fsx/nuoyax/checkpoints/llama3/router-dpo-key-oh/router3B_sftlinear_ARMcombine_mergebench-allinstruct/final_checkpoint" ### This is ARM + SFT linear combine

#router_path="/fsx/nuoyax/checkpoints/llama3/router-dpo-key-oh/router3B-allinstructversion-metallama3.1-8B-afterSFT_sftlinear_DPOcombine_mergebench/final_checkpoint"
#router_path="/fsx/nuoyax/checkpoints/llama3/router-dpo-key-oh/router3B-allinstructversion-mergebenchllama3.1-8B-afterSFT_sftlinear_DPOcombine_mergebench/final_checkpoint"
#router_path="/fsx/nuoyax/checkpoints/llama3/router-dpo-key-oh/router3B-unsloth-allinstructversion-metallama3.1-8B-afterSFT_sftlinear_DPOcombine_mergebench/final_checkpoint"
#router_path="/fsx/nuoyax/checkpoints/llama3/router-dpo-key-oh/router8B-allinstructversion-metallama3.1-8B-afterSFT_sftlinear_DPOcombine_mergebench/final_checkpoint"
#router_path="/fsx/nuoyax/checkpoints/llama3/router-dpo-key-oh/router8B-metallama3.1-8B-afterSFT_sftlinear_DPOcombine_mergebench/final_checkpoint"

#router_path="/fsx/nuoyax/checkpoints/llama3/router-dpo-sft-mix-key/router8B-allinstructversion-metallama3.1-8B-afterSFT-mergebench/final_checkpoint"
#router_path="/fsx/nuoyax/checkpoints/llama3/router-sft-pb/router3B-unsloth-allinstructversion-metallama3.1-8B/final_checkpoint"
#router_path="/fsx/nuoyax/checkpoints/llama3/router-sft-pb/router8B-allinstructversion-metallama3.1-8B/final_checkpoint"
#router_path="/fsx/nuoyax/checkpoints/llama3/router-dpo-sft-mix-key/router8B-allinstructversion-metallama3.1-8B-afterTIES-mergebench/final_checkpoint"

#router_path="/fsx/nuoyax/checkpoints/llama3/router-sft-pb/router8B-afterDARE-allinstructversion-metallama3.1-8B/final_checkpoint"
#router_path="/fsx/nuoyax/checkpoints/llama3/router-sft-pb/router8B-full-allinstructversion-metallama3.1-8B/final_checkpoint"
#router_path="/fsx/nuoyax/checkpoints/llama3/router-sft-pb/router8B-full-noninstructversion-metallama3.1-8B/final_checkpoint"
#router_path="/fsx/nuoyax/checkpoints/llama3/router-dpo-sft-mix-key/router8B-full-allinstructversion-metallama3.1-8B-afterSFT-mergebench/final_checkpoint"
#router_path="/fsx/nuoyax/checkpoints/llama3/router-sft-pb/router8B-full-weight1-combine-allinstructversion-metallama3.1-8B/final_checkpoint"
#router_path="/fsx/nuoyax/checkpoints/llama3/router-sft-pb/router8B-full-weight1-allinstructversion-metallama3.1-8B/final_checkpoint"
#router_path="/fsx/nuoyax/checkpoints/llama3/router-sft-pb/router8B-weight3-onlycombine-allinstructversion-metallama3.1-8B/final_checkpoint"
#router_path="/fsx/nuoyax/checkpoints/llama3/router-sft-pb/router8B-weight3-test-allinstructversion-metallama3.1-8B/final_checkpoint"
#router_path="/fsx/nuoyax/checkpoints/llama3/router-sft-pb/router8B-weight3-onlycombine_lrcosine-allinstructversion-metallama3.1-8B/final_checkpoint"
#router_path="/fsx/nuoyax/checkpoints/llama3/router-dpo-sft-mix-key/router8B-allinstructversion-combinetraining-metallama3.1-8B-afterSFT-mergebench/final_checkpoint"
router_path="/fsx/nuoyax/checkpoints/llama3/router-dpo-sft-mix-key/router8B-allinstructversion-weight3-combinetraining-metallama3.1-8B-afterSFT-mergebench/final_checkpoint"
sw_path="/fsx/nuoyax/checkpoints/HH/rm_2/AmberYifan/llama2-7b-sft-hh-arm-HH-epoch_1-beta_0.05-lr_5e-4-bs_32/score_weight.pt"

python eval_mergebench/eval_gsm8k.py --n 3 --run_percent 200 --number 1 --chunk 0 --expname=$expname --config="example.config" --llm1=$llm1 --llm2=$llm2 --llm3=$llm3 \
    --rm_model=$rm_model --router_base_model=$router_base_model --out_file=$out_file --dataset=$dataset --collab=$collab \
    --base_model=$base_model --tokenizer_base_model=$tokenizer_base_model \
    --sw_path=$sw_path --router_path=$router_path --split="test_prefs"