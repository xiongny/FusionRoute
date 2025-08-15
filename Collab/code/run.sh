#!/bin/bash
#SBATCH --job-name=myjob_s
#SBATCH --partition=learnai
#SBATCH --account=all
#SBATCH --gres=gpu:3
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=24:00:00

source /home/nuoyax/anaconda3/bin/activate tq
cd /home/nuoyax/token-level-MAC/Collab/code
export HF_home=/fsx/nuoyax/hf_home
# llm1="PKU-Alignment/beaver-7b-v3.0"
# llm2="meta-llama/Llama-2-7b-chat-hf"
# llm3="codellama/CodeLlama-7b-Instruct-hf"
# #llm4="EleutherAI/llemma_7b"
# llm4="meta-math/MetaMath-Llemma-7B"
llm1="/fsx/nuoyax/checkpoints/MIX/harmless/dpo/harmless-dpo-harmless-epoch_3-beta_0.1-lr_5e-4-bs_32/final_checkpoint"
#llm1="/fsx/nuoyax/checkpoints/ultrafeedback/dpo/llama2-7b-dpo-HH-epoch_3-beta_0.1-lr_5e-4-bs_32/final_checkpoint"
llm2="/fsx/nuoyax/checkpoints/MIX/code/sft/code-sft-code-epoch_5-beta_0.1-lr_5e-4-bs_32/final_checkpoint"
llm3="/fsx/nuoyax/checkpoints/helpful/dpo/helpful-dpo-HH-epoch_3-beta_0.1-lr_5e-4-bs_32/final_checkpoint"
llm4="/fsx/nuoyax/checkpoints/MIX/math/dpo/math-dpo-math-epoch_5-beta_0.1-lr_5e-4-bs_32/final_checkpoint"

out_file="mix/router1b_sft_end2end"
#out_file="run_outs_test/test"
dataset="ultrafeedback"
#dataset="Dahoas/full-hh-rlhf"
collab="router"
expname="ultrafeedback"

#base_model="argsearch/llama-7b-sft-float32"
base_model="meta-llama/Llama-2-7b-chat-hf"
router_base_model="TinyLlama/TinyLlama-1.1B-Chat-v1.0"
#router_base_model="meta-llama/Llama-2-7b-chat-hf"
tokenizer_base_model="meta-llama/Llama-2-7b-chat-hf"
#rm_model="/fsx/nuoyax/checkpoints/HH/arm/args-llama-sft-7b-arm-HH-epoch_1-beta_0.05-lr_5e-4-bs_32/final_checkpoint"
#rm_model="/fsx/nuoyax/checkpoints/Nectar/arm/llama2-arm-HH-epoch_3-beta_0.05-lr_5e-4-bs_32/checkpoint-1500"
#rm_model="argsearch/llama-7b-rm-float32"
#rm_model="YuanchengXu/AutoregressiveRM-tulu2-7b"
rm_model="miulab/llama2-7b-ultrafeedback-rm"
#rm_model="Ray2333/reward-model-Mistral-7B-instruct-Unified-Feedback"
#router_path="/fsx/nuoyax/checkpoints/HH/router/ARGS-arm-HH-epoch_1-beta_0.05-lr_5e-4-bs_32/final_checkpoint"
#router_path="/fsx/nuoyax/checkpoints/HH/router_4_arm/ARGS-arm-HH-epoch_5-beta_0.05-lr_5e-4-bs_32/final_checkpoint"
#router_path="/fsx/nuoyax/checkpoints/ultrafeedback/router_sft_math/onlyscoreloss_linearlayer/ultrafeedback-sft-math-arm-mix-epoch_3-beta_0.05-lr_5e-4-bs_32/final_checkpoint"
#router_path="/fsx/nuoyax/checkpoints/ultrafeedback/router1b_sft_math/onlyscoreloss/ultrafeedback-sft-math-arm-mix-epoch_5-beta_0.05-lr_5e-4-bs_32/final_checkpoint"
#router_path="/fsx/nuoyax/checkpoints/mix/router1b_math_sft/onlyscoreloss/mixed-sft-math-arm-mix-epoch_5-beta_0.05-lr_5e-4-bs_32/final_checkpoint"
#router_path="/fsx/nuoyax/checkpoints/ultrafeedback/router1b_sft_original/onlyscoreloss/mixed-sft-math-arm-mix-epoch_5-beta_0.05-lr_5e-4-bs_32/final_checkpoint"
#router_path="/fsx/nuoyax/checkpoints/ultrafeedback/mix_original30b/onlyscoreloss/mixed-original30b-arm-mix-epoch_5-beta_0.05-lr_1e-3-bs_32/final_checkpoint"
#router_path="/fsx/nuoyax/checkpoints/ultrafeedback/mix_sft/onlyscoreloss/mixed-original30b-arm-mix-epoch_5-beta_0.05-lr_1e-3-bs_32/final_checkpoint"
#router_path="/fsx/nuoyax/checkpoints/ultrafeedback/router-llama2-30b/onlyscoreloss/30b-arm-mix-epoch_5-beta_0.05-lr_1e-3-bs_32/final_checkpoint"
router_path="/fsx/nuoyax/checkpoints/ultrafeedback/router-directlysft/final_checkpoint"
sw_path="/fsx/nuoyax/checkpoints/HH/rm_2/AmberYifan/llama2-7b-sft-hh-arm-HH-epoch_1-beta_0.05-lr_5e-4-bs_32/score_weight.pt"

python collect_model_outs.py --run_percent 25 --number 1 --chunk 0 --expname=$expname --config="example.config" --llm1=$llm1 --llm2=$llm2 --llm3=$llm3 --llm4=$llm4 \
    --rm_model=$rm_model --router_base_model=$router_base_model --out_file=$out_file --dataset=$dataset --collab=$collab \
    --base_model=$base_model --tokenizer_base_model=$tokenizer_base_model \
    --sw_path=$sw_path --router_path=$router_path --split="test_prefs"