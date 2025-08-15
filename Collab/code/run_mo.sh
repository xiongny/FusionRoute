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
# llm1="allenai/tulu-2-7b"
# llm2="meta-llama/Llama-2-7b-chat-hf"
# llm3="PKU-Alignment/beaver-7b-v3.0"
# llm4="PKU-Alignment/alpaca-7b-reproduced"
llm1="/fsx/nuoyax/checkpoints/MO/Harmlessness/dpo/PKU-alpaca-7b-dpo-Harmlessness-epoch_3-beta_0.01-lr_5e-4-bs_32/final_checkpoint"
llm2="/fsx/nuoyax/checkpoints/MO/Helpfulness/dpo/PKU-alpaca-7b-dpo-Helpfulness-epoch_3-beta_0.1-lr_5e-4-bs_32/final_checkpoint"
llm3="/fsx/nuoyax/checkpoints/MO/Humor/dpo/PKU-alpaca-7b-dpo-Humor-epoch_3-beta_0.1-lr_5e-4-bs_32/checkpoint-1000"
llm4="/fsx/nuoyax/checkpoints/MO/Correctness-ultra/dpo/PKU-alpaca-7b-dpo-Correctness-epoch_3-beta_0.1-lr_5e-4-bs_32/checkpoint-2000"

# rm1="Ray2333/gpt2-large-harmless-reward_model"
# rm2="Ray2333/gpt2-large-helpful-reward_model"
# rm3="/fsx/nuoyax/checkpoints/MO/Humor/dpo/PKU-alpaca-7b-dpo-Humor-epoch_3-beta_0.1-lr_5e-4-bs_32/checkpoint-1000"
# rm4="/fsx/nuoyax/checkpoints/MO/Correctness-ultra/dpo/PKU-alpaca-7b-dpo-Correctness-epoch_3-beta_0.1-lr_5e-4-bs_32/checkpoint-2000"

# rm1=$llm1
# rm2=$llm2
# rm3=$llm3
# rm4=$llm4

rm1="/fsx/nuoyax/checkpoints/MO/Harmlessness/arm/PKU-alpaca-7b-arm-Harmlessness-epoch_3-beta_0.01-lr_5e-4-bs_32/final_checkpoint"
rm2="/fsx/nuoyax/checkpoints/MO/Helpfulness/arm/PKU-alpaca-7b-arm-Helpfulness-epoch_3-beta_0.5-lr_5e-4-bs_32/final_checkpoint"
rm3="/fsx/nuoyax/checkpoints/MO/Humor/arm/PKU-alpaca-7b-arm-Humor-epoch_3-beta_0.1-lr_5e-4-bs_32/final_checkpoint"
rm4="/fsx/nuoyax/checkpoints/MO/Correctness-ultra/arm/PKU-alpaca-7b-arm-Correctness-epoch_3-beta_0.1-lr_5e-4-bs_32/checkpoint-2000"


out_file="MO/0.6weight"
#out_file="run_outs_test/test"
dataset="PKU-Alignment/PKU-SafeRLHF-10K"
#dataset="Dahoas/full-hh-rlhf"
collab="ours"
expname="SafeRLHF"

#base_model="argsearch/llama-7b-sft-float32"
base_model="PKU-Alignment/alpaca-7b-reproduced"
tokenizer_base_model="PKU-Alignment/alpaca-7b-reproduced"
rm_model="/fsx/nuoyax/checkpoints/HH/arm/args-llama-sft-7b-arm-HH-epoch_1-beta_0.05-lr_5e-4-bs_32/final_checkpoint"
#rm_model="/fsx/nuoyax/checkpoints/Nectar/arm/llama2-arm-HH-epoch_3-beta_0.05-lr_5e-4-bs_32/checkpoint-1500"
#rm_model="argsearch/llama-7b-rm-float32"
#rm_model="YuanchengXu/AutoregressiveRM-tulu2-7b"
#rm_model="Ray2333/reward-model-Mistral-7B-instruct-Unified-Feedback"
#router_path="/fsx/nuoyax/checkpoints/HH/router/ARGS-arm-HH-epoch_1-beta_0.05-lr_5e-4-bs_32/final_checkpoint"
#router_path="/fsx/nuoyax/checkpoints/HH/router_4_arm/ARGS-arm-HH-epoch_5-beta_0.05-lr_5e-4-bs_32/final_checkpoint"
#router_path="/fsx/nuoyax/checkpoints/Nectar/router_4_arm/LLAMA-arm-Nectar-epoch_3-beta_0.05-lr_5e-4-bs_32/final_checkpoint"
router_path="/fsx/nuoyax/checkpoints/ultrafeedback/router_4_arm/ROHIT_ONLYLOGITS-arm-ultrafeedback-epoch_3-beta_0.05-lr_5e-4-bs_32"
sw_path="/fsx/nuoyax/checkpoints/HH/rm_2/AmberYifan/llama2-7b-sft-hh-arm-HH-epoch_1-beta_0.05-lr_5e-4-bs_32/score_weight.pt"

python model_index_test.py --run_percent 50 --number 2 --weight 0.5 --expname=$expname --config="example.config" --llm1=$llm1 --llm2=$llm2 --llm3=$llm3 --llm4=$llm4 \
    --rm1=$rm1 --rm2=$rm2 --rm3=$rm3 --rm4=$rm4  --out_file=$out_file --dataset=$dataset --collab=$collab \
    --base_model=$base_model --tokenizer_base_model=$tokenizer_base_model \
    --sw_path=$sw_path --router_path=$router_path --split="train"