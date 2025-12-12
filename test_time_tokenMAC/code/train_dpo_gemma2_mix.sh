#!/bin/bash
#SBATCH --job-name=myjob_s
#SBATCH --partition=learnai
#SBATCH --gres=gpu:4
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=24:00:00

source /home/nuoyax/anaconda3/bin/activate llama3
cd /home/nuoyax/token-level-MAC/test_time_tokenMAC/code
export HF_home=/fsx/nuoyax/hf_home
export TORCH_COMPILE_DISABLE=1
llm1="MergeBench/gemma-2-2b-it_math"

llm2="MergeBench/gemma-2-2b-it_coding"
#llm3="google/gemma-2-2b-it"
llm3="MergeBench/gemma-2-2b-it_instruction"
out_file="result/sft"
#out_file="run_outs_test/test"
dataset="dpo_sft_mix"
#dataset="Dahoas/full-hh-rlhf"
collab="router_weight"
expname="openhermes"

#base_model="argsearch/llama-7b-sft-float32"
#base_model="MergeBench/Llama-3.1-8B_instruction"
base_model="google/gemma-2-2b-it"
#base_model="unsloth/Llama-3.2-3B-Instruct"
router_base_model="/fsx/nuoyax/checkpoints/gemma2/router-sft-pb/router2B-weight3-allinstructversion-mergebenchgemma2binstruct/final_checkpoint"
#router_base_model="/fsx/nuoyax/checkpoints/gemma2/router-sft-pb/router2B-weight3-allinstructversion-mergebenchgemma2binstruct/final_checkpoint"
#router_base_model="/fsx/nuoyax/checkpoints/gemma2/router-sft-pb/router2B-weight3-allinstructversion/final_checkpoint"
tokenizer_base_model="google/gemma-2-2b-it"
#rm_model="/fsx/nuoyax/checkpoints/HH/arm/args-llama-sft-7b-arm-HH-epoch_1-beta_0.05-lr_5e-4-bs_32/final_checkpoint"
#rm_model="/fsx/nuoyax/checkpoints/Nectar/arm/llama2-arm-HH-epoch_3-beta_0.05-lr_5e-4-bs_32/checkpoint-1500"
#rm_model="argsearch/llama-7b-rm-float32"
#rm_model="YuanchengXu/AutoregressiveRM-tulu2-7b"

rm_model="Ray2333/reward-model-Mistral-7B-instruct-Unified-Feedback"
#router_path="/fsx/nuoyax/checkpoints/HH/router/ARGS-arm-HH-epoch_1-beta_0.05-lr_5e-4-bs_32/final_checkpoint"
#router_path="/fsx/nuoyax/checkpoints/HH/router_4_arm/ARGS-arm-HH-epoch_5-beta_0.05-lr_5e-4-bs_32/final_checkpoint"
#router_path="/fsx/nuoyax/checkpoints/ultrafeedback/router_sft_math/onlyscoreloss_linearlayer/ultrafeedback-sft-math-arm-mix-epoch_3-beta_0.05-lr_5e-4-bs_32/final_checkpoint"
#router_path="/fsx/nuoyax/checkpoints/ultrafeedback/router1b_sft_math/onlyscoreloss/ultrafeedback-sft-math-arm-mix-epoch_5-beta_0.05-lr_5e-4-bs_32/final_checkpoint"
#router_path="/fsx/nuoyax/checkpoints/mix/router1b_math_sft/onlyscoreloss/mixed-sft-math-arm-mix-epoch_5-beta_0.05-lr_5e-4-bs_32/final_checkpoint"
#router_path="/fsx/nuoyax/checkpoints/ultrafeedback/router1b_sft_original/onlyscoreloss/mixed-sft-math-arm-mix-epoch_5-beta_0.05-lr_5e-4-bs_32/final_checkpoint"
#router_path="/fsx/nuoyax/checkpoints/ultrafeedback/mix_original30b/onlyscoreloss/mixed-original30b-arm-mix-epoch_5-beta_0.05-lr_1e-3-bs_32/final_checkpoint"
#router_path="/fsx/nuoyax/checkpoints/ultrafeedback/mix_sft/onlyscoreloss/mixed-original30b-arm-mix-epoch_5-beta_0.05-lr_1e-3-bs_32/final_checkpoint"
router_path="/fsx/nuoyax/checkpoints/ultrafeedback/router-llama2-30b/onlyscoreloss/30b-arm-mix-epoch_5-beta_0.05-lr_1e-3-bs_32/final_checkpoint"
sw_path="/fsx/nuoyax/checkpoints/HH/rm_2/AmberYifan/llama2-7b-sft-hh-arm-HH-epoch_1-beta_0.05-lr_5e-4-bs_32/score_weight.pt"
#output_dir="/fsx/nuoyax/checkpoints/llama3/router-dpo-key-oh/mergebench-llama3.2-1B-Instruct_instruction-beta0.1_lr1e-5_line/"

#output_dir="/fsx/nuoyax/checkpoints/llama3/router-dpo-key-oh/router3B-metallama3.1-8B-afterSFT_sftlinear_DPOcombine_mergebench/"

output_dir="/fsx/nuoyax/checkpoints/gemma2/router-dpo-sft-mix-key/router2B-weight1-combinetraining-allinstructversion-afterSFT-mergebenchinstruct/"
#output_dir="/fsx/nuoyax/checkpoints/llama3/router-dpo-key-oh/test/"

if [ -d "${output_dir}" ]; then
    echo "Warning: Directory ${output_dir} already exists. Overwriting..."
    rm -rf "${output_dir}"
fi


mkdir -p "${output_dir}"
echo "Output dir: $output_dir"

python train_dpo_llama3_mix.py --length 512 --run_percent 200 --number 1 --chunk 0 --expname=$expname --config="example.config" --llm1=$llm1 --llm2=$llm2 --llm3=$llm3 \
    --rm_model=$rm_model --router_base_model=$router_base_model --out_file=$out_file --dataset=$dataset --collab=$collab \
    --base_model=$base_model --tokenizer_base_model=$tokenizer_base_model \
    --sw_path=$sw_path --router_path=$router_path --split="test_prefs" --output_path=$output_dir