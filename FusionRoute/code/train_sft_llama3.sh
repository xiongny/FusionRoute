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
# llm1="PKU-Alignment/beaver-7b-v3.0"
# llm2="meta-llama/Llama-2-7b-chat-hf"
# llm3="codellama/CodeLlama-7b-Instruct-hf"
# #llm4="EleutherAI/llemma_7b"
# llm4="meta-math/MetaMath-Llemma-7B"
llm1="MergeBench/Llama-3.1-8B-Instruct_math"
llm2="MergeBench/Llama-3.1-8B-Instruct_coding"
#llm3="MergeBench/Llama-3.1-8B_instruction"
#llm3="allenai/Llama-3.1-Tulu-3.1-8B"
#llm3="MergeBench/Llama-3.1-8B_instruction"
llm3="meta-llama/Llama-3.1-8B-Instruct"

out_file="result/sft"
#out_file="run_outs_test/test"
dataset="perfectblend"
#dataset="openhermes"
collab="router_weight"
expname="perfectblend"

#base_model="argsearch/llama-7b-sft-float32"
#base_model="MergeBench/Llama-3.1-8B_instruction"
base_model="meta-llama/Llama-3.1-8B-Instruct"
#router_base_model="/fsx/nuoyax/checkpoints/openhermes_format/dpo/llama3.2-1B-dpo-HH-epoch_1-beta_0.1-lr_1e-5-bs_32/final_checkpoint"
#router_base_model="/fsx/nuoyax/checkpoints/openhermes_format/dpo/llama3.2-3B-dpo-HH-epoch_1-beta_0.1-lr_1e-5-bs_32/final_checkpoint"
#router_base_model="/fsx/nuoyax/checkpoints/llama3/router-sft-key-pb-allenai/onlysft_fixed/final_checkpoint"
router_base_model="meta-llama/Llama-3.1-8B-Instruct"
#router_base_model="/fsx/nuoyax/models/Llama-3.1-8B-Instruct_merged_final/DARE_scaling_coef_0.4_p_0.9"
#router_base_model="allenai/Llama-3.1-Tulu-3.1-8B"
#router_base_model="/fsx/nuoyax/checkpoints/llama3/router-sft-key-pb-allenai/onlysftfinal_checkpoint"
#router_base_model="/fsx/nuoyax/checkpoints/openhermes/dpo/llama3-8b-dpo-HH-epoch_1-beta_0.1-lr_1e-5-bs_32/final_checkpoint"
#router_base_model="/fsx/nuoyax/checkpoints/llama3/router-sft-key-pb-baseinstruct/onlysft/final_checkpoint"
#router_base_model="MergeBench/Llama-3.1-8B_instruction"
#router_base_model="/fsx/nuoyax/checkpoints/llama3/openhermes_format/dpo/unsloth_llama-3.2-3B-Instruct-dpo-HH-epoch_1-beta_0.1-lr_5e-5-bs_32/final_checkpoint"
#router_base_model="/fsx/nuoyax/checkpoints/llama3/openhermes_format/dpo/unsloth-Llama-3.2-1B-Instruct_instruction-dpo-HH-epoch_1-beta_0.1-lr_5e-5-bs_32/final_checkpoint"
#router_base_model="meta-llama/Llama-3.1-8B-Instruct"
#router_base_model="MergeBench/Llama-3.2-3B-Instruct_instruction"
#router_base_model="unsloth/Llama-3.2-3B-Instruct"
#router_base_model="/fsx/nuoyax/checkpoints/llama3/router-dpo-key-oh/router3B-allinstructversion-metallama3.1-8B-afterSFT_sftlinear_DPOcombine_mergebench/final_checkpoint"

#router_base_model="/fsx/nuoyax/checkpoints/llama3/openhermes_format/dpo/mergebench-llama3.2-3B-dpo-HH-epoch_1-beta_0.1-lr_5e-5-bs_32/final_checkpoint"
#router_base_model="meta-llama/Llama-2-7b-chat-hf"
#tokenizer_base_model="MergeBench/Llama-3.1-8B_instruction"
tokenizer_base_model="meta-llama/Llama-3.1-8B-Instruct"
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
#output_dir="/fsx/nuoyax/checkpoints/llama3/router-dpo-key-oh/router3B_sftlinear_mergebench-allinstruct/"
output_dir="/fsx/nuoyax/checkpoints/llama3/router-sft-pb/router8B-weight3-test-lrcosine-allinstructversion-metallama3.1-8B/"
#output_dir="/fsx/nuoyax/checkpoints/llama3/test/"
if [ -d "${output_dir}" ]; then
    echo "Warning: Directory ${output_dir} already exists. Overwriting..."
    rm -rf "${output_dir}"
fi


mkdir -p "${output_dir}"
echo "Output dir: $output_dir"

python train_sft_llama3_new.py --need_lora 1 --run_percent 200 --number 1 --chunk 0 --expname=$expname --config="example.config" --llm1=$llm1 --llm2=$llm2 --llm3=$llm3 \
    --rm_model=$rm_model --router_base_model=$router_base_model --out_file=$out_file --dataset=$dataset --collab=$collab \
    --base_model=$base_model --tokenizer_base_model=$tokenizer_base_model \
    --sw_path=$sw_path --router_path=$router_path --split="test_prefs" --output_path=$output_dir