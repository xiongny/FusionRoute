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
cd /home/nuoyax/FusionRoute/FusionRoute/code
export HF_home=/fsx/nuoyax/hf_home
export TORCH_COMPILE_DISABLE=1
llm1="MergeBench/gemma-2-2b-it_math"

llm2="MergeBench/gemma-2-2b-it_coding"
llm3="MergeBench/gemma-2-2b-it_instruction"
out_file="result/sft"
dataset="dpo_sft_mix"
collab="router_weight"
expname="openhermes"

base_model="google/gemma-2-2b-it"
router_base_model="/fsx/nuoyax/checkpoints/gemma2/router-sft-pb/router2B-weight3-allinstructversion-mergebenchgemma2binstruct/final_checkpoint"
#router_base_model="/fsx/nuoyax/checkpoints/gemma2/router-sft-pb/router2B-weight3-allinstructversion-mergebenchgemma2binstruct/final_checkpoint"
#router_base_model="/fsx/nuoyax/checkpoints/gemma2/router-sft-pb/router2B-weight3-allinstructversion/final_checkpoint"
tokenizer_base_model="google/gemma-2-2b-it"


rm_model="Ray2333/reward-model-Mistral-7B-instruct-Unified-Feedback"
router_path="/fsx/nuoyax/checkpoints/ultrafeedback/router-llama2-30b/onlyscoreloss/30b-arm-mix-epoch_5-beta_0.05-lr_1e-3-bs_32/final_checkpoint"
sw_path="/fsx/nuoyax/checkpoints/HH/rm_2/AmberYifan/llama2-7b-sft-hh-arm-HH-epoch_1-beta_0.05-lr_5e-4-bs_32/score_weight.pt"
output_dir="/fsx/nuoyax/checkpoints/gemma2/router-dpo-sft-mix-key/router2B-weight1-combinetraining-allinstructversion-afterSFT-mergebenchinstruct/"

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