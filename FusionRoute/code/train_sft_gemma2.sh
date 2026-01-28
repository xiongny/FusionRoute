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
llm1="MergeBench/gemma-2-2b-it_math"

llm2="MergeBench/gemma-2-2b-it_coding"
llm3="MergeBench/gemma-2-2b-it_instruction"
out_file="result/sft"
dataset="perfectblend"
#dataset="openhermes"
collab="router_weight"
expname="perfectblend"

#
base_model="MergeBench/gemma-2-2b-it_instruction"
router_base_model="MergeBench/gemma-2-2b-it_instruction"
tokenizer_base_model="MergeBench/gemma-2-2b-it_instruction"

rm_model="Ray2333/reward-model-Mistral-7B-instruct-Unified-Feedback"
router_path=""
sw_path="/fsx/nuoyax/checkpoints/HH/rm_2/AmberYifan/llama2-7b-sft-hh-arm-HH-epoch_1-beta_0.05-lr_5e-4-bs_32/score_weight.pt"
#output_dir="/fsx/nuoyax/checkpoints/llama3/router-dpo-key-oh/router3B_sftlinear_mergebench-allinstruct/"
output_dir="/fsx/nuoyax/checkpoints/gemma2/router-sft-pb/router2B-weight3-allinstructversion-mergebenchgemma2binstruct/"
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