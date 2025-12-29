#!/bin/bash
#SBATCH --job-name=myjob_s
#SBATCH --partition=learnai
#SBATCH --account=all
#SBATCH --gres=gpu:4
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=24:00:00

export TRANSFORMERS_CACHE=/fsx/nuoyax/hf_home
source /home/nuoyax/anaconda3/bin/activate genarm

cuda=0,1,2,3
algorithm=arm # arm or dpo
epoch=5
beta=0.05 # for DPO, use beta=0.1
learning_rate=1e-3
bs=32 # Total batch size, which is $per_device_train_batch_size * $gradient_accumulation_steps * $num_GPU
per_device_train_batch_size=4 # Adjust according to your GPU memory

base_model="TinyLlama/TinyLlama-1.1B-Chat-v1.0"
#base_model="meta-llama/Llama-2-7b-chat-hf"
#base_model="argsearch/llama-7b-sft-float32"
#base_model="YuanchengXu/AutoregressiveRM-tulu2-7b"
model_name_or_path="/fsx/nuoyax/checkpoints/HH/arm/args-llama-sft-7b-arm-HH-epoch_1-beta_0.05-lr_5e-4-bs_32/final_checkpoint" # sft model in the args paper
#model_name_or_path="argsearch/llama-7b-rm-float32"
model_name_script=30b # only used for saving the model
tokenizer_path="meta-llama/Llama-2-7b-chat-hf"
dataset_name="/fsx/nuoyax/dataset/mix-llama30b-label"
#dataset_name="/fsx/nuoyax/dataset/HH_scored_allenai_llama27b_beaver_alpaca_ARGS"

###### the following is automatically set
num_GPU=$(echo $cuda | awk -F, '{print NF}')
gradient_accumulation_steps=$(($bs/$num_GPU/$per_device_train_batch_size))
exp_name=$model_name_script-$algorithm-mix-epoch_$epoch-beta_$beta-lr_$learning_rate-bs_$bs

output_dir=/fsx/nuoyax/checkpoints/mix/router-llama2-30b/onlyscoreloss/$exp_name
if [ -d "${output_dir}" ]; then
    echo "Warning: Directory ${output_dir} already exists. Overwriting..."
    rm -rf "${output_dir}"
fi


mkdir -p "${output_dir}"
echo "Output dir: $output_dir"

accelerate launch --gpu_ids $cuda --main_process_port 29504 train_router_llama.py --preference_dataset="HH_RLHF" \
    --algorithm=$algorithm --model_name_or_path=$model_name_or_path --tokenizer_path=$tokenizer_path --dataset_name=$dataset_name --base_model=$base_model \
    --learning_rate=$learning_rate --num_train_epochs=$epoch \
    --output_dir=$output_dir --run_name=$exp_name \
    --per_device_train_batch_size=$per_device_train_batch_size --gradient_accumulation_steps=$gradient_accumulation_steps --per_device_eval_batch_size=4 \
    --logging_steps=10 --evaluation_strategy="steps" --eval_steps=50 --save_strategy="steps" --save_steps=1000 \
    --lr_scheduler_type="cosine" --warmup_steps=100 --weight_decay=0.05 --gradient_checkpointing=False --bf16=True \
    --remove_unused_columns=False

echo "Finished training $output_dir"
