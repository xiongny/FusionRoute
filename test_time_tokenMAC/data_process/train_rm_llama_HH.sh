#!/bin/bash
#SBATCH --job-name=rew
#SBATCH --gres=gpu:4
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=12:00:00
export TRANSFORMERS_CACHE=/fsx/nuoyax/hf_home
source /home/nuoyax/anaconda3/bin/activate genarm

cuda=0,1,2,3
algorithm=arm # arm or dpo
epoch=1
beta=0.05 # for DPO, use beta=0.1
learning_rate=5e-4
bs=32 # Total batch size, which is $per_device_train_batch_size * $gradient_accumulation_steps * $num_GPU
per_device_train_batch_size=2 # Adjust according to your GPU memory

model_name_or_path="AmberYifan/llama2-7b-sft-ultrachat-hhrlhf" # sft model in the args paper
model_name_script=AmberYifan/llama2-7b-sft-hh # only used for saving the model
tokenizer_path="meta-llama/Llama-2-7b-chat-hf"


###### the following is automatically set
num_GPU=$(echo $cuda | awk -F, '{print NF}')
gradient_accumulation_steps=$(($bs/$num_GPU/$per_device_train_batch_size))
exp_name=$model_name_script-$algorithm-HH-epoch_$epoch-beta_$beta-lr_$learning_rate-bs_$bs

output_dir=/fsx/nuoyax/checkpoints/HH/rm_2/$exp_name
if [ -d "${output_dir}" ]; then
    echo "Warning: Directory ${output_dir} already exists. Overwriting..."
    rm -rf "${output_dir}"
fi

# 创建目录（可选，如果下面程序会自动创建可省略）
mkdir -p "${output_dir}"
echo "Output dir: $output_dir"

accelerate launch --gpu_ids $cuda --main_process_port 29500 train_rm_llama.py --preference_dataset="HH_RLHF" \
    --algorithm=$algorithm --model_name_or_path=$model_name_or_path --tokenizer_path=$tokenizer_path \
    --beta=$beta --learning_rate=$learning_rate --num_train_epochs=$epoch \
    --output_dir=$output_dir --run_name=$exp_name \
    --per_device_train_batch_size=$per_device_train_batch_size --gradient_accumulation_steps=$gradient_accumulation_steps --per_device_eval_batch_size=4 \
    --logging_steps=10 --evaluation_strategy="steps" --eval_steps=50 --save_strategy="steps" --save_steps=500 \
    --lr_scheduler_type="cosine" --warmup_steps=100 --weight_decay=0.05 --gradient_checkpointing=True --bf16=True \
    --max_prompt_length=512 --max_length=1024 --report_to="wandb" --remove_unused_columns=False 

echo "Finished training $output_dir"
