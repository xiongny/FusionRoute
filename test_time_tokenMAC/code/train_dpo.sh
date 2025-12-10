#!/bin/bash
#SBATCH --job-name=tr_rew
#SBATCH --gres=gpu:4
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=12:00:00

source /home/nuoyax/anaconda3/bin/activate llama3
cd /home/nuoyax/token-level-MAC/Collab/code
export TRANSFORMERS_CACHE=/fsx/nuoyax/hf_home
export TORCH_COMPILE_DISABLE=1

cuda=0,1,2,3
version=sft-gemma2
algorithm=sft # arm or dpo
epoch=1
beta=0.1 # for DPO, use beta=0.1
learning_rate=1e-5
bs=32 # Total batch size, which is $per_device_train_batch_size * $gradient_accumulation_steps * $num_GPU
per_device_train_batch_size=4 # Adjust according to your GPU memory




#model_name_or_path="MergeBench/Llama-3.2-3B-Instruct_instruction" # sft model in the args paper
#model_name_or_path="/fsx/nuoyax/checkpoints/llama3/perfectblend/sft/mergebench-llama-3.2-3B-Instruct_instruct-sft-HH-epoch_1-beta_0.1-lr_5e-5-bs_32/final_checkpoint"
#model_name_or_path="unsloth/Llama-3.2-1B-Instruct"
#model_name_or_path="MergeBench/Llama-3.1-8B_instruction"
#model_name_or_path="meta-llama/Llama-3.1-8B-Instruct"
#model_name_or_path="Qwen/Qwen2.5-7B-Instruct"
model_name_or_path="google/gemma-2-2b-it"
#model_name_or_path="MergeBench/gemma-2-2b-it_instruction"
#model_name_or_path="/fsx/nuoyax/checkpoints/gemma2/mergebenchinstructgemma/sft-gemma2/sft/gemma2-SFT-sft-HH-epoch_1-beta_0.1-lr_1e-5-bs_32/final_checkpoint"
#model_name_or_path="/fsx/nuoyax/checkpoints/gemma2/sft-gemma2/sft/gemma2-sft-sft-HH-epoch_1-beta_0.1-lr_1e-5-bs_32/final_checkpoint"
#model_name_or_path="/fsx/nuoyax/checkpoints/perfectblend/sft/llama3-8b-sft-HH-epoch_1-beta_0.1-lr_1e-5-bs_32/final_checkpoint"
#model_name_or_path="/fsx/nuoyax/checkpoints/llama3/openhermes_format/sft/mergebench-llama3.2-3B_base-sft-HH-epoch_1-beta_0.1-lr_5e-5-bs_32/final_checkpoint"
model_name_script=gemma2-sft # only used for saving the model
adapter_path="/fsx/nuoyax/checkpoints/HH/rm_2/AmberYifan/llama2-7b-sft-hh-arm-HH-epoch_1-beta_0.05-lr_5e-4-bs_32"
#tokenizer_path="meta-llama/Llama-3.1-8B-Instruct"
tokenizer_path="google/gemma-2-2b-it"
preference_dataset="perfectblend"
#preference_dataset="openhermes_format"
#export HF_home=/fsx/nuoyax/hf_home

###### the following is automatically set
num_GPU=$(echo $cuda | awk -F, '{print NF}')
gradient_accumulation_steps=$(($bs/$num_GPU/$per_device_train_batch_size))
exp_name=$model_name_script-$algorithm-HH-epoch_$epoch-beta_$beta-lr_$learning_rate-bs_$bs-weightdecay_0.1

output_dir=/fsx/nuoyax/checkpoints/gemma2/$version/$algorithm/$exp_name/
if [ -d "${output_dir}" ]; then
    echo "Warning: Directory ${output_dir} already exists. Overwriting..."
    rm -rf "${output_dir}"
fi


mkdir -p "${output_dir}"
echo "Output dir: $output_dir"

accelerate launch --env HF_HOME=/fsx/nuoyax/hf_home --gpu_ids $cuda --main_process_port 29501 train_arm_llama.py --preference_dataset=$preference_dataset \
    --algorithm=$algorithm --model_name_or_path=$model_name_or_path --tokenizer_path=$tokenizer_path --adapter_path=$adapter_path \
    --learning_rate=$learning_rate --num_train_epochs=$epoch \
    --output_dir=$output_dir --run_name=$exp_name \
    --per_device_train_batch_size=$per_device_train_batch_size --gradient_accumulation_steps=$gradient_accumulation_steps --per_device_eval_batch_size=1 \
    --logging_steps=10  --eval_steps=50 --save_strategy="steps" --save_steps=500 \
     --warmup_steps=100 --weight_decay=0.1 --gradient_checkpointing=True --bf16=True \
    --report_to="none" --remove_unused_columns=False --max_length=1024 --lr_scheduler_type="cosine" --warmup_ratio=0.03\ 
    # weight_decay=0.1 for small models
    #--max_prompt_length=512 --max_length=1024 

echo "Finished training $output_dir"
