#!/bin/bash
#SBATCH --job-name=tr_rew
#SBATCH --gres=gpu:4
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=12:00:00
cuda=0,1,2,3
version=Harmlessness # use helpfulness or harmlessness dataset: choose from Harmlessness or Helpfulness
algorithm=dpo # arm or dpo
epoch=3
beta=0.1 # Helpfulness: 0.5; Harmlessness: 0.01
learning_rate=5e-4 # for LoRA
bs=32 # Total batch size, which is $per_device_train_batch_size * $gradient_accumulation_steps * $num_GPU
per_device_train_batch_size=4 # Adjust according to your GPU memory

model_name_or_path=PKU-Alignment/alpaca-7b-reproduced 
model_name_script=llama30B # only used for saving the model
adapter_path="/fsx/nuoyax/checkpoints/HH/rm_2/AmberYifan/llama2-7b-sft-hh-arm-HH-epoch_1-beta_0.05-lr_5e-4-bs_32"
tokenizer_path="PKU-Alignment/alpaca-7b-reproduced"

export TRANSFORMERS_CACHE=/fsx/nuoyax/hf_home
source /home/nuoyax/anaconda3/bin/activate genarm

###### the following is automatically set
num_GPU=$(echo $cuda | awk -F, '{print NF}')
gradient_accumulation_steps=$(($bs/$num_GPU/$per_device_train_batch_size))
preference_dataset=PKU_SafeRLHF_$version
#preference_dataset='correctness'
#preference_dataset='humor'
exp_name=$model_name_script-$algorithm-$version-epoch_$epoch-beta_$beta-lr_$learning_rate-bs_$bs

output_dir=/fsx/nuoyax/checkpoints/MO/$version/$algorithm/$exp_name
if [ -d "${output_dir}" ]; then
    echo "Warning: Directory ${output_dir} already exists. Overwriting..."
    rm -rf "${output_dir}"
fi


mkdir -p "${output_dir}"
echo "Output dir: $output_dir"

accelerate launch --gpu_ids $cuda --main_process_port 29510 train_arm_llama.py --preference_dataset=$preference_dataset \
    --algorithm=$algorithm --model_name_or_path=$model_name_or_path --tokenizer_path=$tokenizer_path --adapter_path=$adapter_path \
    --beta=$beta --learning_rate=$learning_rate --num_train_epochs=$epoch \
    --output_dir=$output_dir --run_name=$exp_name \
    --per_device_train_batch_size=$per_device_train_batch_size --gradient_accumulation_steps=$gradient_accumulation_steps --per_device_eval_batch_size=4 \
    --logging_steps=10 --evaluation_strategy="steps" --eval_steps=20 --save_strategy="steps" --save_steps=250 \
    --lr_scheduler_type="cosine" --warmup_steps=20 --weight_decay=0.05 --gradient_checkpointing=True --bf16=True \
    --max_prompt_length=2048 --max_length=2048 --report_to="wandb" --remove_unused_columns=False 

echo "Finished training $output_dir"