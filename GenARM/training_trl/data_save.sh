#!/bin/bash
#SBATCH --job-name=myjob_s
#SBATCH --gres=gpu:4
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=12:00:00

source /home/nuoyax/anaconda3/bin/activate llama3
cd /home/nuoyax/token-level-MAC/GenARM/training_trl
export TRANSFORMERS_CACHE=/fsx/nuoyax/hf_home

#dataset="argilla/OpenHermesPreferences"
#dataset="HuggingFaceH4/ultrafeedback_binarized"
dataset="mlabonne/open-perfectblend"
output_path="/fsx/nuoyax/dataset/pb_train"
tokenizer_path="Qwen/Qwen2.5-7B-Instruct"

python data_save.py --dataset=$dataset --output_path=$output_path --tokenizer_path=$tokenizer_path