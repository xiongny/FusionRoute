#!/bin/bash
#SBATCH --job-name=myjob_s
#SBATCH --gres=gpu:2
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=12:00:00

source /home/nuoyax/anaconda3/bin/activate tq
cd /home/nuoyax/token-level-MAC/Collab/code
export HF_home=/fsx/nuoyax/hf_home


python collect_model_outs.py --run_percent 0.2 --config="example.config" --llm1 "allenai/tulu-2-7b" --llm2 "meta-llama/Llama-2-7b-chat-hf" --rm_model "/fsx/nuoyax/checkpoints/HH/arm/args-llama-sft-7b-arm-HH-epoch_1-beta_0.05-lr_5e-4-bs_32/final_checkpoint" --out_file="run_outs/ours_router" --dataset="Dahoas/full-hh-rlhf" --collab="router"
