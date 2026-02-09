#!/bin/bash
#SBATCH --job-name=myjob_s
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=24:00:00

source /home/nuoyax/anaconda3/bin/activate llama3
cd /home/nuoyax/FusionRoute/FusionRoute/code
export TORCH_COMPILE_DISABLE=1
export HF_home=/fsx/nuoyax/hf_home


model="/fsx/nuoyax/checkpoints/gemma2/mergebenchinstructgemma/sft-gemma2/sft/gemma2-SFT-sft-HH-epoch_1-beta_0.1-lr_1e-5-bs_32/final_checkpoint"
tokenizer_path="google/gemma-2-2b-it"

python eval_mergebench/eval_gsm8k_single.py --dataset="gsm8k" --output_path="result/mergebench_gemma2/mergebench-instruct/sft/finetune_gsm8k.jsonl" --model=$model --tokenizer_path=$tokenizer_path
python eval_mergebench/eval_gsm8k_single.py --dataset="MATH500" --output_path="result/mergebench_gemma2/mergebench-instruct/sft/finetune_math500.jsonl" --model=$model --tokenizer_path=$tokenizer_path
python eval_mergebench/eval_MBPP_single.py --dataset="MBPP" --output_path="result/mergebench_gemma2/mergebench-instruct/sft/finetune_MBPP.jsonl" --model=$model --tokenizer_path=$tokenizer_path
python eval_mergebench/eval_humaneval_single.py --dataset="humaneval" --output_path="result/mergebench_gemma2/mergebench-instruct/sft/finetune_humaneval.jsonl" --model=$model --tokenizer_path=$tokenizer_path
python eval_mergebench/eval_ifeval_single.py --dataset="Ifeval" --output_path="result/mergebench_gemma2/mergebench-instruct/sft/finetune_ifeval.jsonl" --model=$model --tokenizer_path=$tokenizer_path
