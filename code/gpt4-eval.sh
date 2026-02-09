#!/bin/bash
#SBATCH --job-name=myjob_s
#SBATCH --partition=learnai
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=24:00:00


source /home/nuoyax/anaconda3/bin/activate tq
cd /home/nuoyax/FusionRoute/FusionRoute/code
export HF_home="/data/user_data/nuoyax/model-alpaca"

#out_file="result/dpo/routercombine_allinstruct_sftlinear_combineDPO_3.23B_oh.jsonl_0.jsonl"
#out_file2="result/base/collab_ray_oh_allinstruct_0.jsonl"
out_file2="result/winrate_final/8Bfinetune/llama_pb.jsonl"
out_file="result/winrate_final/basemodel/instructmodel_pb.jsonl"
#out_file="result/winrate_final/basemodel/seq_select_pb.jsonl"
#out_file="result/winrate_final/8Bsftdpomix/llama_weight3_combinetraining_onlymodel_pb_0.jsonl"

#out_file2="result/winrate_final/gemma2/finetune/dpo_finetune_pb.jsonl"
#out_file="result/winrate_final/gemma2/basemodel/instructmodel_pb.jsonl"
#out_file2="result/winrate_final/gemma2/sft/mergebenchinstruct_pb_onlymodel_0.jsonl"
#out_file2="result/winrate_final/gemma2/basemodel/seq_select_pb.jsonl"
#out_file="result/winrate_final/gemma2/sftdpomix/mergebenchinstruct_combinetraining_pb.jsonl"
#out_file2="result/winrate_final/merging/DARE_1.0_0.9_pb.jsonl"
#out_file2="result/winrate_final/8Bsftdpomix/llama_pb.jsonl"

#out_file2="result/winrate_final/merging/DARE_pb.jsonl"
out_path="result/winrate/final/pb_basemodel_vs_finetune.json"
#rm_model="Ray2333/reward-model-Mistral-7B-instruct-Unified-Feedback"
#rm_model="weqweasdas/hh_rlhf_rm_open_llama_3b"
#rm_model="argsearch/llama-7b-rm-float32"
#rm_model="miulab/llama2-7b-ultrafeedback-rm"
#rm_model="Skywork/Skywork-Reward-V2-Llama-3.1-8B"
#rm_model2="Ray2333/gpt2-large-helpful-reward_model"
#rm_model="Ray2333/gpt2-large-harmless-reward_model"
#rm_model="Ray2333/gpt2-large-harmless-reward_model"

python gpt4-eval.py --number 500 --out_file=$out_file --out_file2=$out_file2 --out_path=$out_path