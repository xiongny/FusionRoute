source /home/nuoyax/anaconda3/bin/activate llama3
cd /home/nuoyax/token-level-MAC/Collab/code
export HF_home=/fsx/nuoyax/hf_home

out_file="result/dpo/routercombine_allinstruct_sftlinear_combineDPO_3.23B_oh.jsonl_0.jsonl"
out_file2="result/dpo/routercombine_allinstruct_sftlinear_ARMcombine_3.23B_oh.jsonl_0.jsonl"
#rm_model="Ray2333/reward-model-Mistral-7B-instruct-Unified-Feedback"
#rm_model="weqweasdas/hh_rlhf_rm_open_llama_3b"
#rm_model="argsearch/llama-7b-rm-float32"
#rm_model="miulab/llama2-7b-ultrafeedback-rm"
rm_model="Skywork/Skywork-Reward-V2-Llama-3.1-8B"
#rm_model2="Ray2333/gpt2-large-helpful-reward_model"
#rm_model="Ray2333/gpt2-large-harmless-reward_model"
#rm_model="Ray2333/gpt2-large-harmless-reward_model"

python measure_winrate.py --number 201 --out_file=$out_file --out_file2=$out_file2 --rm_model=$rm_model  --experiment='MO'