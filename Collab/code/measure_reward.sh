source /home/nuoyax/anaconda3/bin/activate tq
cd /home/nuoyax/token-level-MAC/Collab/code
export TRANSFORMERS_CACHE=/fsx/nuoyax/hf_home

python measure_reward.py --out_file="run_outs/output_collab_1.jsonl" --rm_model "weqweasdas/hh_rlhf_rm_open_llama_3b"