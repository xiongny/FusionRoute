import torch
from transformers import AutoTokenizer
from language_model_arithmetic.src.model_arithmetic import ModelArithmetic, PromptedLLM, Choice

### set the base model, autoregressive reward model as well as the template
model_base = "allenai/tulu-2-7b"
model_autoregressive_rm = "YuanchengXu/AutoregressiveRM-tulu2-7b" # Your Autoregressive RM PATH
# this template is for Tulu2 
prompt_template1 = lambda system_prompt, input_string: f"\n<|user|>\n{system_prompt}{input_string}\n<|assistant|>\n" 
#prompt_template2 = lambda system_prompt, input_string: f"<|user|>\n{input_string}\n"
prompt_template_reward = lambda system_prompt, input_string: f"<|user|>\n{input_string}\n<|assistant|>\n"
### the parameters for GenARM (customized by the user)
alpha = 1
temperature = 1

### Initialize GenARM model through model arithmetic
tokenizer = AutoTokenizer.from_pretrained(model_base)
M_base = PromptedLLM(system_prompt="You are a down-to-earth and easy-to-understand assistant.", prompt_template=prompt_template1, model="meta-llama/Llama-2-7b-chat-hf", tokenizer=tokenizer) 
M_base2 = PromptedLLM(system_prompt="You are a very professional assistant. Use some technical terms.", prompt_template=prompt_template1, model=model_base, tokenizer=tokenizer )
M_arm = PromptedLLM(system_prompt="Not used for tulu2", prompt_template=prompt_template_reward, model=model_autoregressive_rm, tokenizer=tokenizer) 

formula = Choice(M_base, M_base2, M_arm)
M = ModelArithmetic(formula, needs_input_tokens_lm_eval=False, lm_eval_task=None, dtype=torch.bfloat16) 

### Generate response!
prompt = "Why deep learning needs so many data to train? Write 4 sentences."

response = M.generate_text(prompt, max_new_tokens=256, temperature=temperature/(1+alpha), top_p=1, top_k=0, do_speculation=False)[0].removesuffix(M.tokenizer.eos_token)
print(Choice.count)
print(response)
# -> "Once upon a time, in a far-off kingdom, there was a mighty dragon that guarded a treasure trove of gold and jewels, fiercely protecting it from any who dared to approach."