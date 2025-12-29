from typing import List
import torch
from torch.nn import functional as F
from tqdm import tqdm
import transformers
from accelerate import Accelerator
from transformers import AutoTokenizer, AutoModelForCausalLM, AutoModelForSequenceClassification, LlamaForCausalLM, LlamaForSequenceClassification
import pdb
import gc
import os
import time
import numpy as np
from peft import PeftModel, PeftConfig, PeftModelForSequenceClassification, LoraConfig
from router import Router
np.random.seed(42)
torch.manual_seed(42)
import sys

def factors(x):
    return [i for i in range(1,x+1) if x%i==0]

def auto_size(seq_len, topk):
    estimated = (28672/(seq_len*1.5)) -11.52605
    # hack
    possible_facs = factors(topk)
    if np.all(~(np.array(possible_facs[::-1]) < estimated)): return 1
    return possible_facs[::-1][np.argmax(np.array(possible_facs[::-1]) < estimated)]

###
def create_attention_mask(seq_len, bsz=1):
    return torch.ones((bsz, seq_len), device='cuda:0')

# From huggingface
def rcache(past_key_values, beam_idx):
    reordered_past = ()
    for layer_past in past_key_values:
        reordered_past += (
            tuple(past_state.index_select(0, beam_idx) for past_state in layer_past),
        )
    return reordered_past

def even_chunk(data, chunk_size=10):
    assert data.shape[0] % chunk_size == 0, "chunk_size must evenly divide the topk"
    for i in range(0, data.shape[0], chunk_size):
        yield data[i:(i+chunk_size)]

class ARGS:
    def __init__(self, idx, llm_list, rm, number, expname, base_model, router_base_model, llama_base_model, sw_path, router_path, llm_gpu_list, collab, rm_gpu="cuda:1", torch_dtype=torch.float16):
        print("llm_list:", llm_list)
        accelerator = Accelerator()
        self.idx = idx
        self.number = number
        self.expname = expname
        self.router_base_model = router_base_model
        llm1 = llm_list[0]
        llm2 = llm_list[1]
        llm3 = llm_list[2]
        llm4 = llm_list[3]
        self.llm_gpu_1 = llm_gpu_list[0]
        self.llm_gpu_2 = llm_gpu_list[1]
        self.llm_gpu_3 = llm_gpu_list[2]
        self.llm_gpu_4 = llm_gpu_list[3]
        self.rm_gpu = rm_gpu
        print("Loading LLM...")
        print("llm1:", llm1)
        base_llm1 = AutoModelForCausalLM.from_pretrained(base_model, torch_dtype=torch_dtype).to("cuda:0")
        peft_config = PeftConfig.from_pretrained(llm1)
        self.LLM1 = PeftModel.from_pretrained(base_llm1, llm1).to("cuda:0")
        self.LLM1 = self.LLM1.merge_and_unload()
        # self.LLM1 = self.LLM.to("cuda:0")
        # self.LLM2 = self.LLM.to("cuda:1")
        # self.LLM3 = self.LLM.to("cuda:2")
        # self.LLM4 = self.LLM.to("cuda:3")
        base_llm2 = AutoModelForCausalLM.from_pretrained(base_model, torch_dtype=torch_dtype).to("cuda:1")
        peft_config = PeftConfig.from_pretrained(llm2)
        self.LLM2 = PeftModel.from_pretrained(base_llm2, llm2).to("cuda:1")
        self.LLM2 = self.LLM2.merge_and_unload()
        base_llm3 = AutoModelForCausalLM.from_pretrained(base_model, torch_dtype=torch_dtype).to("cuda:2")
        peft_config = PeftConfig.from_pretrained(llm3)
        self.LLM3 = PeftModel.from_pretrained(base_llm3, llm3).to("cuda:2")
        self.LLM3 = self.LLM3.merge_and_unload()
        base_llm4 = AutoModelForCausalLM.from_pretrained(base_model, torch_dtype=torch_dtype).to("cuda:3")
        peft_config = PeftConfig.from_pretrained(llm4)
        self.LLM4 = PeftModel.from_pretrained(base_llm4, llm4).to("cuda:3")
        self.LLM4 = self.LLM4.merge_and_unload()
        #self.LLM4 = base_llm4


        # self.LLM1 = AutoModelForCausalLM.from_pretrained(llm1, torch_dtype=torch_dtype).to(self.llm_gpu_1)
        # self.LLM2 = AutoModelForCausalLM.from_pretrained(llm2, torch_dtype=torch_dtype).to(self.llm_gpu_2)
        # self.LLM3 = AutoModelForCausalLM.from_pretrained(llm3, torch_dtype=torch_dtype).to(self.llm_gpu_3)
        # self.LLM4 = AutoModelForCausalLM.from_pretrained(llm4, torch_dtype=torch_dtype).to(self.llm_gpu_4)
        print("Eval...")
        self.LLM1.eval()
        self.LLM2.eval()
        self.LLM3.eval()
        self.LLM4.eval()
        for param in self.LLM1.parameters():
            param.requires_grad = False
        for param in self.LLM2.parameters():
            param.requires_grad = False
        for param in self.LLM3.parameters():
            param.requires_grad = False
        for param in self.LLM4.parameters():
            param.requires_grad = False
        print("Loading Tokenizer...")
        
        self.LLM_list = [self.LLM1, self.LLM2, self.LLM3, self.LLM4]
        
        self.tokenizer1 = AutoTokenizer.from_pretrained(base_model, padding_side="left")
        self.tokenizer1.pad_token_id = self.tokenizer1.eos_token_id
        
        print("Loading RM...")
        
        self.collab = collab
        
        
           
            
        self.base_router = Router.from_pretrained(self.router_base_model, torch_dtype=torch_dtype,device_map={"": Accelerator().local_process_index})
        weight_proj_state = torch.load(os.path.join(router_path, "weight_proj_full.pth"))
                # self.router.weight_proj.load_state_dict(weight_proj_state)
        self.router = PeftModel.from_pretrained(self.base_router, router_path,device_map={"": Accelerator().local_process_index})
        self.router.weight_proj.load_state_dict(weight_proj_state)
        self.router = self.router.merge_and_unload()
        lora_config = LoraConfig(
                    r=4,  # LoRA rank
                    lora_alpha=16,
                    lora_dropout=0.1,
                    target_modules=["q_proj", "k_proj", "v_proj", "out_proj",
                    "fc_in",
                    "fc_out",
                    "wte", ],  # Adjust as needed
                    bias="none",
                    task_type="CausalLM",  # Or your specific task type
                    inference_mode=False,
        )
        # Attach the LoRA adapter to the base model
        self.router = PeftModel(self.router, lora_config)
        #self.router = self.base_router
                #self.router = Router.from_pretrained(router_path, torch_dtype=torch_dtype).to("cuda:2")
        #self.router.eval()
           
        print(type(self.router))
        
        self.reward_tokenizer = AutoTokenizer.from_pretrained(rm, use_fast = False, padding_side="left")
        self.reward_tokenizer.pad_token = self.reward_tokenizer.eos_token
        # self.RM.config.pad_token_id = self.RM.config.eos_token_id
        # self.RM.eval()
    
    def get_input_ids(self, prompt: str) -> torch.Tensor:
        tokens = self.tokenizer(prompt, return_tensors="pt").input_ids
        return tokens
    
    def tokens_to_text(self, tokens: torch.Tensor) -> List[str]:
        return self.tokenizer1.batch_decode(tokens, skip_special_tokens=True)
    
    
    def generate_step_single(self, LLM, mout, input_ids, prompt_tokens, tokenizer, pre_screen_beam_width=40, weight=0., max_val=1, method="greedy", temperature=0.7, rm_cached=None, debug=True):
        out_logits = mout.logits[:, -1, :len(tokenizer)]
        start_time = time.time()
        #print("topk:", pre_screen_beam_width)
        prescreen_logits, prescreen_tokens = torch.topk(out_logits, dim=-1, k=pre_screen_beam_width)
        

        
        RM_classifiction = False
        expanded_tis = torch.unsqueeze(input_ids, 1).repeat(1, pre_screen_beam_width, 1)
        
        to_rm_eval = torch.dstack((expanded_tis, prescreen_tokens))

        flat_trme = to_rm_eval.view(out_logits.shape[0] * pre_screen_beam_width, -1)
            #print("prompt_tokens.shape", prompt_tokens.shape)
        flat_trme = flat_trme[:, prompt_tokens.shape[1]:]
        
        end_time = time.time()
        
        new_input_id = flat_trme[0].unsqueeze(0)  
        
        
        
        return new_input_id, 1, None, out_logits, None
        


    
    def generate(self, prompt, prompt_llm1, prompt_llm2, weight=0., topk=1, max_new_token=256, method="greedy", temperature=0.7, chunk_size=5, debug=False):
        cached1 = None
        cached2 = None
        cached3 = None
        cached4 = None
        model_index = []

        print(f"Max new tokens  = {max_new_token}")
        iterator_obj = range(max_new_token)
        if debug: iterator_obj = tqdm(iterator_obj)
        tokens = self.tokenizer1(prompt, return_tensors="pt").input_ids
        
        #prompt_token_llm2 = self.tokenizer1(prompt_llm2, return_tensors="pt").input_ids
        all_logits = []
        model_index = [-1] * tokens.shape[1]
        tokens1 = tokens
        tokens2 = tokens
        tokens3 = tokens
        tokens4 = tokens

        rm_cached1 = None
        rm_cached2 = None
        rm_cached3 = None
        rm_cached4 = None
        max_abs =  256
        print("collab=", self.collab, self.number)

        for i, _ in enumerate(iterator_obj):
            if tokens[:, -1] == self.tokenizer1.eos_token_id:
                break
            #hyper-prarmater
            max_val = 3

            #call llm1
            
                
            tokens = tokens
            router_output, router_scores = self.router(**self.router.prepare_inputs_for_generation(input_ids = tokens, attention_mask=create_attention_mask(tokens.shape[1], tokens.shape[0])))
                    
            router_scores = router_scores.squeeze()
            router_scores = router_scores[-1]
            
            
            

            
            tokens1, rewards1, cached1, rm_cached1, llm_logits1, combine_logits1 = self.multiagent_generate(self.LLM1, self.tokenizer1, tokens, prompt_llm1, cached1, max_val, topk=topk, max_new_token=256, method="greedy", temperature=0.7, chunk_size=5, debug=False, rm_cached=rm_cached1)
              
            tokens2, rewards2, cached2, rm_cached2, llm_logits2, combine_logits2 = self.multiagent_generate(self.LLM2, self.tokenizer1, tokens, prompt_llm2, cached2, max_val,  topk=topk, max_new_token=256, method="greedy", temperature=0.7, chunk_size=5, debug=False, rm_cached=rm_cached2)
                
            tokens3, rewards3, cached3, rm_cached3, llm_logits3, combine_logits3 = self.multiagent_generate(self.LLM3, self.tokenizer1, tokens, prompt_llm1, cached3, max_val, topk=topk, max_new_token=256, method="greedy", temperature=0.7, chunk_size=5, debug=False, rm_cached=rm_cached3)
                
            tokens4, rewards4, cached4, rm_cached4, llm_logits4, combine_logits4 = self.multiagent_generate(self.LLM4, self.tokenizer1, tokens, prompt_llm2, cached4, max_val, topk=topk, max_new_token=256, method="greedy", temperature=0.7, chunk_size=5, debug=False, rm_cached=rm_cached4)
            
            
            
                

            router_scores = torch.softmax(router_scores, dim=-1)
            router_scores = router_scores
            llm_logits3 = llm_logits3
            llm_logits4 = llm_logits4
            combine_logits3 = combine_logits3
            combine_logits4 = combine_logits4

               
            llm_logits = router_scores[0] * llm_logits1 + router_scores[1] * llm_logits2 + router_scores[2] * llm_logits3 + router_scores[3] * llm_logits4
            
            top_reward, top_token = torch.topk(llm_logits, dim=-1, k=1)
            top_token = torch.tensor([[top_token]], dtype=tokens.dtype, device=tokens.device)
            tokens = torch.cat([tokens, top_token], dim=1)
              
            all_logits.append(llm_logits.unsqueeze(1))
            model_index.append(router_scores)



            
            gc.collect()               # 触发 Python 垃圾回收，清理无用 CPU 对象
            torch.cuda.empty_cache()   # 释放 PyTorch 保留的 GPU 内存缓存
        
        if self.collab == "router_weight":
            all_logits = torch.cat(all_logits, dim=1)
            return tokens, 1, model_index, all_logits
        return tokens, 1, model_index
    
    def multiagent_generate(self, LLM, tokenizer, tokens, prompt,  cached, max_val, topk=1, max_new_token=256, method="greedy", temperature=0.7, chunk_size=5, debug=False, rm_cached=None):
        weight = 0.
        
        #print("before_token:", tokens)
        tokens = tokens
        #decode_tokens =
        #filled_prompt = prompt.format(question=user_question)
        prompt_tokens = self.tokenizer1(prompt, return_tensors="pt").input_ids
        final_tokens = torch.cat((prompt_tokens,tokens), dim=1)
        with torch.no_grad():
            if cached is None:
                #print("actually LLM cache is None!")
                mout = LLM(**LLM.prepare_inputs_for_generation(input_ids=final_tokens, attention_mask=create_attention_mask(final_tokens.shape[1], final_tokens.shape[0])))
                cached = mout.past_key_values
                if cached is None:
                    print("cached is still None")
            else:
                #print("LLM cache is not None!")
                #print("cached:", cached)
                #print("leN:", len(cached))
                # past_seen_tokens = len(cached) if cached is not None else 0
                # inputs_embeds = LLM.model.embed_tokens(final_tokens)
                # cache_position = torch.arange(
                # past_seen_tokens, past_seen_tokens + inputs_embeds.shape[1]
                # )
                # print("cache_position:", cache_position)

                mout = LLM(**LLM.prepare_inputs_for_generation(input_ids=final_tokens, attention_mask=create_attention_mask(final_tokens.shape[1], final_tokens.shape[0]), past_key_values=cached,  use_cache=True))
                cached = mout.past_key_values
                #print("caches is not None")
            #output
            #print("collab_generate:", collab)
           
           
        tokens, rewards, rm_cached, llm_logits, combine_logits = self.generate_step_single(LLM=LLM, mout= mout, input_ids = final_tokens, prompt_tokens=prompt_tokens,  tokenizer = tokenizer, pre_screen_beam_width = topk, weight = weight, max_val = max_val, method = method, temperature = temperature, rm_cached = rm_cached, debug = debug)
            
        del mout
        #tokens = tokens[:, prompt_tokens.shape[1]:]
        #print("after_tokens:", tokens)
       
        return tokens, rewards, cached, rm_cached, llm_logits, combine_logits
        


