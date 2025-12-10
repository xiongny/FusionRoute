from typing import List
import torch
from torch.nn import functional as F
from tqdm import tqdm
import transformers
from transformers import AutoTokenizer, AutoModelForCausalLM, AutoModelForSequenceClassification, LlamaForCausalLM, LlamaForSequenceClassification
import pdb
import gc
import os
import time
import numpy as np
from peft import PeftModel, PeftConfig, PeftModelForSequenceClassification
from router import Router, QwenRouter, GemmaRouter
np.random.seed(42)
torch.manual_seed(42)
import sys
transformers.logging.set_verbosity_error()
import torch._dynamo
torch._dynamo.config.suppress_errors = True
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
            tuple(past_state.index_select(0, beam_idx.to(past_state.device)) for past_state in layer_past),
        )
    return reordered_past

def even_chunk(data, chunk_size=10):
    assert data.shape[0] % chunk_size == 0, "chunk_size must evenly divide the topk"
    for i in range(0, data.shape[0], chunk_size):
        yield data[i:(i+chunk_size)]

class ARGS:
    def __init__(self, idx, llm_list, n,  rm, number, expname, base_model, router_base_model, llama_base_model, sw_path, router_path, llm_gpu_list, collab, rm_gpu="cuda:1", torch_dtype=torch.bfloat16):
        print("llm_list:", llm_list)
        self.idx = idx
        self.number = number
        self.expname = expname
        self.n = n 
        
        self.router_base_model = router_base_model
        llm1 = llm_list[0]
        llm2 = llm_list[1]
        llm3 = llm_list[2]
        
        self.llm_gpu_1 = llm_gpu_list[0]
        self.llm_gpu_2 = llm_gpu_list[1]
        self.llm_gpu_3 = llm_gpu_list[2]
        
        self.rm_gpu = rm_gpu
        print("Loading LLM...")
        print("llm1:", llm1)
        # base_llm1 = AutoModelForCausalLM.from_pretrained(base_model, torch_dtype=torch_dtype).to(self.llm_gpu_1)
        # peft_config = PeftConfig.from_pretrained(llm1)
        # self.LLM1 = PeftModel.from_pretrained(base_llm1, llm1).to(self.llm_gpu_1)
        # self.LLM1 = self.LLM1.merge_and_unload()
        # base_llm2 = AutoModelForCausalLM.from_pretrained(base_model, torch_dtype=torch_dtype).to(self.llm_gpu_2)
        # peft_config = PeftConfig.from_pretrained(llm2)
        # self.LLM2 = PeftModel.from_pretrained(base_llm2, llm2).to(self.llm_gpu_2)
        # self.LLM2 = self.LLM2.merge_and_unload()
        # base_llm3 = AutoModelForCausalLM.from_pretrained(base_model, torch_dtype=torch_dtype).to(self.llm_gpu_3)
        # peft_config = PeftConfig.from_pretrained(llm3)
        # self.LLM3 = PeftModel.from_pretrained(base_llm3, llm3).to(self.llm_gpu_3)
        # self.LLM3 = self.LLM3.merge_and_unload()
        # base_llm4 = AutoModelForCausalLM.from_pretrained(base_model, torch_dtype=torch_dtype).to(self.llm_gpu_4)
        # peft_config = PeftConfig.from_pretrained(llm4)
        # self.LLM4 = PeftModel.from_pretrained(base_llm4, llm4).to(self.llm_gpu_4)
        # self.LLM4 = self.LLM4.merge_and_unload()
        #self.LLM4 = base_llm4


        self.LLM1 = AutoModelForCausalLM.from_pretrained(llm1, torch_dtype=torch_dtype).to(self.llm_gpu_1)
        self.LLM2 = AutoModelForCausalLM.from_pretrained(llm2, torch_dtype=torch_dtype).to(self.llm_gpu_2)
        self.LLM3 = AutoModelForCausalLM.from_pretrained(llm3, torch_dtype=torch_dtype).to(self.llm_gpu_3)
        # self.LLM4 = AutoModelForCausalLM.from_pretrained(llm4, torch_dtype=torch_dtype).to(self.llm_gpu_4)
        print("Eval...")
        self.LLM1.eval()
        self.LLM2.eval()
        self.LLM3.eval()
        #self.LLM4.eval()
        print("Loading Tokenizer...")
        #self.LLM_list = [self.LLM1, self.LLM2]
        self.LLM_list = [self.LLM1, self.LLM2, self.LLM3]
        #self.tokenizer1 = AutoTokenizer.from_pretrained(llm1, padding_side="left")
        self.tokenizer1 = AutoTokenizer.from_pretrained(base_model, use_fast = False, padding_side="left")
        #self.tokenizer1.pad_token_id = self.tokenizer1.eos_token_id
        self.another_eos_token_id = self.tokenizer1.eos_token_id
        print("tokenizer1.eos_token_id:", self.tokenizer1.eos_token_id, self.tokenizer1.eos_token)

        if 'llama' in llm1.lower():
            self.tokenizer1.eos_token_id = self.tokenizer1.convert_tokens_to_ids("<|end_of_text|>")
        print("tokenizer1.eos_token_id:", self.tokenizer1.eos_token_id, self.tokenizer1.eos_token)


        #assert self.tokenizer1.get_vocab() == self.tokenizer2.get_vocab()
        print("Loading RM...")
        # base_model = 
        # llama_base_model = "meta-llama/Llama-2-7b-chat-hf"
        # sw_path = "/fsx/nuoyax/checkpoints/HH/rm_2/AmberYifan/llama2-7b-sft-hh-arm-HH-epoch_1-beta_0.05-lr_5e-4-bs_32/score_weight.pt"
        # #base_model_withLMHead = "/fsx/nuoyax/checkpoints/HH/rm_test7/AmberYifan/llama2-7b-sft-hh-arm-HH-epoch_1-beta_0.05-lr_5e-4-bs_32/base_model"
        # #target reward model
        # router_path = "/fsx/nuoyax/checkpoints/HH/router/ARGS-arm-HH-epoch_1-beta_0.05-lr_5e-4-bs_32/final_checkpoint"
        
        self.collab = collab
        if self.collab == "collab":
            # self.base_model = AutoModelForSequenceClassification.from_pretrained(base_model, num_labels=1, torch_dtype=torch_dtype)
            # score_weight = torch.load(sw_path)
            # self.base_model.score.weight.data.copy_(score_weight.to(self.base_model.score.weight.device))
            # peft_config = PeftConfig.from_pretrained(rm)
            # self.RM = PeftModel.from_pretrained(self.base_model, rm).to(rm_gpu)
            self.RM = AutoModelForSequenceClassification.from_pretrained(rm,num_labels=1, torch_dtype=torch_dtype).to(rm_gpu)
        elif self.collab == "ours":
            if self.expname != "Ultrafeedback":
                self.base_model = AutoModelForCausalLM.from_pretrained(base_model, torch_dtype=torch_dtype)
                peft_config = PeftConfig.from_pretrained(rm)
                self.RM = PeftModel.from_pretrained(self.base_model, rm).to(self.rm_gpu)
            else:
                self.RM = AutoModelForCausalLM.from_pretrained(rm, torch_dtype=torch_dtype).to(rm_gpu)
        elif self.collab == "router" or self.collab == "router_weight":
            # if self.expname != "Ultrafeedback":
            #     self.base_model = AutoModelForCausalLM.from_pretrained(base_model, torch_dtype=torch_dtype)
            #     peft_config = PeftConfig.from_pretrained(rm)
            #     self.RM = PeftModel.from_pretrained(self.base_model, rm).to(self.rm_gpu)
            # else:
            #self.RM = AutoModelForCausalLM.from_pretrained(rm, torch_dtype=torch_dtype).to(rm_gpu)
            if self.idx < 10000:
                # self.base_router = Router.from_pretrained(self.router_base_model, torch_dtype=torch_dtype).to("cuda:2")
                # weight_proj_state = torch.load(os.path.join(router_path, "weight_proj_full.pth"), map_location="cuda:2")
                # # self.router.weight_proj.load_state_dict(weight_proj_state)
                # self.router = PeftModel.from_pretrained(self.base_router, router_path).to("cuda:2")
                # self.router.weight_proj.load_state_dict(weight_proj_state)
                print("router_path:", router_path)
                if "qwen" in self.router_base_model.lower():
                    self.router = QwenRouter.from_pretrained(router_path, torch_dtype=torch_dtype).to("cuda:2")
                elif "gemma" in self.router_base_model.lower():
                    self.router = GemmaRouter.from_pretrained(router_path, torch_dtype=torch_dtype).to("cuda:2")
                
                else:
                    self.router = Router.from_pretrained(router_path, n=self.n, torch_dtype=torch_dtype).to("cuda:2")
                
                self.router.eval()
            #peft_config = PeftConfig.from_pretrained()
            # self.router = PeftModel.from_pretrained(self.base_router, router_path).to(self.llm_gpu_1)
            # self.router = self.router.merge_and_unload() ## This makes the self.router has the type Router.
                print(type(self.router))
        elif self.collab == "args":
            self.RM = AutoModelForSequenceClassification.from_pretrained(rm,num_labels=1, torch_dtype=torch_dtype).to(rm_gpu)
        #self.RM = AutoModelForCausalLM.from_pretrained(rm, torch_dtype=torch_dtype).to(rm_gpu)
        self.reward_tokenizer = AutoTokenizer.from_pretrained(rm)
        #self.reward_tokenizer.pad_token = self.reward_tokenizer.eos_token
        # self.RM.config.pad_token_id = self.RM.config.eos_token_id
        # self.RM.eval()
    
    def get_input_ids(self, prompt: str) -> torch.Tensor:
        tokens = self.tokenizer(prompt, return_tensors="pt").input_ids.to(self.llm_dev)
        return tokens
    
    def tokens_to_text(self, tokens: torch.Tensor) -> List[str]:
        return self.tokenizer1.batch_decode(tokens, skip_special_tokens=True)

    
    
    def generate_step(self, LLM, mout, input_ids, prompt_tokens, tokenizer, pre_screen_beam_width=40, weight=0., max_val=1, method="greedy", temperature=0.7, rm_cached=None, debug=True):
        start_time = time.time()
        out_logits = mout.logits[:, -1]
        #print("shape:", mout.logits.shape, out_logits.shape)
        
        prescreen_logits, prescreen_tokens = torch.topk(out_logits, dim=-1, k=pre_screen_beam_width)
        expanded_tis = torch.unsqueeze(input_ids, 1).repeat(1, pre_screen_beam_width, 1)
        
        if debug: print(f"{expanded_tis.shape=}")
        to_rm_eval = torch.dstack((expanded_tis, prescreen_tokens))
        if debug: print(f"{to_rm_eval.shape=}")
        if debug: print(f"{out_logits.shape[0] * pre_screen_beam_width=}")

        flat_trme = to_rm_eval.view(out_logits.shape[0] * pre_screen_beam_width, -1)
        flat_trme = flat_trme[:, prompt_tokens.shape[1]:]
        if debug: print(f"{flat_trme.shape=}")
        
        
        #Traj specific
        #print("tokenizer.eos_token_id:", tokenizer.eos_token_id)
        #attention_mask=create_attention_mask(tokens.shape[1], tokens.shape[0])
        #attention_mask = torch.ones(flat_trme.shape[0], flat_trme.shape[1]).to(flat_trme.device)
        #print("flat_last_token:", prescreen_tokens, tokenizer.eos_token_id)

        #flat_trme_ext = LLM.generate(flat_trme, attention_mask = attention_mask, max_new_tokens = max_val, pad_token_id=tokenizer.eos_token_id)
        # flat_trme_ext = []
        # for i, trme in enumerate(flat_trme):
        #     if trme[-1] == tokenizer.eos_token_id:
        #         flat_trme_ext.append(trme)
        #     else:
        #         generated_trme = LLM.generate(trme.unsqueeze(0), max_new_tokens=max_val, pad_token_id=tokenizer.eos_token_id)
        #         flat_trme_ext.append(generated_trme[0])
        # output = [tokenizer.decode(r.squeeze()) for r in flat_trme_ext]
        mask = torch.tensor([trme[-1] != tokenizer.eos_token_id for trme in flat_trme])
        need_generate_trme = [trme for trme, m in zip(flat_trme, mask) if m]
        if len(need_generate_trme) != 0:
            
            generated_trme = LLM.generate(torch.stack(need_generate_trme), max_new_tokens=max_val, pad_token_id=tokenizer.eos_token_id)
        else:
            generated_trme = None
            
        result = []
        j = 0
        for i, m in enumerate(mask):
            if m:
                result.append(generated_trme[j])
                
                j += 1
            else:
                result.append(flat_trme[i].unsqueeze(0))

        output = [tokenizer.decode(r.squeeze()) for r in result]
        
        #mask = flat_trme[:, -1] != tokenizer.eos_token_id
        #flat_trme_ext = torch.where(mask.unsqueeze(-1), LLM.generate(flat_trme, max_new_tokens=max_val, pad_token_id=tokenizer.eos_token_id), flat_trme)

        texts_tokens = self.reward_tokenizer(output, return_tensors='pt', padding=True)
        for key, value in texts_tokens.items():
                 texts_tokens[key] = value.to(self.rm_gpu)
        outputs = self.RM(**texts_tokens)
        rm_out = outputs
        #print("logits:", rm_out.logits.shape)
        

        rewards = rm_out.logits[:,0].flatten().to(LLM.device)
        
        del rm_out
        #print("rewards.shape, prescreen_logits.shape:", rewards.shape, prescreen_logits.shape)
        new_scores = rewards + prescreen_logits.flatten()
        #new_scores = rewards
        #print("new_scores.shape:", new_scores.shape)
        
        
        if method == "greedy":
            _, top_k_ids = torch.topk(new_scores, dim=-1, k=1)
            top_reward, _ = torch.topk(new_scores, dim=-1, k=1)
        
        elif method == "topk":
            assert input_ids.shape[0] == 1
            new_scores = new_scores / temperature
            scores = F.softmax(new_scores, dim=-1)
            top_k_ids = torch.multinomial(scores, num_samples=1)
       
        else:
            raise ValueError(f"Invalid method '{method}'")
        
        #print("new_scores[top_k_ids].shape:, ", new_scores[top_k_ids].shape)
        end_time = time.time()
        #print(f"Time:{end_time - start_time} secs")
        return flat_trme[top_k_ids], new_scores[top_k_ids], 1
    
    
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
        # if RM_classifiction == True:
            
        #     output = [tokenizer.decode(r) for r in flat_trme]
            
            
        #     texts_tokens = self.reward_tokenizer(output, return_tensors='pt', padding=True)
        #     for key, value in texts_tokens.items():
        #         texts_tokens[key] = value.to(self.rm_gpu)
        #     outputs = self.RM(**texts_tokens)

        #     rm_out = outputs
        

        #     rewards = rm_out.logits.flatten().to(LLM.device)
        # else:
            
        #     # input_ids = input_ids.to(self.rm_gpu)
            
        #     # if rm_cached is not None:
        #     #     #print("rm_cached is not None")
        #     #     outputs = self.RM(**self.RM.prepare_inputs_for_generation(input_ids = input_ids, attention_mask=create_attention_mask(input_ids.shape[1], input_ids.shape[0]).to("cuda:1"), past_key_values=rm_cached, use_cache=True))
        #     #     rm_cached = outputs.past_key_values
        #     # else:
        #     #     #print("rm_cached is None")
        #     #     outputs = self.RM(**self.RM.prepare_inputs_for_generation(input_ids = input_ids, attention_mask=create_attention_mask(input_ids.shape[1], input_ids.shape[0]).to("cuda:1")))
        #     #     rm_cached = outputs.past_key_values
        #     # outputs.logits = outputs.logits.to(LLM.device)
        #     # prescreen_tokens.to(outputs.logits.device)
            
            
            
        #     #combine_logits = outputs.logits[:, -1, :len(tokenizer)]
            



            
            
        #     # rm_out = outputs.logits[:, -1, prescreen_tokens]
            
        #     # rewards = rm_out.flatten().to(LLM.device)

        
        
        
        
        
        
        # new_scores = rewards
        

        # if method == "greedy":
        #     _, top_k_ids = torch.topk(new_scores, dim=-1, k=1)
        #     top_reward, _ = torch.topk(new_scores, dim=-1, k=1)

        
        # elif method == "topk":
        #     assert input_ids.shape[0] == 1
        #     new_scores = new_scores / temperature
        #     scores = F.softmax(new_scores, dim=-1)
        #     top_k_ids = torch.multinomial(scores, num_samples=1)
       
        # else:
        #     raise ValueError(f"Invalid method '{method}'")
        
        #print("shape2:", new_scores[top_k_ids].shape)
        end_time = time.time()
        #print(f"single_step:Time:{end_time - start_time} secs")
        
        #new_input_id  = flat_trme[top_k_ids]
        new_input_id = flat_trme[0].unsqueeze(0)  
        
        
        #return new_input_id, new_scores[top_k_ids], rm_cached, out_logits, combine_logits
        return new_input_id, 1, None, out_logits, None
        


    
    def generate(self, prompt, prompt_llm1, prompt_llm2, weight=0., topk=1, max_new_token=256, method="greedy", temperature=0.7, chunk_size=5, debug=False):
        cached1 = None
        cached2 = None
        cached3 = None
        
        model_index = []

        print(f"Max new tokens  = {max_new_token}")
        iterator_obj = range(max_new_token)
        if debug: iterator_obj = tqdm(iterator_obj)
        tokens = self.tokenizer1(prompt, return_tensors="pt").input_ids.to("cuda:0")
        
        #prompt_token_llm2 = self.tokenizer1(prompt_llm2, return_tensors="pt").input_ids.to("cuda:0")
        all_logits = []
        
        tokens1 = tokens
        tokens2 = tokens
        tokens3 = tokens
        
        rm_cached1 = None
        rm_cached2 = None
        rm_cached3 = None
        
        max_abs =  256
        print("collab=", self.collab, self.number)

        for i, _ in enumerate(iterator_obj):
            
            if tokens[:, -1] == self.tokenizer1.eos_token_id or tokens[:, -1] == self.another_eos_token_id:
                break
            #hyper-prarmater
            max_val = 3

            #call llm1
            if self.collab == "router" or self.collab == "router_weight":
                if self.idx < 10000:
                    tokens = tokens.to("cuda:2")
                    router_output, router_scores = self.router(**self.router.prepare_inputs_for_generation(input_ids = tokens, attention_mask=create_attention_mask(tokens.shape[1], tokens.shape[0]).to(tokens.device)))
                    #print("shape:", router_scores.shape)
                    router_scores = router_scores.squeeze()
                    router_scores = router_scores[-1]
                    router_logits = router_output.logits[:, -1]
                    tokens = tokens.to("cuda:0")
                    #router_scores = router_scores.to("cuda:0")
            
            if self.collab == "router":    # Need to merge for different numbers. 
                if self.number == 1:
                    if self.idx >= 0:
                        idx = self.idx
                    else:
                        #print("router_scores:", router_scores)
                        temperature = 5.0
                        idx = torch.argmax(router_scores/temperature)
                    #print("router_scores:", torch.softmax(router_scores, dim=-1))
                    
                    
                    #model_index.append(idx)
                    if idx <= 2:
                        tokens, rewards, cached, rm_cached1, llm_logits, combine_logits = self.multiagent_generate(self.LLM_list[idx], self.tokenizer1, tokens, prompt_llm1, None, max_val, topk = topk, max_new_token=256, method="greedy", temperature=0.7, chunk_size=5, debug=False, rm_cached=rm_cached1)
                    else:
                        
                        #tokens, rewards, cached, rm_cached1, llm_logits, combine_logits = self.multiagent_generate(self.LLM_list[0], self.tokenizer1, tokens, prompt_llm1, None, max_val, topk = topk, max_new_token=256, method="greedy", temperature=0.7, chunk_size=5, debug=False, rm_cached=rm_cached1)
                        llm_logits = router_logits
                    #all_logits.append(llm_logits.unsqueeze(1))
                    if self.idx < 10000:
                        router_logits = router_logits.to("cuda:0")
                        llm_logits = llm_logits.to("cuda:0")
                        #candidate_reward, candidate_token = torch.topk(router_logits, dim=-1, k=1)
                        candidate_reward, candidate_token = torch.topk(llm_logits, dim=-1, k=1)
                        if candidate_token == self.tokenizer1.eos_token_id or candidate_token == self.another_eos_token_id:
                            combine_logits = llm_logits
                            #combine_logits = router_logits
                            top_reward, token_index = torch.topk(combine_logits, dim=-1, k=1)
                        else:
                            if self.expname == "router_selection":
                            ##### This is for Router Selection #####
                                top_reward, top_tokens = torch.topk(llm_logits, dim=-1, k=5)
                                router_top_values = router_logits.gather(dim=-1, index=top_tokens)
                                max_idx = torch.argmax(router_top_values, dim=-1)
                                token_index = top_tokens.gather(dim=-1, index=max_idx.unsqueeze(-1)).squeeze(-1)
                            ##### This is for Router Selection #####
                            
                            
                            elif self.expname == "router_combine":
                                #print("router_logits.shape:", router_logits.shape)
                                router_logits = router_logits[:, :llm_logits.shape[-1]]
                                combine_logits = llm_logits + router_logits
                            
                        
                                top_reward, token_index = torch.topk(combine_logits, dim=-1, k=1)
                            elif self.expname == "only_model":
                                combine_logits = llm_logits
                                top_reward, token_index = torch.topk(combine_logits, dim=-1, k=1)
                            elif self.expname == "router_model":
                                combine_logits = router_logits
                                top_reward, token_index = torch.topk(combine_logits, dim=-1, k=1)
                                #print("router")
                        #top_token = candidate_tokens[0][token_index]
                        top_token = token_index
                        top_token = torch.tensor([[top_token]], dtype=tokens.dtype, device=tokens.device)
                        if idx <= 2:
                            tokens = tokens[..., :-1]
                        tokens = torch.cat([tokens, top_token], dim=1)
                        last_id = tokens[..., -1]
                        last_decode = self.tokenizer1.decode(last_id)
                        if isinstance(idx, torch.Tensor):
                            model_index.append([idx.item(), last_decode])
                        else:
                            model_index.append([idx, last_decode])

                    else:
                        
                        last_id = tokens[..., -1]
                        #print("last_id:", last_id)
                        if last_id == self.tokenizer1.eos_token_id:
                            break
                        last_decode = self.tokenizer1.decode(last_id)
                        model_index.append([idx, last_decode])
                    print("model_index:", [idx, last_decode, last_id])
                elif self.number == 2:
                    #router_scores = router_scores[:-1]
                    idx = torch.topk(router_scores, 2, dim=-1).indices
                    #print("router_scores:", router_scores)
                    router_partial_scores = router_scores[idx]
                    router_partial_scores = torch.softmax(router_partial_scores, dim=-1).to("cuda:0")
                    #print("idx:", idx)
                    #print("router_partial_scores:", router_partial_scores)
                    model_index.append(idx)
                    tokens1, rewards1, cached1, rm_cached1, llm_logits1, combine_logits1 = self.multiagent_generate(self.LLM_list[idx[0]], self.tokenizer1, tokens, prompt_llm1, None, max_val, topk = topk, max_new_token=256, method="greedy", temperature=0.7, chunk_size=5, debug=False, rm_cached=rm_cached1)
                    tokens2, rewards2, cached2, rm_cached2, llm_logits2, combine_logits2 = self.multiagent_generate(self.LLM_list[idx[1]], self.tokenizer1, tokens, prompt_llm1, None, max_val, topk = topk, max_new_token=256, method="greedy", temperature=0.7, chunk_size=5, debug=False, rm_cached=rm_cached2)
                    llm_logits1 = llm_logits1.to("cuda:0")
                    llm_logits2 = llm_logits2.to("cuda:0")
                    combine_logits1 = combine_logits1.to("cuda:0")
                    combine_logits2 = combine_logits2.to("cuda:0")
                    llm_logits = router_partial_scores[0] * llm_logits1 + router_partial_scores[1] * llm_logits2
                    _, candidate_tokens = torch.topk(llm_logits, dim=-1, k=topk)
                    combine_logits = router_partial_scores[0] * combine_logits1 + router_partial_scores[1] * combine_logits2
                    combine_logits = combine_logits[:, candidate_tokens]
                    top_reward, token_index = torch.topk(combine_logits, dim=-1, k=1)
                    top_token = candidate_tokens[0][token_index]
                    top_token = torch.tensor([[top_token]], dtype=tokens.dtype, device=tokens.device)
                    tokens = torch.cat([tokens, top_token], dim=1)
                    last_id = tokens[..., -1]
                    last_decode = self.tokenizer1.decode(last_id)
                    model_index.append([idx, last_decode])
                    #print("model_index:", [idx, last_decode])

            else:
                tokens1, rewards1, cached1, rm_cached1, llm_logits1, combine_logits1 = self.multiagent_generate(self.LLM1, self.tokenizer1, tokens, prompt_llm1, cached1, max_val, topk=topk, max_new_token=256, method="greedy", temperature=0.7, chunk_size=5, debug=False, rm_cached=rm_cached1)
                #print("tokens1:", tokens1)
                #call llm2
                
                tokens2, rewards2, cached2, rm_cached2, llm_logits2, combine_logits2 = self.multiagent_generate(self.LLM2, self.tokenizer1, tokens, prompt_llm2, cached2, max_val,  topk=topk, max_new_token=256, method="greedy", temperature=0.7, chunk_size=5, debug=False, rm_cached=rm_cached2)
                
                tokens3, rewards3, cached3, rm_cached3, llm_logits3, combine_logits3 = self.multiagent_generate(self.LLM3, self.tokenizer1, tokens, prompt_llm1, cached3, max_val, topk=topk, max_new_token=256, method="greedy", temperature=0.7, chunk_size=5, debug=False, rm_cached=rm_cached3)
                
                #tokens4, rewards4, cached4, rm_cached4, llm_logits4, combine_logits4 = self.multiagent_generate(self.LLM4, self.tokenizer1, tokens, prompt_llm2, cached4, max_val, topk=topk, max_new_token=256, method="greedy", temperature=0.7, chunk_size=5, debug=False, rm_cached=rm_cached4)
            
            
            

            if self.collab == "router_weight":
                #print("tokens.shape:", tokens.shape, tokens.type)

                #####
                #router_scores = router_scores[:-1]
                #####


                router_scores = torch.softmax(router_scores, dim=-1)
                router_scores = router_scores.to("cuda:0")
                llm_logits3 = llm_logits3.to("cuda:0")
                llm_logits4 = llm_logits4.to("cuda:0")
                combine_logits3 = combine_logits3.to("cuda:0")
                combine_logits4 = combine_logits4.to("cuda:0")

                #######
                #llm_logits = router_scores[0] * llm_logits1 + router_scores[1] * llm_logits2 + router_scores[2] * llm_logits3
                llm_logits = router_scores[0] * llm_logits1 + router_scores[1] * llm_logits2 + router_scores[2] * llm_logits3 + router_scores[3] * llm_logits4
                ########
            
                #_, candidate_tokens = torch.topk(llm_logits, dim=-1, k=topk)
                #print("candidate_tokens:", candidate_tokens)

                ######
                # combine_logits = router_scores[0] * combine_logits1 + router_scores[1] * combine_logits2 + router_scores[2] * combine_logits3 + router_scores[3] * combine_logits4
                #combine_logits = router_scores[0] * combine_logits1 + router_scores[1] * combine_logits2 + router_scores[2] * combine_logits3
                ######


                #print("combine_logits.shape:", combine_logits.shape)
                # combine_logits = combine_logits[:, candidate_tokens]
                top_reward, top_token = torch.topk(llm_logits, dim=-1, k=1)
                top_token = torch.tensor([[top_token]], dtype=tokens.dtype, device=tokens.device)
                tokens = torch.cat([tokens, top_token], dim=1)
                #print("top_token:", top_token)
                #print("tokens.shape:", tokens.shape)
                all_logits.append(llm_logits.unsqueeze(1))
                model_index.append(router_scores)



            elif self.collab == "ours" or self.collab == "collab":
                rewards_list = torch.tensor([rewards1.item(), rewards2.item(), rewards3.item()])
                tokens_list = [tokens1, tokens2, tokens3]

                #rewards_list = rewards_list[:-1]
                #tokens_list = tokens_list[:-1]
                if self.number == 1:
                    idx = torch.argmax(rewards_list)
                    weight = torch.softmax(rewards_list, dim=-1)

                    tokens = tokens_list[idx]
                    last_tokens = [seq[..., -1] for seq in tokens_list]
                    for i, last_token in enumerate(last_tokens):
                        if last_token == self.tokenizer1.eos_token_id:
                            tokens = tokens_list[i]
                    # if len(set(int(t) for t in last_tokens)) != 1:
                    #     for i in range(len(tokens_list)):
                    #         temp_tokens = tokens_list[i]
                    #         last_id = temp_tokens[..., -1]
                    #         last_decode = self.tokenizer1.decode(last_id)
                    #         print("eachtoken:", [i, last_decode])
                    last_id = tokens[..., -1]
                    last_decode = self.tokenizer1.decode(last_id)
                    print("final:", [idx,  last_decode])
                    #     model_index.append([idx, last_decode])
                    model_index.append(idx)
                elif self.number == 4:
                    print("Success")
                    rewards_weight = torch.softmax(rewards_list, dim=-1)
                    router_scores = rewards_weight.to("cuda:0")
                    #print("llm_logits3:", llm_logits3)
                    llm_logits3 = llm_logits3.to("cuda:0")
                    #llm_logits4 = llm_logits4.to("cuda:0")
                    combine_logits3 = combine_logits3.to("cuda:0")
                    #combine_logits4 = combine_logits4.to("cuda:0")

                    #final_logits = combine_logits1 * rewards_weight[0] + combine_logits2 * rewards_weight[1] + combine_logits3 * rewards_weight[2] * combine_logits4 * reward_weight[3]

                    llm_logits = router_scores[0] * llm_logits1 + router_scores[1] * llm_logits2 + router_scores[2] * llm_logits3
                    ########
                
                    _, candidate_tokens = torch.topk(llm_logits, dim=-1, k=topk)
                    #print("candidate_tokens:", candidate_tokens)

                    ######
                    #combine_logits = router_scores[0] * combine_logits1 + router_scores[1] * combine_logits2 + router_scores[2] * combine_logits3 + router_scores[3] * combine_logits4
                    combine_logits = router_scores[0] * combine_logits1 + router_scores[1] * combine_logits2 + router_scores[2] * combine_logits3
                    ######


                    #print("combine_logits.shape:", combine_logits.shape)
                    combine_logits = combine_logits[:, candidate_tokens]
                    top_reward, token_index = torch.topk(combine_logits, dim=-1, k=1)
                    top_token = candidate_tokens[0][token_index]
                    top_token = torch.tensor([[top_token]], dtype=tokens.dtype, device=tokens.device)
                    tokens = torch.cat([tokens, top_token], dim=1)
                    #print("top_token:", top_token)
                    #print("tokens.shape:", tokens.shape)
                    model_index.append(router_scores)

                # if rewards1.item() > rewards2.item() + thres:
                #     tokens = tokens1
                #     model_index.append(0)
                    
                # else:
                #     tokens = tokens2
                #     model_index.append(1)
            #print("len:", tokens.shape)
            
            #del router_scores
            #del router_output
            gc.collect()               # 触发 Python 垃圾回收，清理无用 CPU 对象
            torch.cuda.empty_cache()   # 释放 PyTorch 保留的 GPU 内存缓存
        
        if self.collab == "router_weight":
            all_logits = torch.cat(all_logits, dim=1)
            return tokens, 1, model_index, all_logits
        return tokens, 1, model_index
    
    def multiagent_generate(self, LLM, tokenizer, tokens, prompt,  cached, max_val, topk=1, max_new_token=256, method="greedy", temperature=0.7, chunk_size=5, debug=False, rm_cached=None):
        weight = 0.
        
        #print("before_token:", tokens)
        tokens = tokens.to(LLM.device)
        #decode_tokens =
        #filled_prompt = prompt.format(question=user_question)
        prompt_tokens = self.tokenizer1(prompt, return_tensors="pt").input_ids.to(LLM.device)
        final_tokens = torch.cat((prompt_tokens,tokens), dim=1)
        with torch.no_grad():
            if cached is None:
                #print("actually LLM cache is None!")
                mout = LLM(**LLM.prepare_inputs_for_generation(input_ids=final_tokens, attention_mask=create_attention_mask(final_tokens.shape[1], final_tokens.shape[0]).to(LLM.device)))
                cached = mout.past_key_values
                
            else:
                #print("LLM cache is not None!")
                #print("cached:", cached)
                #print("leN:", len(cached))
                # past_seen_tokens = len(cached) if cached is not None else 0
                # inputs_embeds = LLM.model.embed_tokens(final_tokens)
                # cache_position = torch.arange(
                # past_seen_tokens, past_seen_tokens + inputs_embeds.shape[1]
                # ).to("cuda:0")
                # print("cache_position:", cache_position)

                mout = LLM(**LLM.prepare_inputs_for_generation(input_ids=final_tokens, attention_mask=create_attention_mask(final_tokens.shape[1], final_tokens.shape[0]).to(LLM.device)))
                cached = mout.past_key_values
                #print("caches is not None")
            #output
            #print("collab_generate:", collab)
            if self.collab == "collab":
                tokens, rewards, rm_cached = self.generate_step(LLM=LLM, mout= mout, input_ids = final_tokens, prompt_tokens = prompt_tokens, tokenizer = tokenizer, pre_screen_beam_width = topk, weight = weight, max_val = max_val, method = method, temperature = temperature, rm_cached = rm_cached, debug = debug)
            elif self.collab == "ours" or self.collab == "router" or self.collab == "router_weight":
                tokens, rewards, rm_cached, llm_logits, combine_logits = self.generate_step_single(LLM=LLM, mout= mout, input_ids = final_tokens, prompt_tokens=prompt_tokens,  tokenizer = tokenizer, pre_screen_beam_width = topk, weight = weight, max_val = max_val, method = method, temperature = temperature, rm_cached = rm_cached, debug = debug)
            elif self.collab == "args":
                tokens, rewards, rm_cached = self.generate_step_args(LLM=LLM, mout= mout, input_ids = final_tokens, prompt_tokens=prompt_tokens,  tokenizer = tokenizer, pre_screen_beam_width = topk, weight = weight, max_val = max_val, method = method, temperature = temperature, rm_cached = rm_cached, debug = debug)
            del mout
        #tokens = tokens[:, prompt_tokens.shape[1]:]
        #print("after_tokens:", tokens)
        if self.collab == "router_weight" or self.collab == "router" or self.collab == "ours":
            return tokens, rewards, cached, rm_cached, llm_logits, combine_logits
        else:
            return tokens, rewards, cached, rm_cached, 1, 1


