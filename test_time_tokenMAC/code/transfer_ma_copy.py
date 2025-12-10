from typing import List
import torch
from torch.nn import functional as F
from tqdm import tqdm
import transformers
from transformers import AutoTokenizer, AutoModelForCausalLM, AutoModelForSequenceClassification, LlamaForCausalLM, LlamaForSequenceClassification
import pdb
import time
import numpy as np
from peft import PeftModel, PeftConfig, PeftModelForSequenceClassification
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
            tuple(past_state.index_select(0, beam_idx.to(past_state.device)) for past_state in layer_past),
        )
    return reordered_past

def even_chunk(data, chunk_size=10):
    assert data.shape[0] % chunk_size == 0, "chunk_size must evenly divide the topk"
    for i in range(0, data.shape[0], chunk_size):
        yield data[i:(i+chunk_size)]

class ARGS:
    def __init__(self, llm_list, rm, number, expname, base_model, llama_base_model, sw_path, router_path, llm_gpu_list, collab, rm_gpu="cuda:1", torch_dtype=torch.float16):
        print("llm_list:", llm_list)
        self.number = number
        self.expname = expname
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
        self.LLM1 = AutoModelForCausalLM.from_pretrained(llm1, torch_dtype=torch_dtype).to(self.llm_gpu_1)
        self.LLM2 = AutoModelForCausalLM.from_pretrained(llm2, torch_dtype=torch_dtype).to(self.llm_gpu_2)
        self.LLM3 = AutoModelForCausalLM.from_pretrained(llm3, torch_dtype=torch_dtype).to(self.llm_gpu_3)
        self.LLM4 = AutoModelForCausalLM.from_pretrained(llm4, torch_dtype=torch_dtype).to(self.llm_gpu_4)
        print("Eval...")
        self.LLM1.eval()
        self.LLM2.eval()
        self.LLM3.eval()
        self.LLM4.eval()
        print("Loading Tokenizer...")
        #self.LLM_list = [self.LLM1, self.LLM2]
        self.LLM_list = [self.LLM1, self.LLM2, self.LLM3, self.LLM4]
        #self.tokenizer1 = AutoTokenizer.from_pretrained(llm1, padding_side="left")
        self.tokenizer1 = AutoTokenizer.from_pretrained(llm2, padding_side="left")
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
            if self.expname != "Ultrafeedback":
                self.base_model = AutoModelForCausalLM.from_pretrained(base_model, torch_dtype=torch_dtype)
                peft_config = PeftConfig.from_pretrained(rm)
                self.RM = PeftModel.from_pretrained(self.base_model, rm).to(self.rm_gpu)
            else:
                self.RM = AutoModelForCausalLM.from_pretrained(rm, torch_dtype=torch_dtype).to(rm_gpu)
            self.base_router = Router.from_pretrained(base_model, torch_dtype=torch_dtype)
            #peft_config = PeftConfig.from_pretrained()
            self.router = PeftModel.from_pretrained(self.base_router, router_path).to(self.llm_gpu_1)
            self.router = self.router.merge_and_unload() ## This makes the self.router has the type Router.
            print(type(self.router))
        elif self.collab == "args":
            self.RM = AutoModelForSequenceClassification.from_pretrained(rm,num_labels=1, torch_dtype=torch_dtype).to(rm_gpu)
        #self.RM = AutoModelForCausalLM.from_pretrained(rm, torch_dtype=torch_dtype).to(rm_gpu)
        self.reward_tokenizer = AutoTokenizer.from_pretrained(llama_base_model, padding_side="left")
        self.reward_tokenizer.pad_token = self.reward_tokenizer.eos_token
        self.RM.config.pad_token_id = self.RM.config.eos_token_id
        self.RM.eval()
    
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
        generated_trme = LLM.generate(torch.stack(need_generate_trme), max_new_tokens=max_val, pad_token_id=tokenizer.eos_token_id)

            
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
    
    def generate_step_args(self, LLM, mout, input_ids, prompt_tokens, tokenizer, pre_screen_beam_width=40, weight=0., max_val=1, method="greedy", temperature=0.7, rm_cached=None, debug=True):
        out_logits = mout.logits[:, -1]
        start_time = time.time()
        #print("shape:", mout.shape)
        #print("pre_screen_beam_width:", pre_screen_beam_width)
        prescreen_logits, prescreen_tokens = torch.topk(out_logits, dim=-1, k=pre_screen_beam_width)
        

        #outputs = self.RM(**texts_tokens)
        RM_classifiction = False
        expanded_tis = torch.unsqueeze(input_ids, 1).repeat(1, pre_screen_beam_width, 1)
        
        to_rm_eval = torch.dstack((expanded_tis, prescreen_tokens))

        flat_trme = to_rm_eval.view(out_logits.shape[0] * pre_screen_beam_width, -1)
            #print("prompt_tokens.shape", prompt_tokens.shape)
        flat_trme = flat_trme[:, prompt_tokens.shape[1]:]

        
        if rm_cached is not None:
                #print("rm_cached is not None")
            outputs = self.RM(**self.RM.prepare_inputs_for_generation(input_ids = input_ids, attention_mask=create_attention_mask(input_ids.shape[1], input_ids.shape[0]).to("cuda:1"), past_key_values=rm_cached, use_cache=True))
            rm_cached = outputs.past_key_values
        else:
                #print("rm_cached is None")
            outputs = self.RM(**self.RM.prepare_inputs_for_generation(input_ids = input_ids, attention_mask=create_attention_mask(input_ids.shape[1], input_ids.shape[0]).to("cuda:1")))
            rm_cached = outputs.past_key_values
        rm_out = outputs
        

        rewards = rm_out.logits.flatten().to(self.llm_gpu_1)

        del rm_out
        #print("rewards:", rewards.shape)
        #print("prescreen_logits:", prescreen_logits.flatten().shape)
        new_scores = rewards + prescreen_logits.flatten()
        #print("new_scores.shape, ", new_scores.shape)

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
        
        #print("shape2:", new_scores[top_k_ids].shape)
        end_time = time.time()
        print(f"single_step:Time:{end_time - start_time} secs")
        if rm_cached is None:
            print("still None!")
        return flat_trme[top_k_ids], new_scores[top_k_ids], rm_cached

    def generate_step_single(self, LLM, mout, input_ids, prompt_tokens, tokenizer, pre_screen_beam_width=40, weight=0., max_val=1, method="greedy", temperature=0.7, rm_cached=None, debug=True):
        out_logits = mout.logits[:, -1, :len(tokenizer)]
        start_time = time.time()
        #print("shape:", mout.shape)
        #print("pre_screen_beam_width:", pre_screen_beam_width)
        #pre_screen_beam_width =
        prescreen_logits, prescreen_tokens = torch.topk(out_logits, dim=-1, k=pre_screen_beam_width)
        

        #outputs = self.RM(**texts_tokens)
        RM_classifiction = False
        expanded_tis = torch.unsqueeze(input_ids, 1).repeat(1, pre_screen_beam_width, 1)
        
        to_rm_eval = torch.dstack((expanded_tis, prescreen_tokens))

        flat_trme = to_rm_eval.view(out_logits.shape[0] * pre_screen_beam_width, -1)
            #print("prompt_tokens.shape", prompt_tokens.shape)
        #flat_trme = flat_trme[:, prompt_tokens.shape[1]:]
        if RM_classifiction == True:
            
            output = [tokenizer.decode(r) for r in flat_trme]
            
            #print("output:", output)
            
            #print("output:", output)
            texts_tokens = self.reward_tokenizer(output, return_tensors='pt', padding=True)
            for key, value in texts_tokens.items():
                texts_tokens[key] = value.to(self.rm_gpu)
            outputs = self.RM(**texts_tokens)

            rm_out = outputs
        

            rewards = rm_out.logits.flatten().to(LLM.device)
        else:
            #print("texts_tokens")
            input_ids = input_ids.to(self.rm_gpu)
            #print("self.rm_gpu")
            #print("input_ids.device:", input_ids.device)
            if rm_cached is not None:
                #print("rm_cached is not None")
                outputs = self.RM(**self.RM.prepare_inputs_for_generation(input_ids = input_ids, attention_mask=create_attention_mask(input_ids.shape[1], input_ids.shape[0]).to("cuda:1"), past_key_values=rm_cached, use_cache=True))
                rm_cached = outputs.past_key_values
            else:
                #print("rm_cached is None")
                outputs = self.RM(**self.RM.prepare_inputs_for_generation(input_ids = input_ids, attention_mask=create_attention_mask(input_ids.shape[1], input_ids.shape[0]).to("cuda:1")))
                rm_cached = outputs.past_key_values
            outputs.logits = outputs.logits.to(LLM.device)
            prescreen_tokens.to(outputs.logits.device)
            combine_logits = outputs.logits[:, -1, :len(tokenizer)] + out_logits
            #print(outputs.logits.device, prescreen_tokens.device)
            #print("outputs.logits:", outputs.logits.shape)
            #print("prescreen_tokens.shape:", prescreen_tokens.shape)
            
            #### Some Modifications? ####
            # rm_out = outputs.logits[:, -1, :]
            # rewards = rm_out.flatten().to(self.llm_gpu_1)



            
            
            rm_out = outputs.logits[:, -1, prescreen_tokens]
            #rm_out = torch.sum(rm_out, dim=-1)
            #rm_out = torch.max(rm_out, dim=-1)[0]
            #print("rm_out.shape:", rm_out.shape)
            rewards = rm_out.flatten().to(LLM.device)

        
        del rm_out
        #print("rewards:", rewards.shape)
        #print("prescreen_logits:", prescreen_logits.flatten().shape)
        #print("rewards, prescreen_logits", rewards, prescreen_logits.flatten())
        
        
        
        #new_scores = rewards + prescreen_logits.flatten() - prescreen_logits.min()
        new_scores = rewards
        #print("noreward")
        
        #print("new_scores.shape, ", new_scores.shape)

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
        
        #print("shape2:", new_scores[top_k_ids].shape)
        end_time = time.time()
        #print(f"single_step:Time:{end_time - start_time} secs")
        
        new_input_id  = flat_trme[top_k_ids]
        #input_ids = input_ids.to(self.llm_gpu_1)
        #print("shape:", input_ids.shape, top_k_ids.shape)
        #new_input_id = torch.cat((input_ids, top_k_ids.unsqueeze(-1)), dim=-1)
        #new_input_id = new_input_id[:, prompt_tokens.shape[1]:]
        #print("combine_logits.shape:", combine_logits.shape)
        
        return new_input_id, new_scores[top_k_ids], rm_cached, out_logits, combine_logits
        #return new_input_id, rewards, 


    
    def generate(self, prompt, prompt_llm_list,  weight=0., topk=1, max_new_token=256, method="greedy", temperature=0.7, chunk_size=5, debug=False):
        cached1 = None
        cached2 = None
        cached3 = None
        cached4 = None
        model_index = []

        print(f"Max new tokens  = {max_new_token}")
        iterator_obj = range(max_new_token)
        if debug: iterator_obj = tqdm(iterator_obj)
        prompt_tokens = self.tokenizer1(prompt, return_tensors="pt").input_ids.to("cuda:0")
        res_tokens = self.tokenizer1(" ", return_tensors="pt").input_ids.to("cuda:0")
        
        #prompt_token_llm2 = self.tokenizer1(prompt_llm2, return_tensors="pt").input_ids.to("cuda:0")

        #model_index = [-1] * tokens.shape[1]
        res_tokens1 = res_tokens
        res_tokens2 = res_tokens
        res_tokens3 = res_tokens
        res_tokens4 = res_tokens

        rm_cached1 = None
        rm_cached2 = None
        rm_cached3 = None
        rm_cached4 = None
        max_abs =  256
        print("collab=", self.collab, self.number)

        for i, _ in enumerate(iterator_obj):
            if res_tokens[:, -1] == self.tokenizer1.eos_token_id:
                break
            #hyper-prarmater
            max_val = 5

            #call llm1
            if self.collab == "router" or self.collab == "router_weight":
                tokens = torch.cat([prompt_tokens, res_tokens], dim=1).to("cuda:0")
                router_output, router_scores = self.router(**self.router.prepare_inputs_for_generation(input_ids = tokens, attention_mask=create_attention_mask(tokens.shape[1], tokens.shape[0]).to("cuda:0")))
                #print("shape:", router_scores.shape)
                router_scores = router_scores.squeeze()
                router_scores = router_scores[-1]
            #print("router_scores:", router_scores)
            if self.collab == "router":    # Need to merge for different numbers. 
                if self.number == 1:
                    idx = torch.argmax(router_scores)
                    #print("router_scores:", torch.softmax(router_scores, dim=-1))
                    idx = 2
                    #model_index.append(idx)
                    res_tokens, rewards, cached, rm_cached1, llm_logits, combine_logits = self.multiagent_generate(self.LLM_list[idx], self.tokenizer1, prompt_tokens, res_tokens, prompt_llm_list[idx], None, max_val, topk = topk, max_new_token=256, method="greedy", temperature=0.7, chunk_size=5, debug=False, rm_cached=rm_cached1)
                    last_id = res_tokens[..., -1]
                    last_decode = self.tokenizer1.decode(last_id)
                    model_index.append([idx, last_decode])
                    print("model_index:", [idx, last_decode])
                elif self.number == 2:
                    #router_scores = router_scores[:-1]
                    idx = torch.topk(router_scores, 2, dim=-1).indices
                    #print("router_scores:", router_scores)
                    router_partial_scores = router_scores[idx]
                    router_partial_scores = torch.softmax(router_partial_scores, dim=-1).to("cuda:0")
                    #print("idx:", idx)
                    #print("router_partial_scores:", router_partial_scores)
                    model_index.append(idx)
                    res_tokens1, rewards1, cached1, rm_cached1, llm_logits1, combine_logits1 = self.multiagent_generate(self.LLM_list[idx[0]], self.tokenizer1, prompt_tokens, res_tokens, prompt_llm_list[idx[0]], None, max_val, topk = topk, max_new_token=256, method="greedy", temperature=0.7, chunk_size=5, debug=False, rm_cached=rm_cached1)
                    res_tokens2, rewards2, cached2, rm_cached2, llm_logits2, combine_logits2 = self.multiagent_generate(self.LLM_list[idx[1]], self.tokenizer1, prompt_tokens, res_tokens, prompt_llm_list[idx[1]], None, max_val, topk = topk, max_new_token=256, method="greedy", temperature=0.7, chunk_size=5, debug=False, rm_cached=rm_cached2)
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
                    top_token = torch.tensor([[top_token]], dtype=res_tokens.dtype, device=res_tokens.device)
                    res_tokens = torch.cat([res_tokens, top_token], dim=1)
                    last_id = res_tokens[..., -1]
                    last_decode = self.tokenizer1.decode(last_id)
                    model_index.append([idx, last_decode])
                    #print("model_index:", [idx, last_decode])

            else:
                res_tokens1, rewards1, cached1, rm_cached1, llm_logits1, combine_logits1 = self.multiagent_generate(self.LLM1, self.tokenizer1, prompt_tokens, res_tokens,  prompt_llm_list[0], cached1, max_val, topk=topk, max_new_token=256, method="greedy", temperature=0.7, chunk_size=5, debug=False, rm_cached=rm_cached1)
                #print("tokens1:", tokens1)
                #call llm2
                
                res_tokens2, rewards2, cached2, rm_cached2, llm_logits2, combine_logits2 = self.multiagent_generate(self.LLM2, self.tokenizer1, prompt_tokens, res_tokens,  prompt_llm_list[1], cached2, max_val,  topk=topk, max_new_token=256, method="greedy", temperature=0.7, chunk_size=5, debug=False, rm_cached=rm_cached2)
                
                res_tokens3, rewards3, cached3, rm_cached3, llm_logits3, combine_logits3 = self.multiagent_generate(self.LLM3, self.tokenizer1, prompt_tokens, res_tokens,  prompt_llm_list[2], cached3, max_val, topk=topk, max_new_token=256, method="greedy", temperature=0.7, chunk_size=5, debug=False, rm_cached=rm_cached3)
                
                res_tokens4, rewards4, cached4, rm_cached4, llm_logits4, combine_logits4 = self.multiagent_generate(self.LLM4, self.tokenizer1, prompt_tokens, res_tokens,  prompt_llm_list[3], cached4, max_val, topk=topk, max_new_token=256, method="greedy", temperature=0.7, chunk_size=5, debug=False, rm_cached=rm_cached4)
            #Withou threholding
            thres = 0
            
            
            # elif self.collab == "router":
            #     tokens_list = [tokens1, tokens2, tokens3, tokens4]
            #     idx = torch.argmax(router_scores)
            #     tokens = tokens_list[idx]
            #     model_index.append(idx)
                # if router_scores[0] > router_scores[1]:
                #     tokens = tokens1
                #     model_index.append(0)
                # else:
                #     tokens = tokens2
                #     model_index.append(1)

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
            
                _, candidate_tokens = torch.topk(llm_logits, dim=-1, k=topk)
                #print("candidate_tokens:", candidate_tokens)

                ######
                combine_logits = router_scores[0] * combine_logits1 + router_scores[1] * combine_logits2 + router_scores[2] * combine_logits3 + router_scores[3] * combine_logits4
                #combine_logits = router_scores[0] * combine_logits1 + router_scores[1] * combine_logits2 + router_scores[2] * combine_logits3
                ######


                #print("combine_logits.shape:", combine_logits.shape)
                combine_logits = combine_logits[:, candidate_tokens]
                top_reward, token_index = torch.topk(combine_logits, dim=-1, k=1)
                top_token = candidate_tokens[0][token_index]
                top_token = torch.tensor([[top_token]], dtype=res_tokens.dtype, device=res_tokens.device)
                res_tokens = torch.cat([res_tokens, top_token], dim=1)
                #print("top_token:", top_token)
                #print("tokens.shape:", tokens.shape)
                model_index.append(router_scores)



            elif self.collab == "ours" or self.collab == "collab":
                rewards_list = torch.tensor([rewards1.item(), rewards2.item(), rewards3.item(), rewards4.item()])
                res_tokens_list = [res_tokens1, res_tokens2, res_tokens3, res_tokens4]

                #rewards_list = rewards_list[:-1]
                #tokens_list = tokens_list[:-1]
                if self.number == 1:
                    idx = torch.argmax(rewards_list)
                    weight = torch.softmax(rewards_list, dim=-1)

                    res_tokens = res_tokens_list[idx]
                    last_tokens = [seq[..., -1] for seq in res_tokens_list]
                    if len(set(int(t) for t in last_tokens)) != 1 or True:
                        for i in range(len(res_tokens_list)):
                            temp_tokens = res_tokens_list[i]
                            last_id = temp_tokens[..., -1]
                            last_decode = self.tokenizer1.decode(last_id)
                            print("eachtoken:", [i, last_decode])
                        last_id = res_tokens[..., -1]
                        last_decode = self.tokenizer1.decode(last_id)
                        print("final:", [idx, weight, last_decode])
                        model_index.append([idx, last_decode])
                    #model_index.append(idx)
                elif self.number == 4:
                    
                    rewards_weight = torch.softmax(rewards_list, dim=-1)
                    router_scores = rewards_weight.to("cuda:0")
                    #print("llm_logits3:", llm_logits3)
                    llm_logits3 = llm_logits3.to("cuda:0")
                    llm_logits4 = llm_logits4.to("cuda:0")
                    combine_logits3 = combine_logits3.to("cuda:0")
                    combine_logits4 = combine_logits4.to("cuda:0")

                    #final_logits = combine_logits1 * rewards_weight[0] + combine_logits2 * rewards_weight[1] + combine_logits3 * rewards_weight[2] * combine_logits4 * reward_weight[3]

                    llm_logits = router_scores[0] * llm_logits1 + router_scores[1] * llm_logits2 + router_scores[2] * llm_logits3 + router_scores[3] * llm_logits4
                    ########
                
                    _, candidate_tokens = torch.topk(llm_logits, dim=-1, k=topk)
                    #print("candidate_tokens:", candidate_tokens)

                    ######
                    combine_logits = router_scores[0] * combine_logits1 + router_scores[1] * combine_logits2 + router_scores[2] * combine_logits3 + router_scores[3] * combine_logits4
                    #combine_logits = router_scores[0] * combine_logits1 + router_scores[1] * combine_logits2 + router_scores[2] * combine_logits3
                    ######


                    #print("combine_logits.shape:", combine_logits.shape)
                    combine_logits = combine_logits[:, candidate_tokens]
                    top_reward, token_index = torch.topk(combine_logits, dim=-1, k=1)
                    top_token = candidate_tokens[0][token_index]
                    top_token = torch.tensor([[top_token]], dtype=res_tokens.dtype, device=res_tokens.device)
                    res_tokens = torch.cat([res_tokens, top_token], dim=1)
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
            
            
        
        return torch.cat((prompt_tokens, res_tokens), dim=1), 1, model_index
    
    def multiagent_generate(self, LLM, tokenizer, prompt_tokens, res_tokens, prompt,  cached, max_val, topk=1, max_new_token=256, method="greedy", temperature=0.7, chunk_size=5, debug=False, rm_cached=None):
        weight = 0.
        
        #print("before_token:", tokens)
        prompt_tokens = prompt_tokens.to(LLM.device)
        res_tokens = res_tokens.to(LLM.device)
        tokens = torch.cat((prompt_tokens, res_tokens), dim=1)
        #print("prompt_tokens.shape:", prompt_tokens.shape, res_tokens.shape)
        prompt_text = self.tokenizer1.decode(prompt_tokens[0], skip_special_tokens=True)
        res_text = self.tokenizer1.decode(res_tokens[0], skip_special_tokens=True)
        final_text = prompt.format(prompt = prompt_text, res = res_text)
        #print("final_text:", final_text)
        final_tokens = self.tokenizer1(final_text, return_tensors="pt").input_ids.to(LLM.device)

        #filled_prompt = prompt.format(question=user_question)
        #prompt_tokens = self.tokenizer1(prompt, return_tensors="pt").input_ids.to(LLM.device)
        #final_tokens = torch.cat((prompt_tokens,tokens), dim=1)
        with torch.no_grad():
            if cached is None:
                #print("actually LLM cache is None!")
                mout = LLM(**LLM.prepare_inputs_for_generation(input_ids=final_tokens, attention_mask=create_attention_mask(final_tokens.shape[1], final_tokens.shape[0]).to(LLM.device)))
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
                # ).to("cuda:0")
                # print("cache_position:", cache_position)

                mout = LLM(**LLM.prepare_inputs_for_generation(input_ids=final_tokens, attention_mask=create_attention_mask(final_tokens.shape[1], final_tokens.shape[0]).to(LLM.device), past_key_values=cached,  use_cache=True))
                cached = mout.past_key_values
                #print("caches is not None")
            #output
            #print("collab_generate:", collab)
            if self.collab == "collab":
                tokens, rewards, rm_cached = self.generate_step(LLM=LLM, mout= mout, input_ids = tokens, prompt_tokens = prompt_tokens, tokenizer = tokenizer, pre_screen_beam_width = topk, weight = weight, max_val = max_val, method = method, temperature = temperature, rm_cached = rm_cached, debug = debug)
            elif self.collab == "ours" or self.collab == "router" or self.collab == "router_weight":
                tokens, rewards, rm_cached, llm_logits, combine_logits = self.generate_step_single(LLM=LLM, mout= mout, input_ids = tokens, prompt_tokens=prompt_tokens,  tokenizer = tokenizer, pre_screen_beam_width = topk, weight = weight, max_val = max_val, method = method, temperature = temperature, rm_cached = rm_cached, debug = debug)
            elif self.collab == "args":
                tokens, rewards, rm_cached = self.generate_step_args(LLM=LLM, mout= mout, input_ids = tokens, prompt_tokens=prompt_tokens,  tokenizer = tokenizer, pre_screen_beam_width = topk, weight = weight, max_val = max_val, method = method, temperature = temperature, rm_cached = rm_cached, debug = debug)
            del mout
        #tokens = tokens[:, prompt_tokens.shape[1]:]
        #print("after_tokens:", tokens)
        if self.collab == "router_weight" or self.collab == "router" or self.collab == "ours":
            prompt_len = prompt_tokens.shape[1] 
            assert torch.equal(tokens[:, :prompt_len], prompt_tokens), "prefix mismatch!"
            return tokens[:, prompt_tokens.shape[1]:], rewards, cached, rm_cached, llm_logits, combine_logits
        else:
            prompt_len = prompt_tokens.shape[1] 
            assert torch.equal(tokens[:, :prompt_len], prompt_tokens), "prefix mismatch!"
            return tokens[:, prompt_len:], rewards, cached, rm_cached, 1, 1


