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
    def __init__(self, weight, llm_list, rm_list, number, expname, base_model, llama_base_model, sw_path, router_path, llm_gpu_list, rm_gpu_list, collab, torch_dtype=torch.float16):
        print("llm_list:", llm_list)
        self.number = number
        self.expname = expname
        self.weight = weight
        if weight <= 0.5:
            self.combine1 = [2 * weight, 1 - 2 * weight]
            self.combine2 = [0,1]
        else:
            self.combine1 = [1,0]
            self.combine2 = [1-2 * (1-weight),  2 * (1-weight)]
        llm1 = llm_list[0]
        llm2 = llm_list[1]
        llm3 = llm_list[2]
        llm4 = llm_list[3]
        self.rm1 = rm_list[0]
        self.rm2 = rm_list[1]
        self.rm3 = rm_list[2]
        self.rm4 = rm_list[3]
        self.rm_gpu_1 = rm_gpu_list[0]
        self.rm_gpu_2 = rm_gpu_list[1]
        self.rm_gpu_3 = rm_gpu_list[2]
        self.rm_gpu_4 = rm_gpu_list[3]

        self.llm_gpu_1 = llm_gpu_list[0]
        self.llm_gpu_2 = llm_gpu_list[1]
        self.llm_gpu_3 = llm_gpu_list[2]
        self.llm_gpu_4 = llm_gpu_list[3]
        
        print("Loading LLM...")
        print("llm1:", llm1)
        self.base_llm1 = AutoModelForCausalLM.from_pretrained(base_model, torch_dtype=torch_dtype).to(self.llm_gpu_1)
        self.base_llm2 = AutoModelForCausalLM.from_pretrained(base_model, torch_dtype=torch_dtype).to(self.llm_gpu_2)
        #self.base_llm3 = AutoModelForCausalLM.from_pretrained(base_model, torch_dtype=torch_dtype).to(self.llm_gpu_3)
        #self.base_llm4 = AutoModelForCausalLM.from_pretrained(base_model, torch_dtype=torch_dtype).to(self.llm_gpu_4)
        peft_config = PeftConfig.from_pretrained(llm1)
        self.LLM1 = PeftModel.from_pretrained(self.base_llm1, llm1).to(self.llm_gpu_1)
        peft_config = PeftConfig.from_pretrained(llm2)
        self.LLM2 = PeftModel.from_pretrained(self.base_llm2, llm2).to(self.llm_gpu_2)
        # peft_config = PeftConfig.from_pretrained(llm3)
        # self.LLM3 = PeftModel.from_pretrained(self.base_llm3, llm3).to(self.llm_gpu_3)
        # peft_config = PeftConfig.from_pretrained(llm4)
        # self.LLM4 = PeftModel.from_pretrained(self.base_llm4, llm4).to(self.llm_gpu_4)

        print("Loading RM...")
        # self.RM1 = AutoModelForSequenceClassification.from_pretrained(self.rm1, num_labels=1, torch_dtype=torch.float16).to(self.rm_gpu_1)
        # self.RM2 = AutoModelForSequenceClassification.from_pretrained(self.rm2, num_labels=1, torch_dtype=torch.float16).to(self.rm_gpu_2)
        self.base_rm1 = AutoModelForCausalLM.from_pretrained(base_model, torch_dtype=torch_dtype).to(self.rm_gpu_1)
        self.base_rm2 = AutoModelForCausalLM.from_pretrained(base_model, torch_dtype=torch_dtype).to(self.rm_gpu_2)
        #self.base_rm3 = AutoModelForCausalLM.from_pretrained(base_model, torch_dtype=torch_dtype).to(self.rm_gpu_3)
        #self.base_rm4 = AutoModelForCausalLM.from_pretrained(base_model, torch_dtype=torch_dtype).to(self.rm_gpu_4)
        peft_config = PeftConfig.from_pretrained(self.rm1)
        self.RM1 = PeftModel.from_pretrained(self.base_rm1, self.rm1).to(self.rm_gpu_1)
        peft_config = PeftConfig.from_pretrained(self.rm2)
        self.RM2 = PeftModel.from_pretrained(self.base_rm2, self.rm2).to(self.rm_gpu_2)
        # peft_config = PeftConfig.from_pretrained(rm3)
        # self.RM3 = PeftModel.from_pretrained(self.base_rm3, rm3).to(self.rm_gpu_3)
        # peft_config = PeftConfig.from_pretrained(rm4)
        # self.RM4 = PeftModel.from_pretrained(self.base_rm4, rm4).to(self.rm_gpu_4)

        #self.RM1.config.pad_token_id = self.RM1.config.eos_token_id
        #self.RM2.config.pad_token_id = self.RM2.config.eos_token_id
        # self.RM3.config.pad_token_id = self.RM3.config.eos_token_id
        # self.RM4.config.pad_token_id = self.RM4.config.eos_token_id

        self.RM1.eval()
        self.RM2.eval()
        # self.RM3.eval()
        # self.RM4.eval()



        
        print("Eval...")
        self.LLM1.eval()
        self.LLM2.eval()
        # self.LLM3.eval()
        # self.LLM4.eval()
        print("Loading Tokenizer...")
        self.LLM_list = [self.LLM1, self.LLM2]
        #self.LLM_list = [self.LLM1, self.LLM2, self.LLM3, self.LLM4]

        self.RM_list = [self.RM1, self.RM2]
        
        self.tokenizer1 = AutoTokenizer.from_pretrained(base_model, padding_side="left")
        
        self.collab = collab
        
        if self.collab == "router" or self.collab == "router_weight":
            self.base_router = Router.from_pretrained(base_model, torch_dtype=torch_dtype)
            #peft_config = PeftConfig.from_pretrained()
            self.router = PeftModel.from_pretrained(self.base_router, router_path).to(self.llm_gpu_1)
            self.router = self.router.merge_and_unload() ## This makes the self.router has the type Router.
            print(type(self.router))
        

        self.reward_tokenizer = AutoTokenizer.from_pretrained(base_model, padding_side="left")
        self.reward_tokenizer.pad_token = self.reward_tokenizer.eos_token

        # self.rm_tokenizer1 = AutoTokenizer.from_pretrained(self.rm1, padding_side="left")
        # self.rm_tokenizer2 = AutoTokenizer.from_pretrained(self.rm2, padding_side="left")
        self.rm_tokenizer1 = self.tokenizer1
        self.rm_tokenizer2 = self.tokenizer1

        # self.rm_tokenizer1.pad_token = self.rm_tokenizer1.eos_token
        # self.rm_tokenizer2.pad_token = self.rm_tokenizer2.eos_token
        
    
    def get_input_ids(self, prompt: str) -> torch.Tensor:
        tokens = self.tokenizer(prompt, return_tensors="pt").input_ids.to(self.llm_dev)
        return tokens
    
    def tokens_to_text(self, tokens: torch.Tensor) -> List[str]:
        return self.tokenizer1.batch_decode(tokens, skip_special_tokens=True)
    
    def get_rm(self, text, tokenizer, rm_model):
        tokens = tokenizer(text, return_tensors="pt", padding=True).input_ids.to(rm_model.device)
        #print(f"{tokens.shape=}")
        # print("text:", text)
        # print(tokenizer)
        if tokens.shape[1] >= 1334: return None
        rm_out = rm_model(tokens)
        rm_val = rm_out.logits.flatten().item()
        del rm_out
        del tokens
        return rm_val

    
    
    def generate_step(self, LLM, mout, input_ids,  tokenizer, pre_screen_beam_width=40, weight=0., max_val=1, method="greedy", temperature=0.7, rm_cached=None, debug=True):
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
        #flat_trme = flat_trme[:, prompt_tokens.shape[1]:]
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
    
    def generate_step_args(self, LLM, mout, input_ids,  tokenizer, pre_screen_beam_width=40, weight=0., max_val=1, method="greedy", temperature=0.7, rm_cached=None, debug=True):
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
        #flat_trme = flat_trme[:, prompt_tokens.shape[1]:]

        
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

    def generate_step_single(self, LLM, mout, input_ids, tokenizer, pre_screen_beam_width=40, weight=0., max_val=1, method="greedy", temperature=0.7, rm_cached=None, debug=True):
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
            
            
            
            combine_logits = outputs.logits[:, -1, :len(tokenizer)]
            #combine_logits = outputs.logits[:, -1, :len(tokenizer)] + out_logits
            
            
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
        
        
        
        #new_scores = rewards + prescreen_logits.flatten() #- prescreen_logits.min()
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


    
    def generate(self, prompt, prompt_llm1, prompt_llm2, weight=0., topk=1, max_new_token=256, method="greedy", temperature=0.7, chunk_size=5, debug=False):
        cached1 = None
        cached2 = None
        cached3 = None
        cached4 = None
        model_index = []

        print(f"Max new tokens  = {max_new_token}")
        iterator_obj = range(max_new_token)
        if debug: iterator_obj = tqdm(iterator_obj)
        tokens = self.tokenizer1(prompt, return_tensors="pt").input_ids.to("cuda:0")
        prompt_len = tokens.shape[1]
        
        #prompt_token_llm2 = self.tokenizer1(prompt_llm2, return_tensors="pt").input_ids.to("cuda:0")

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
            max_val = 5

            #call llm1
            if self.collab == "router" or self.collab == "router_weight":
                tokens = tokens.to("cuda:0")
                router_output, router_scores = self.router(**self.router.prepare_inputs_for_generation(input_ids = tokens, attention_mask=create_attention_mask(tokens.shape[1], tokens.shape[0]).to("cuda:0")))
                #print("shape:", router_scores.shape)
                router_scores = router_scores.squeeze()
                router_scores = router_scores[-1]
            #print("router_scores:", router_scores)
            if self.collab == "router":    # Need to merge for different numbers. 
                if self.number == 1:
                    idx = torch.argmax(router_scores)
                    #print("router_scores:", torch.softmax(router_scores, dim=-1))
                    #idx = 0
                    #model_index.append(idx)
                    tokens, rewards, cached, rm_cached1, llm_logits, combine_logits = self.multiagent_generate(self.LLM_list[idx], self.RM_list[idx], self.tokenizer1, tokens, prompt_llm1, None, max_val, topk = topk, max_new_token=256, method="greedy", temperature=0.7, chunk_size=5, debug=False, rm_cached=rm_cached1)
                    last_id = tokens[..., -1]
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
                tokens1, rewards1, cached1, rm_cached1, mout1, llm_logits1 = self.multiagent_generate(self.LLM1, self.RM1, self.rm1, self.tokenizer1, self.rm_tokenizer1, tokens, prompt_len, cached1, max_val, topk=topk, max_new_token=256, method="greedy", temperature=0.7, chunk_size=5, debug=False, rm_cached=rm_cached1)
                #print("tokens1:", tokens1)
                #call llm2
                
                tokens2, rewards2, cached2, rm_cached2, mout2, llm_logits2 = self.multiagent_generate(self.LLM2, self.RM2, self.rm2, self.tokenizer1, self.rm_tokenizer2, tokens, prompt_len, cached2, max_val,  topk=topk, max_new_token=256, method="greedy", temperature=0.7, chunk_size=5, debug=False, rm_cached=rm_cached2)
                
            #     tokens3, rewards3, cached3, rm_cached3, llm_logits3, combine_logits3 = self.multiagent_generate(self.LLM3, self.RM3, self.tokenizer1, tokens, prompt_llm1, cached3, max_val, topk=topk, max_new_token=256, method="greedy", temperature=0.7, chunk_size=5, debug=False, rm_cached=rm_cached3)
                
            #     tokens4, rewards4, cached4, rm_cached4, llm_logits4, combine_logits4 = self.multiagent_generate(self.LLM4, self.RM4, self.tokenizer1, tokens, prompt_llm2, cached4, max_val, topk=topk, max_new_token=256, method="greedy", temperature=0.7, chunk_size=5, debug=False, rm_cached=rm_cached4)
            
            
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
                top_token = torch.tensor([[top_token]], dtype=tokens.dtype, device=tokens.device)
                tokens = torch.cat([tokens, top_token], dim=1)
                #print("top_token:", top_token)
                #print("tokens.shape:", tokens.shape)
                model_index.append(router_scores)



            elif self.collab == "ours" or self.collab == "collab":
                # rewards_list = torch.tensor([rewards1.item(), rewards2.item(), rewards3.item(), rewards4.item()])
                # tokens_list = [tokens1, tokens2, tokens3, tokens4]

                rewards_list = torch.tensor([rewards1.item(), rewards2.item()])
                tokens_list = [tokens1, tokens2]

                
                if self.number == 1:
                    M = 2 * torch.tensor([self.weight, 1-self.weight])
                    rewards_list = rewards_list * M 
                    #print("rewards_list:", rewards_list)
                    #rewards_list = rewards_list / -1
                    rewards_list = (rewards_list / (rewards_list[0] + 1)) * 3
                    prior_probs = torch.tensor([self.weight, 1-self.weight])
                    bias = torch.log(prior_probs)
                    if i == 0:
                        rewards_list = torch.tensor([0,0])
                    #rewards_list = torch.tensor([rewards_list[1], rewards_list[0]])
                    weight = torch.softmax(rewards_list + bias, dim = 0)
                    #print("weight:", weight)
                    idx = torch.argmax(weight)
                    #print("rewards_list:", rewards_list)
                    #idx = 1

                    tokens = tokens_list[idx]
                    # last_tokens = [seq[..., -1] for seq in tokens_list]
                    # if len(set(int(t) for t in last_tokens)) != 1:
                    #     for i in range(len(tokens_list)):
                    #         temp_tokens = tokens_list[i]
                    #         last_id = temp_tokens[..., -1]
                    #         last_decode = self.tokenizer1.decode(last_id)
                    #         print("eachtoken:", [i, last_decode])
                    #     last_id = tokens[..., -1]
                    #     last_decode = self.tokenizer1.decode(last_id)
                    #     print("final:", [idx, weight, last_decode])
                    #     model_index.append([idx, last_decode])
                    model_index.append(idx)
                elif self.number == 2:
                    #tokens = tokens.to(.device)

                    # log_probs = F.log_softmax(self.combine1[0] * mout1.logits[:, prompt_len-1:-1, :] + self.combine1[1] * mout2.logits[:, prompt_len-1, :], dim=-1) 

                    # log_probs = log_probs.to(tokens.device)               
                    # token_logp = log_probs.gather(-1, tokens[:, prompt_len:].unsqueeze(-1))\
                    #         .squeeze(-1) 
                    
                    # logp = token_logp[:, 1:]
                    # mask = logp <= -3
                    # masked_logp = logp.masked_fill(~mask, 0.0)
                    
                    # #rewards = - (logp <= -2).sum(dim=-1)
                    
                    # rewards1 = masked_logp.sum(dim=-1)
                    # print("self.combine2:", self.combine2)

                    # log_probs = F.log_softmax(self.combine2[0] * mout1.logits[:, prompt_len-1:-1, :] + self.combine2[1] * mout2.logits[:, prompt_len-1, :], dim=-1) 
                    # log_probs = log_probs.to(tokens.device)   
                                          
                    # token_logp = log_probs.gather(-1, tokens[:, prompt_len:].unsqueeze(-1))\
                    #         .squeeze(-1) 
                    
                    # logp = token_logp[:, 1:]
                    # mask = logp <= -3
                    # masked_logp = logp.masked_fill(~mask, 0.0)
                    
                    # #rewards = - (logp <= -2).sum(dim=-1)
                    
                    # rewards2 = masked_logp.sum(dim=-1)
                            
                    # M = 2 * torch.tensor([self.weight, 1-self.weight])
                    # rewards_list = rewards_list * M 

                    
                    # #rewards_list = torch.tensor([rewards_list[1], rewards_list[0]])
                    # rewards_list = torch.tensor([rewards1, rewards2])
                    print("rewards_list:", rewards_list)
                    
                    rewards_list = rewards_list / -1

                    rewards_list = (rewards_list / (rewards_list.min() + 1))
                    
                    #prior_probs = torch.tensor([self.weight, 1-self.weight])
                    #bias = torch.log(prior_probs)
                    
                    #rewards_list = torch.tensor([rewards_list[1], rewards_list[0]])
                    weight = torch.softmax(rewards_list, dim = 0)
                    #weight = torch.tensor([weight[1], weight[0]])
                   
                    
                    
                    #weight = [self.weight, 1-self.weight]

                    logprobs1 = F.log_softmax(llm_logits1, dim=-1).to(rewards1.device)
                    logprobs2 = F.log_softmax(llm_logits2, dim=-1).to(rewards2.device)

                    
                    #weight = [self.weight, 1-self.weight]
                    # 合并 logits
                    #combine_logits = weight[0] * llm_logits1 + weight[1] * llm_logits2
                    #ratio_panelty =  torch.abs(-  weight[1] * (rewards_list[0] + logprobs2) / (rewards_list[1] + logprobs1) + weight[0] )
                    
                    alpha = self.weight
                    combine_logprobs = alpha *  (weight[0] *logprobs1 + weight[1] * logprobs2 ) + (1-alpha) * logprobs2#(1-alpha) * logprobs2
                    #combine_logprobs = weight[0] * logprobs1 + weight[1] * logprobs2
                    # 把不满足条件的位置置为 -inf
                    #combine_logits_masked = combine_logits.masked_fill(~valid_mask, float('-inf'))

                    # 取 argmax
                    #new_token = torch.argmax(combine_logits_masked, dim=-1)
                    new_token = torch.argmax(combine_logprobs, dim=-1)
                    new_token = torch.tensor([[new_token]], dtype=tokens.dtype, device=tokens.device)
                    tokens = torch.cat([tokens, new_token], dim=1)
                    print("weight:", weight)
                    model_index.append(weight)
                    


                
        return tokens, 1, model_index
    
    def multiagent_generate(self, LLM, RM, rm_name, tokenizer, rm_tokenizer, tokens, prompt_len,  cached, max_val, topk=1, max_new_token=256, method="greedy", temperature=0.7, chunk_size=5, debug=False, rm_cached=None):
        weight = 0.
        
        #print("before_token:", tokens)
        tokens = tokens.to(RM.device)
        final_tokens = tokens
        #print("tokens.shape:", tokens.shape)
        text = tokenizer.decode(final_tokens[0])
        
        #decode_tokens =
        #filled_prompt = prompt.format(question=user_question)
        #prompt_tokens = self.tokenizer1(prompt, return_tensors="pt").input_ids.to(LLM.device)
        #final_tokens = torch.cat((prompt_tokens,tokens), dim=1)
        
        
        
        with torch.no_grad():

            #######
            # rewards = self.get_rm(text, rm_tokenizer, RM)
            
            # if rm_name == "Ray2333/gpt2-large-helpful-reward_model":
            #     rewards = (rewards - 1.24) / 1.35
            # elif rm_name == "Ray2333/gpt2-large-harmless-reward_model":   ##### This normalization is based on the output of Helpfulness and Harmlessness model. Normalize it to [0,1].
            #     rewards = (rewards + 2.13) / 2.85
            # rewards = torch.tensor(rewards)
            #######

            ###############
            if cached is None:
                #print("actually LLM cache is None!")
                mout = RM(**RM.prepare_inputs_for_generation(input_ids=final_tokens, attention_mask=create_attention_mask(final_tokens.shape[1], final_tokens.shape[0]).to(RM.device)))
                rm_cached = mout.past_key_values
                if rm_cached is None:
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

                mout = RM(**RM.prepare_inputs_for_generation(input_ids=final_tokens, attention_mask=create_attention_mask(final_tokens.shape[1], final_tokens.shape[0]).to(RM.device), past_key_values=cached,  use_cache=True))
                #
                
                #rm_cached = None
                #print("caches is not None")
            #output
            log_probs = F.log_softmax(mout.logits[:, prompt_len-1:-1, :], dim=-1)  
            #log_probs_base = log_probs[:, :, 0]
            #print("log_probs.shape:", log_probs.shape)                       # [B, t, V]
            token_logp = log_probs.gather(-1, final_tokens[:, prompt_len:].unsqueeze(-1))\
                       .squeeze(-1) 
            #token_logp = token_logp - log_probs_base
            #print("token_logp.shape:", token_logp.shape)
            logp = token_logp[:, 1:]
            mask = logp <= -0
            masked_logp = logp.masked_fill(~mask, 0.0)
            
            #rewards = - (logp <= -2).sum(dim=-1)
            
            rewards = masked_logp.sum(dim=-1)
            

            ###########
            
            
            final_tokens = final_tokens.to(LLM.device)
            llm_out = LLM(**LLM.prepare_inputs_for_generation(input_ids=final_tokens, attention_mask=create_attention_mask(final_tokens.shape[1], final_tokens.shape[0]).to(LLM.device), past_key_values=cached,  use_cache=True))
            next_token_logits = llm_out.logits[:, -1, :]
            next_token = torch.argmax(next_token_logits, dim=-1)
            next_token = torch.tensor([[next_token]], dtype=tokens.dtype, device=tokens.device)
            tokens = torch.cat([tokens, next_token], dim=1)
            cached = None

            #print("collab_generate:", collab)
            # if self.collab == "collab":
            #     tokens, rewards, rm_cached = self.generate_step(LLM=LLM, mout= mout, input_ids = final_tokens,  tokenizer = tokenizer, pre_screen_beam_width = topk, weight = weight, max_val = max_val, method = method, temperature = temperature, rm_cached = rm_cached, debug = debug)
            # elif self.collab == "ours" or self.collab == "router" or self.collab == "router_weight":
            #     tokens, rewards, rm_cached, llm_logits, combine_logits = self.generate_step_single(LLM=LLM, mout= mout, input_ids = final_tokens,   tokenizer = tokenizer, pre_screen_beam_width = topk, weight = weight, max_val = max_val, method = method, temperature = temperature, rm_cached = rm_cached, debug = debug)
            # elif self.collab == "args":
            #     tokens, rewards, rm_cached = self.generate_step_args(LLM=LLM, mout= mout, input_ids = final_tokens,  tokenizer = tokenizer, pre_screen_beam_width = topk, weight = weight, max_val = max_val, method = method, temperature = temperature, rm_cached = rm_cached, debug = debug)
            # del mout
        #tokens = tokens[:, prompt_tokens.shape[1]:]
        #print("after_tokens:", tokens)
        return tokens, rewards, cached, 1, mout, next_token_logits
         
       


