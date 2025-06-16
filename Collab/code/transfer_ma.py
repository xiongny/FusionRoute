from typing import List
import torch
from torch.nn import functional as F
from tqdm import tqdm
import transformers
from transformers import AutoTokenizer, AutoModelForCausalLM, AutoModelForSequenceClassification, LlamaForCausalLM, LlamaForSequenceClassification
import pdb
import time
import numpy as np
from peft import PeftModel, PeftConfig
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
    def __init__(self, llm1, llm2, rm, llm_gpu_1, llm_gpu_2, collab, rm_gpu="cuda:1", torch_dtype=torch.float16):
       
        self.llm_gpu_1 = llm_gpu_1
        self.llm_gpu_2 = llm_gpu_2
        self.rm_gpu = rm_gpu
        print("Loading LLM...")
        self.LLM1 = AutoModelForCausalLM.from_pretrained(llm1, torch_dtype=torch_dtype).to(llm_gpu_1)
        self.LLM2 = AutoModelForCausalLM.from_pretrained(llm2, torch_dtype=torch_dtype).to(llm_gpu_2)
        print("Eval...")
        self.LLM1.eval()
        self.LLM2.eval()
        print("Loading Tokenizer...")
        self.tokenizer1 = AutoTokenizer.from_pretrained(llm1, padding_side="left")
        self.tokenizer2 = AutoTokenizer.from_pretrained(llm2, padding_side="left")
        assert self.tokenizer1.get_vocab() == self.tokenizer2.get_vocab()
        print("Loading RM...")
        base_model = "argsearch/llama-7b-sft-float32"
        #target reward model
        
        self.collab = collab
        if self.collab == "collab":
            self.RM = AutoModelForSequenceClassification.from_pretrained("argsearch/llama-7b-rm-float32", num_labels=1, torch_dtype=torch_dtype).to(rm_gpu)
        elif self.collab == "ours":
            self.base_model = AutoModelForCausalLM.from_pretrained(base_model)
            peft_config = PeftConfig.from_pretrained(rm)
            self.RM = PeftModel.from_pretrained(self.base_model, rm).to(rm_gpu)
        elif self.collab == "args":
            self.RM = AutoModelForSequenceClassification.from_pretrained("argsearch/llama-7b-sft-float32",num_labels=1, torch_dtype=torch_dtype).to(rm_gpu)
        #self.RM = AutoModelForCausalLM.from_pretrained(rm, torch_dtype=torch_dtype).to(rm_gpu)
        self.reward_tokenizer = AutoTokenizer.from_pretrained(base_model, padding_side="left")
        self.reward_tokenizer.pad_token = self.reward_tokenizer.eos_token
        self.RM.eval()
    
    def get_input_ids(self, prompt: str) -> torch.Tensor:
        tokens = self.tokenizer(prompt, return_tensors="pt").input_ids.to(self.llm_dev)
        return tokens
    
    def tokens_to_text(self, tokens: torch.Tensor) -> List[str]:
        return self.tokenizer1.batch_decode(tokens, skip_special_tokens=True)

    def colored_text(self, tokens: torch.Tensor, token_index: List[int]) -> List[str]:
        colored_text = ""
        print(tokens.shape)
        print(len(token_index))
        for i in range(len(token_index)):
            idx = token_index[i]
            print("tokens[i]:", tokens[0][i], "i:", i)
            new_tokens = tokens[0][i].unsqueeze(0)
            print("newtokens:", new_tokens)
            t = self.tokens_to_text(new_tokens)
            if idx == 0:
                colored_text += "*(" + "".join(t) + ")*" + " "
            elif idx == 1:
                colored_text += "".join(t) + " "  # 红色
            else:
                colored_text += "".join(t) + " "  # 红色
        return colored_text
    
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
        

        rewards = rm_out.logits.flatten().to(self.llm_gpu_1)
        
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
        out_logits = mout.logits[:, -1]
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
        flat_trme = flat_trme[:, prompt_tokens.shape[1]:]
        if RM_classifiction == True:
            
            output = [tokenizer.decode(r) for r in flat_trme]
            
            #print("output:", output)
            
            #print("output:", output)
            texts_tokens = self.reward_tokenizer(output, return_tensors='pt', padding=True)
            for key, value in texts_tokens.items():
                texts_tokens[key] = value.to(self.rm_gpu)
            outputs = self.RM(**texts_tokens)

            rm_out = outputs
        

            rewards = rm_out.logits.flatten().to(self.llm_gpu_1)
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
            outputs.logits = outputs.logits.to(self.llm_gpu_1)
            prescreen_tokens.to(outputs.logits.device)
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
            rewards = rm_out.flatten().to(self.llm_gpu_1)

        
        del rm_out
        #print("rewards:", rewards.shape)
        #print("prescreen_logits:", prescreen_logits.flatten().shape)
        print("rewards, prescreen_logits", rewards, prescreen_logits.flatten())
        new_scores = rewards + prescreen_logits.flatten()
        
        #new_scores = rewards + prescreen_logits.flatten()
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
        
        return new_input_id, new_scores[top_k_ids], rm_cached



    
    def generate(self, prompt, prompt_llm1, prompt_llm2, weight=0., topk=1, max_new_token=128, method="greedy", temperature=0.7, chunk_size=5, debug=False):
        cached1 = None
        cached2 = None
        model_index = []

        print(f"Max new tokens  = {max_new_token}")
        iterator_obj = range(max_new_token)
        if debug: iterator_obj = tqdm(iterator_obj)
        tokens = self.tokenizer1(prompt, return_tensors="pt").input_ids.to("cuda:0")
        
        #prompt_token_llm2 = self.tokenizer1(prompt_llm2, return_tensors="pt").input_ids.to("cuda:0")

        model_index = [-1] * tokens.shape[1]
        tokens1 = tokens
        tokens2 = tokens

        rm_cached1 = None
        rm_cached2 = None
        max_abs =  128

        for i, _ in enumerate(iterator_obj):
            if tokens[:, -1] == self.tokenizer1.eos_token_id:
                break
            #hyper-prarmater
            max_val = 5

            #call llm1
            
            tokens1, rewards1, cached1, rm_cached1 = self.multiagent_generate(self.LLM1, self.tokenizer1, tokens, prompt_llm1, cached1, max_val, topk=topk, max_new_token=128, method="greedy", temperature=0.7, chunk_size=5, debug=False, rm_cached=rm_cached1)
            #print("tokens1:", tokens1)
            #call llm2
            tokens2, rewards2, cached2, rm_cached2 = self.multiagent_generate(self.LLM2, self.tokenizer2, tokens, prompt_llm2, cached2, max_val,  topk=topk, max_new_token=128, method="greedy", temperature=0.7, chunk_size=5, debug=False, rm_cached=rm_cached2)
            
            #Withou threholding
            thres = 0
            single_agent = False
            if single_agent == True:
                tokens = tokens1
                model_index.append(0)
            elif rewards1.item() > rewards2.item() + thres:
                tokens = tokens1
                model_index.append(0)
                
            else:
                tokens = tokens2
                model_index.append(1)
            #print("len:", tokens.shape)
            
            
        
        return tokens, 1, model_index
    
    def multiagent_generate(self, LLM, tokenizer, tokens, prompt,  cached, max_val, topk=1, max_new_token=128, method="greedy", temperature=0.7, chunk_size=5, debug=False, rm_cached=None):
        weight = 0.
        
        #print("before_token:", tokens)
        prompt_tokens = self.tokenizer1(prompt, return_tensors="pt").input_ids.to("cuda:0")
        final_tokens = torch.cat((prompt_tokens,tokens), dim=1)
        with torch.no_grad():
            if cached is None:
                #print("actually LLM cache is None!")
                mout = LLM(**LLM.prepare_inputs_for_generation(input_ids=final_tokens, attention_mask=create_attention_mask(final_tokens.shape[1], final_tokens.shape[0]).to("cuda:0")))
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

                mout = LLM(**LLM.prepare_inputs_for_generation(input_ids=final_tokens, attention_mask=create_attention_mask(final_tokens.shape[1], final_tokens.shape[0]).to("cuda:0"), past_key_values=cached,  use_cache=True))
                cached = mout.past_key_values
                #print("caches is not None")
            #output
            #print("collab_generate:", collab)
            if self.collab == "collab":
                tokens, rewards, rm_cached = self.generate_step(LLM=LLM, mout= mout, input_ids = final_tokens, prompt_tokens = prompt_tokens, tokenizer = tokenizer, pre_screen_beam_width = topk, weight = weight, max_val = max_val, method = method, temperature = temperature, rm_cached = rm_cached, debug = debug)
            elif self.collab == "ours":
                tokens, rewards, rm_cached = self.generate_step_single(LLM=LLM, mout= mout, input_ids = final_tokens, prompt_tokens=prompt_tokens,  tokenizer = tokenizer, pre_screen_beam_width = topk, weight = weight, max_val = max_val, method = method, temperature = temperature, rm_cached = rm_cached, debug = debug)
            elif self.collab == "args":
                tokens, rewards, rm_cached = self.generate_step_args(LLM=LLM, mout= mout, input_ids = final_tokens, prompt_tokens=prompt_tokens,  tokenizer = tokenizer, pre_screen_beam_width = topk, weight = weight, max_val = max_val, method = method, temperature = temperature, rm_cached = rm_cached, debug = debug)
            del mout
        #tokens = tokens[:, prompt_tokens.shape[1]:]
        #print("after_tokens:", tokens)
        return tokens, rewards, cached, rm_cached


