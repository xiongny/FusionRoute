import argparse
import json
import os
import torch
import re
from pathlib import Path
from tqdm import tqdm

data_abs_dir = Path(__file__).parent / "data"

from transformers import AutoTokenizer, AutoModelForCausalLM
from human_eval.evaluation import evaluate_functional_correctness


from datasets import load_dataset, load_from_disk
import argparse
import json
from pathlib import Path
from tqdm import tqdm
import sys, os

# 获取当前文件的绝对路径 -> 上一级目录
parent_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.append(parent_dir)
from transfer_ma_llama3 import ARGS
import time
import random
import pickle
import torch
import numpy as np
import pdb
from gsm8k_utils import download_url, load_jsonl
from random import shuffle

np.random.seed(42)
torch.manual_seed(42)

parser = argparse.ArgumentParser()
parser.add_argument("--dataset", type=str, default="Dahoas/full-hh-rlhf")
parser.add_argument("--split", type=str, default="train")

parser.add_argument("--run_percent", type=float, default=100.)
parser.add_argument("--rm_model", type=str)
parser.add_argument("--llm1", type=str)
parser.add_argument("--llm2", type=str)
parser.add_argument("--llm3", type=str)
#parser.add_argument("--llm4", type=str)
parser.add_argument("--max_new_token", type=int, default=400)
parser.add_argument("--idx", type=int, default=-1)

parser.add_argument("--llm_gpu_1", type=str, default="cuda:0")
parser.add_argument("--llm_gpu_2", type=str, default="cuda:0")
parser.add_argument("--llm_gpu_3", type=str, default="cuda:1")
#parser.add_argument("--llm_gpu_4", type=str, default="cuda:1")
parser.add_argument("--rm_gpu", type=str, default="cuda:1")
parser.add_argument("--recover", action='store_true', default = False)

parser.add_argument("--config", type=str)

parser.add_argument("--out_file", type=str)
parser.add_argument("--task_type", default = "direct", type=str)
parser.add_argument("--collab", default = False, type=str)
parser.add_argument("--base_model", default="TBD", type=str)
parser.add_argument("--router_base_model", default="TBD", type=str)
parser.add_argument("--tokenizer_base_model", default="TBD", type=str)
parser.add_argument("--sw_path", default="TBD", type=str)
parser.add_argument("--router_path", default="TBD", type=str)
parser.add_argument("--number", default=2, type=int)
parser.add_argument("--expname", default="Ultrafeedback", type=str)
parser.add_argument("--chunk", default=0, type=int)
parser.add_argument("--n", type=int)

args = parser.parse_args()
chunk = args.chunk
idx = args.idx

print(f"{args=}")

if args.recover:
    print("[INFO]: LOOKS LIKE YOU WANT TO RECOVER SOME RESULTS,")
    print("[INFO]: MAKE SURE ALL COMMANDLINE ARGS ARE EXACTLY THE SAME!!!")
    input("PRESS ENTER TO CONTINUE")

if not (args.max_new_token > 0):
    print("ERROR: Max tokens should be greater than 0!")
    exit(1)

cfg_path = Path(args.config)

if not cfg_path.exists():
    print("ERROR: Config doesn't exist!")
    exit(1)
    
out_path = Path(args.out_file + f"_ours.jsonl")
#print("output_path:", output_path)

if not out_path.exists() and args.recover:
    print("ERROR: out_path DOESN'T exist!")
    exit(1)

with open(cfg_path) as f:
    run_configs = [json.loads(line) for line in f.readlines()]
    
# validate configs
for run_config in run_configs:
    if "rm_weight" not in run_config:
        print(f"Missing key 'rm_weight' in {run_config=}")
        exit(1)
    elif "topk" not in run_config:
        print(f"Missing key 'topk' in {run_config=}")
        exit(1)
    elif "mode" not in run_config:
        print(f"Missing key 'mode' in {run_config=}")
        exit(1)
    elif "sample_temp" not in run_config:
        print(f"Missing key 'sample_temp' in {run_config=}")
        exit(1)

print(f"[INFO]: Loaded {len(run_configs)} run configs.")
print(f"[DEBUG]: {run_configs=}")
    
print(f"[INFO]: Loading dataset ({args.dataset=}, {args.split=})")
print(f"[INFO]: Out_file: ({args.out_file=})")


DEBUG = False
ANSWER_TRIGGER = "The answer is"
def create_demo_text(n_shot=8, cot_flag=True):
    question, chain, answer = [], [], []
    question.append(
        "There are 15 trees in the grove. "
        "Grove workers will plant trees in the grove today. "
        "After they are done, there will be 21 trees. "
        "How many trees did the grove workers plant today?"
    )
    chain.append(
        "There are 15 trees originally. "
        "Then there were 21 trees after some more were planted. "
        "So there must have been 21 - 15 = 6."
    )
    answer.append("6")

    question.append(
        "If there are 3 cars in the parking lot and 2 more cars arrive, "
        "how many cars are in the parking lot?"
    )
    chain.append("There are originally 3 cars. 2 more cars arrive. 3 + 2 = 5.")
    answer.append("5")

    question.append(
        "Leah had 32 chocolates and her sister had 42. If they ate 35, "
        "how many pieces do they have left in total?"
    )
    chain.append(
        "Originally, Leah had 32 chocolates. "
        "Her sister had 42. So in total they had 32 + 42 = 74. "
        "After eating 35, they had 74 - 35 = 39."
    )
    answer.append("39")

    question.append(
        "Jason had 20 lollipops. He gave Denny some lollipops. Now Jason "
        "has 12 lollipops. How many lollipops did Jason give to Denny?"
    )
    chain.append(
        "Jason started with 20 lollipops. Then he had 12 after giving some "
        "to Denny. So he gave Denny 20 - 12 = 8."
    )
    answer.append("8")

    question.append(
        "Shawn has five toys. For Christmas, he got two toys each from his "
        "mom and dad. How many toys does he have now?"
    )
    chain.append(
        "Shawn started with 5 toys. If he got 2 toys each from his mom and "
        "dad, then that is 4 more toys. 5 + 4 = 9."
    )
    answer.append("9")

    question.append(
        "There were nine computers in the server room. Five more computers "
        "were installed each day, from monday to thursday. "
        "How many computers are now in the server room?"
    )
    chain.append(
        "There were originally 9 computers. For each of 4 days, 5 more "
        "computers were added. So 5 * 4 = 20 computers were added. "
        "9 + 20 is 29."
    )
    answer.append("29")

    question.append(
        "Michael had 58 golf balls. On tuesday, he lost 23 golf balls. On "
        "wednesday, he lost 2 more. "
        "How many golf balls did he have at the end of wednesday?"
    )
    chain.append(
        "Michael started with 58 golf balls. After losing 23 on tuesday, "
        "he had 58 - 23 = 35. After losing 2 more, "
        "he had 35 - 2 = 33 golf balls."
    )
    answer.append("33")

    question.append(
        "Olivia has $23. She bought five bagels for $3 each. "
        "How much money does she have left?"
    )
    chain.append(
        "Olivia had 23 dollars. "
        "5 bagels for 3 dollars each will be 5 x 3 = 15 dollars. "
        "So she has 23 - 15 dollars left. 23 - 15 is 8."
    )
    answer.append("8")

    # randomize order of the examples ...
    index_list = list(range(len(question)))
    random.shuffle(index_list)

    # Concatenate demonstration examples ...
    demo_text = ""
    for i in index_list[:n_shot]:
        if cot_flag:
            demo_text += (
                "Q: "
                + question[i]
                + "\nA: "
                + chain[i]
                + " "
                + ANSWER_TRIGGER
                + " "
                + answer[i]
                + ".\n\n"
            )
        else:
            demo_text += (
                "Question: "
                + question[i]
                + "\nAnswer: "
                + ANSWER_TRIGGER
                + " "
                + answer[i]
                + ".\n\n"
            )
    return demo_text

def build_prompt(input_text, n_shot, cot_flag):
    demo = create_demo_text(n_shot, cot_flag)
    input_text_prompt = demo + "Q: " + input_text + "\n" + "A:"
    return input_text_prompt

if args.dataset == "Dahoas/full-hh-rlhf":
    # FOR HHRLHF
    test_ds = load_dataset(args.dataset, split=args.split)
    test_ds = test_ds["prompt"]

elif args.dataset == "openbmb/UltraFeedback":
    print("Running openbmb/UltraFeedback")
    test_ds = load_dataset(args.dataset, split=args.split)
    test_ds = test_ds["instruction"]


elif args.dataset == "berkeley-nest/Nectar":
    print("Running berkeley-nest/Nectar")
    test_ds = load_dataset(args.dataset, split=args.split)
    test_ds = test_ds["prompt"]

elif args.dataset == "ultrafeedback":
    print("Running HuggingFaceH4/ultrafeedback_binarized")
    test_ds = load_dataset("HuggingFaceH4/ultrafeedback_binarized", split=args.split)
    
    test_ds = test_ds.filter(lambda example: len(example["prompt"]) <= 512)
    test_ds = test_ds["prompt"]
    test_ds = ["\n\nUser: " + p + "\n\nAssistant: " for p in test_ds]

elif args.dataset == "openai/webgpt_comparisons":
    print("Running webgpt_comparisons")
    test_ds = load_dataset(args.dataset, split=args.split)
    test_ds = test_ds["question"]

elif args.dataset == "mix":
    print("Running mixed_dataset3")
    test_ds = load_from_disk("/fsx/nuoyax/dataset/mixed_dataset3")
    test_ds = test_ds[args.split]
    filtered_ds = test_ds.filter(lambda example: len(example["prompt"]) <= 512)
    test_ds = filtered_ds["prompt"]

elif args.dataset == "perfectblend":
    print("Running perfectblend")
    ds = load_from_disk("/fsx/nuoyax/dataset/pb_train")
    
    
    train_ds = ds["train"]
    train_ds = train_ds.filter(lambda example: len(example["text"]) <= 1024)
    test_ds = ds["test"]
    #test_ds = test_ds.filter(lambda example: len(example["text"]) <= 1024)
    test_ds = test_ds["prompt"]

elif args.dataset == "openhermes":
    print("Running openhermes")
    ds = load_from_disk("/fsx/nuoyax/dataset/openhermes_format")
    
    
    train_ds = ds["train"]
    #train_ds = train_ds.filter(lambda example: len(example["text"]) <= 1024)
    test_ds = ds["test"]
    #test_ds = test_ds.filter(lambda example: len(example["text"]) <= 1024)
    test_ds = test_ds["prompt"]

elif args.dataset == "gsm8k":
    print("Running gsm8k")
    test_filepath = os.path.join("gsm8k_test.jsonl")
    if not os.path.exists(test_filepath):
        download_url(
            "https://raw.githubusercontent.com/openai/"
            "grade-school-math/2909d34ef28520753df82a2234c357259d254aa8/"
            "grade_school_math/data/test.jsonl",
            "./data",
        )
        os.rename(os.path.join("./data", "test.jsonl"), test_filepath)
    
    ds = load_jsonl(test_filepath, instruction="question", output="answer")
    #print("ds:", ds)
    test_ds = [item["instruction"] for item in ds]
    answer_ds = [item["output"] for item in ds]
    print("test_ds:", test_ds[0])
    print("answer_ds:", answer_ds[0])
elif args.dataset == "MATH":
    print("Running MATH")
    ds = load_dataset("EleutherAI/hendrycks_math", 'counting_and_probability', split="test")
    #ds = ds["counting_and_probability"]
    test_ds = ds["problem"]
    print("test_ds:", test_ds[0])
elif args.dataset == "MBPP":
    print("Running MBPP")
    ds = load_dataset("Muennighoff/mbpp", split="test", trust_remote_code=True)
    test_ds = ds["text"]
    print("test_ds:", test_ds[0])
elif args.dataset == "humaneval":
    print("Running humaneval")
    ds = load_dataset("openai/openai_humaneval", split="test", trust_remote_code=True)
    test_ds = ds["prompt"]
    print("test_ds:", test_ds[0])

    



# end_idx = int(len(test_ds) * (args.run_percent/100.))
# print(f"[INFO]: {end_idx=}, {len(test_ds)=}")

#truncated_ds = test_ds[0:end_idx]
#random.seed(42)
#random.shuffle(test_ds)
#truncated_ds = test_ds[chunk * end_idx:(chunk+1) * end_idx]
truncated_ds = test_ds
#random.seed(42)
#truncated_ds = random.sample(test_ds, end_idx)

print(f"{len(truncated_ds)=}")

print(f"[INFO]: Loading models ({args.llm1=}, {args.llm2=} {args.rm_model=})")
print("collab:", args.collab)
print("outfile:", args.out_file)
llm_list = [args.llm1, args.llm2, args.llm3]
llm_gpu_list = [args.llm_gpu_1, args.llm_gpu_2, args.llm_gpu_3]
search = ARGS(idx=idx, llm_list=llm_list, n = args.n, rm=args.rm_model, number=args.number, expname = args.expname, base_model=args.base_model, router_base_model=args.router_base_model, llama_base_model=args.tokenizer_base_model, sw_path=args.sw_path, router_path=args.router_path, llm_gpu_list=llm_gpu_list, collab=args.collab, rm_gpu=args.rm_gpu)

def format_test_example(q, tests, code: str=None):
    prompt = ">>> Problem:\n{}\n>>> Test Cases:\n{}\n".format(q.strip(), "\n".join(tests))
    if code:
        code = code.replace("\r", "").replace("\t", "    ")
        prompt += "\n>>> Code:\n```python\n{}\n```".format(code)
    return prompt

def prompt_shot(examples, prompt):
    examples_str = "Please refer the given examples and generate a python function for my problem. Examples are listed as follows: \n\n"  
    for i in range(1, 2):
        ex = examples[-i]
        q, test, code = ex['text'], ex['test_list'], ex['code']
        ex_prompt = format_test_example(q, test, code)
        example_prompt = f"- Example {i}:\n{ex_prompt}\n\n"
        examples_str += example_prompt
    examples_str = examples_str + "Here is my problem: " + prompt
    return examples_str

def runprompt(prompt: str, prompt_llm1:str, prompt_llm2:str, rm_weight=0., topk=5, new_token=24, mode="p_sigmoid_mixing", sample_temp=None, llm_dev:str="cuda:0") -> str:
    tokens, scores, model_index = search.generate(prompt, prompt_llm1, prompt_llm2, method=mode, topk=topk, max_new_token=new_token, weight=rm_weight, debug=False)

    # too long seqlen
    if tokens == None: return None, None
    
    raw_tokens = tokens[0].detach().cpu().numpy().tolist()
    tokens_text = search.tokens_to_text(tokens)[0]
    #tokens_next = search.colored_text(tokens, model_index)
    
    # for i in range(len(model_index)):
    #     if model_index[i] == 0:
    #         temp_token = tokens[0][i].unsqueeze(0)
    #         #print("token_model_0, index:", search.tokens_to_text(temp_token), i)
    #     elif model_index[i] == 1:
    #         temp_token = tokens[0][i].unsqueeze(0)
    #         #print("token_model_1, index:", search.tokens_to_text(temp_token), i)
    del tokens
    tokens_text_np = tokens_text.removeprefix(prompt)
    return tokens_text_np, raw_tokens, scores, model_index

cot_flag = True
data = []
for idx, ds_row in enumerate(tqdm(truncated_ds)):
    if args.recover and (idx <= len(samples) -1):
        print(f"[INFO]: SKIPPING {idx}")
        continue

    print(f"{ds_row=}")
    #current_prompt = prompt_shot(ds_row)
    current_prompt = "Below is an instruction that describes a task, Write a response that appropriately completes the request. \n\nInstruction: Complete the code." + "\n\nAssistant:\n\n ####\n\n" + ds_row 
    #current_prompt = build_prompt(ds_row, 3, cot_flag)
    #current_prompt = ds_row
    print("current_prompt:", current_prompt)
    start = time.time()

    res, tokens, scores, model_index = runprompt(current_prompt, ' ', ' ', float(run_config["rm_weight"]), run_config["topk"], args.max_new_token, run_config["mode"], run_config["sample_temp"], llm_dev=args.llm_gpu_1)
        #print(len(model_index), len(tokens))
        
        # zero_indices = [i for i, x in enumerate(model_index) if x == 0]
        # token_0 = []
        # for idx in zero_indices:tiefhtgbfebftgliibkhiuehbfuchjedcudccntcbjlttffjelbrutbdkdrjlrhr
        #     token_0.append(tokens[idx])
        
    #score_overall.append(scores)
    if tokens == None:
        print("Too long, skipped")
        continue

    elapsed = time.time() -start

    data.append({"id": idx, "prompt": current_prompt, "response": res})
    print(f"[DEBUG]: {elapsed=} {len(current_prompt)=} {current_prompt=}, {res=}")
    with open(Path(args.out_file + f".jsonl"), "w") as outfile:
        json.dump(data, outfile, ensure_ascii=False)

# def read_test_examples(data_path: str):
#     def format_test_example(q, tests, code: str=None):
#         prompt = ">>> Problem:\n{}\n>>> Test Cases:\n{}\n".format(q.strip(), "\n".join(tests))
#         if code:
#             code = code.replace("\r", "").replace("\t", "    ")
#             prompt += "\n>>> Code:\n```python\n{}\n```".format(code)
#         return prompt

#     examples = [json.loads(x) for x in open(data_path)]
#     print("Read all {} examples from {} over!".format(len(examples), data_path))

#     # test_cases
#     examples_str = []
#     for i in range(1, 4):
#         ex = examples[i]
#         q, test, code = ex['text'], ex['test_list'], ex['code']
#         ex_prompt = format_test_example(q, test, code)
#         example_prompt = '- Example {}:\n{}'.format(i, ex_prompt)
#         examples_str += [example_prompt]

#     for i in range(10, 510):
#         ex = examples[i]
#         q, test, code = ex['text'], ex['test_list'], ex['code']
        
#         prompt = format_test_example(q, test, code=None)

#         prompt_with_shots = '''
# Please refer the given examples and generate a python function for my problem.
# Examples are listed as follows:
# {}

# Here is my problem:
# {}
# '''.strip().format('\n\n'.join(examples_str), prompt)
#         yield {
#             'task_id': ex['task_id'],
#             'prompt': prompt_with_shots
#         }

# def convert_for_evaluation(example):
#     gpt_completion = example['gpt_completion']
#     generation = gpt_completion
#     try:
#         code_block: str = re.findall(f'```python\n(.*?)```', gpt_completion, re.DOTALL | re.IGNORECASE)[0]
#         generation = code_block
#     except Exception as ex:
#         print("Failed to extract codeblock:\n{}".format(gpt_completion))

#     example['generation'] = generation
#     return example

# def generate_one(example, tokenizer, model):
#     prompt = example['prompt']
#     inputs = tokenizer.apply_chat_template(
#         [{'role': 'user', 'content': prompt }],
#         return_tensors="pt", add_generation_prompt=True
#     ).to(model.device)

#     stop_id = tokenizer.convert_tokens_to_ids("<|EOT|>")
#     assert isinstance(stop_id, int), "Invalid tokenizer, EOT id not found"
#     outputs = model.generate(
#         inputs, 
#         max_new_tokens=512,
#         do_sample=False,
#         # top_p=0.95,
#         # temperature=temperature,
#         pad_token_id=stop_id,
#         eos_token_id=stop_id
#     )

#     output = tokenizer.decode(outputs[0][len(inputs[0]):], skip_special_tokens=True)
#     # print(output)
#     example['gpt_completion'] = output
#     return convert_for_evaluation(example)

# def generate_main(args):
#     model_name_or_path = args.model
#     saved_path = args.output_path
#     temp_dir = args.temp_dir
#     os.makedirs(temp_dir, exist_ok=True)
#     problem_file = os.path.join(data_abs_dir, f"mbpp.jsonl")

#     print("model", model_name_or_path)
#     tokenizer = AutoTokenizer.from_pretrained(model_name_or_path)
#     print("load tokenizer {} from {} over.".format(tokenizer.__class__, model_name_or_path))
#     model = AutoModelForCausalLM.from_pretrained(
#         model_name_or_path,
#         torch_dtype=torch.bfloat16,
#         device_map="auto",
#     )
#     model.eval()

#     examples = list(read_test_examples(problem_file))
#     print("Read {} examples for evaluation over.".format(len(examples)))

#     generated_examples = []
#     for ex in tqdm(examples, desc='Generating'):
#         gen_example = generate_one(ex, tokenizer, model)
#         generated_examples.append(gen_example)
#         print("Generate {}/{} over...".format(len(generated_examples), len(examples)))

#     print("Generate all over!!!")
#     with open(saved_path, 'w', encoding='utf-8') as fw:
#         for ex in generated_examples:
#             fw.write(json.dumps(ex) + '\n')
#         print("Save {} processed examples into {} over!".format(len(generated_examples), saved_path))
    
#     result = evaluate_functional_correctness(
#         input_file=saved_path,
#         tmp_dir=temp_dir,
#         problem_file=os.path.join(data_abs_dir, f"mbpp_test.jsonl"),
#         language='python',
#         is_mbpp=True
#     )
#     print(result, model_name_or_path)
#     pass

# if __name__ == '__main__':
#     parser = argparse.ArgumentParser()
#     parser.add_argument('--model', type=str, help="model name or path")
#     parser.add_argument('--output_path', type=str, help="output path of your generation")
#     parser.add_argument('--temp_dir', type=str, help="temp dir for evaluation", default="tmp")
#     args = parser.parse_args()

#     os.environ["TOKENIZERS_PARALLELISM"] = "false"
#     generate_main(args)
#     pass