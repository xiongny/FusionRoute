from transformers import AutoTokenizer, pipeline, AutoModelForSequenceClassification
import hashlib
import torch
# def compute_file_hash(file_path):
#     with open(file_path, "rb") as f:
#         return hashlib.md5(f.read()).hexdigest()

def compare_tokenizers(llama1_model, llama2_model, test_sentence="ChatGPT is amazing!"):
    print("Loading LLaMA 1 tokenizer...")
    tokenizer1 = AutoTokenizer.from_pretrained(llama1_model)

    print("Loading LLaMA 2 tokenizer...")
    tokenizer2 = AutoTokenizer.from_pretrained(llama2_model)

    print(f"\nTest sentence: {test_sentence}")
    tokens1 = tokenizer1.tokenize(test_sentence)
    tokens2 = tokenizer2.tokenize(test_sentence)

    print("\nLLaMA 1 Tokens:", tokens1)
    print("LLaMA 2 Tokens:", tokens2)
    ids1 = tokenizer1.encode(test_sentence, add_special_tokens=False)
    ids2 = tokenizer2.encode(test_sentence, add_special_tokens=False)

    print("\nLLaMA 1 Token IDs:", ids1)
    print("LLaMA 2 Token IDs:", ids2)
    print(len(tokenizer1), len(tokenizer2))

    if ids1 == ids2:
        print("✅ Encoded token IDs are the same.")
    else:
        print("❌ Encoded token IDs are different.")

    vocab = tokenizer1.get_vocab()  # dict: token → ID

    
    id_to_token = {v: k for k, v in vocab.items()}

    
    print("\n Extra token(s):")
    # for i in range(tokenizer1.vocab_size, len(tokenizer1)):
    #     print(f"ID {i}: {id_to_token.get(i, '[NOT FOUND]')}")
    for i in range(tokenizer2.vocab_size, len(tokenizer2)):
        print(f"ID {i}: {id_to_token.get(i, '[NOT FOUND]')}")




    if tokens1 == tokens2:
        print("\n Tokenized output is the same.")
    else:
        print("\n Tokenized output is different.")

    # Check if tokenizer.model is the same
    
if __name__ == "__main__":
    
    compare_tokenizers(
        llama1_model="meta-llama/Llama-3.1-8B-Instruct",
        llama2_model="allenai/Llama-3.1-Tulu-3.1-8B",
        test_sentence="ChatGPT is amazing! I am happy. I am a good person. "
    )
# rm_tokenizer = AutoTokenizer.from_pretrained("weqweasdas/hh_rlhf_rm_open_llama_3b")
  
# rm_pipe = pipeline(
#       "sentiment-analysis",
#       model="weqweasdas/hh_rlhf_rm_open_llama_3b",
#       device="cuda",
#       tokenizer=rm_tokenizer,
#       model_kwargs={"torch_dtype": torch.bfloat16}
#   )

# pipe_kwargs = {
#       "return_all_scores": True,
#       "function_to_apply": "none",
#       "batch_size": 1
#   }

# test_texts = [
#     "###Human: My daughter wants to know how to convert fractions to decimals, but I'm not sure how to explain it. Can you help? ###Assistant: Sure. So one way of converting fractions to decimals is to ask “how many halves are there?” and then write this as a decimal number. But that's a little tricky. Here's a simpler way:  if a fraction is expressed as a/b, then it's decimal equivalent is just a/b * 1.0  So, for example, the decimal equivalent of 1/2 is 1/2 * 1.0 = 0.5.",
#     "###Human: I have fresh whole chicken in my fridge. What dish can I prepare using it that will take me less than an hour to cook? ###Assistant: Are you interested in a quick and easy recipe you can prepare with chicken you have on hand, or something more involved?  In terms of both effort and time, what are you looking for?"]

# # pipe_outputs = rm_pipe(test_texts, **pipe_kwargs)
# # rewards = [output[0]["score"] for output in pipe_outputs]
# # print("rewards:", rewards)

# rm="weqweasdas/hh_rlhf_rm_open_llama_3b"
# RM = AutoModelForSequenceClassification.from_pretrained(rm,num_labels=1, torch_dtype=torch.bfloat16)
# batch = rm_tokenizer(
#     test_texts,
#     padding=True,
#     truncation=True,
#     max_length=256,
#     return_tensors="pt"
# ).to(RM.device)

# # 5. 前向推理（不需要梯度就禁用）
# with torch.no_grad():
#     outputs = RM(**batch)          # SequenceClassifierOutput

# # 6. 取回标量分数
# scores = outputs.logits.squeeze(-1) 

# #outputs = RM(test_texts)
# print("outputs:", scores)


