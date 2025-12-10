import json

def filter_jsonl(input_file, output_file, max_items=400):
    """
    Read input_file 
    """
    count = 0
    with open(input_file, "r", encoding="utf-8") as f_in, \
         open(output_file, "w", encoding="utf-8") as f_out:

        for line in f_in:
            line = line.strip()
            if not line:
                continue
            data = json.loads(line)

            
            if "instruction_id_list" in data and any(
                "length_constraint" in instr for instr in data["instruction_id_list"]
            ):
                continue

            
            f_out.write(json.dumps(data, ensure_ascii=False) + "\n")
            count += 1
            if count >= max_items:
                break


if __name__ == "__main__":
    input_file = "M-IFEval/data/en_input_data.jsonl"       
    output_file = "M-IFEval/data/en_input_filter.jsonl" 
    filter_jsonl(input_file, output_file)
