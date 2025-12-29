import json
import sys

def convert(input_file, output_file):
    with open(input_file, "r", encoding="utf-8") as f:
        data = json.load(f)

    if not isinstance(data, list):
        raise ValueError("Must be [ {}, {}, ... ]")


    with open(output_file, "w", encoding="utf-8") as f:
        for item in data:
            item.pop("id", None)
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    print(f"Write {output_file}, {len(data)} Lines")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        print("Command: python convert_to_jsonl.py input.json output.jsonl")
    else:
        convert(sys.argv[1], sys.argv[2])
