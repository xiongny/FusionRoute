import json
from PIL import Image, ImageDraw, ImageFont

# ===== CONFIG =====
input_file = "/home/nuoyax/token-level-MAC/Collab/code/result/winrate_final/8Bsft/writemodelindex_pb_0.jsonl"
output_png = "model_index_general_sft.png"

# 颜色映射
COLOR_MAP = {
    0: (230, 57, 70),    # 红
    1: (69, 123, 157),   # 蓝
    2: (60, 179, 113),   # 绿
    "prompt": (0, 0, 0), # 黑色
}

FONT_PATH = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
FONT_SIZE = 28

MAX_WIDTH = 1200
PADDING = 30
LINE_SPACING = 8

# ===== LOAD DATA =====
with open(input_file, "r", encoding="utf-8") as f:
    data = json.load(f)

first_dict = data[14]
prompt_text = first_dict["prompt"]
model_index = first_dict["model_index"]

# 将 prompt 按空格拆开，每个 token 后加一个空格
prompt_tokens = [[ "prompt", tok + " "] for tok in prompt_text.split(" ")]

# 合并 prompt + model_index
all_tokens = prompt_tokens + model_index

# ===== PREP IMAGE =====
font = ImageFont.truetype(FONT_PATH, FONT_SIZE)
img = Image.new("RGB", (MAX_WIDTH, 5000), "white")
draw = ImageDraw.Draw(img)

x = PADDING
y = PADDING
line_height = FONT_SIZE + LINE_SPACING

# ===== DRAW TOKENS =====
for tag, token in all_tokens:
    token = token.replace("\n", " ")  # 去掉换行符
    bbox = draw.textbbox((0,0), token, font=font)
    token_width = bbox[2] - bbox[0]

    # 自动换行
    if x + token_width > MAX_WIDTH - PADDING:
        x = PADDING
        y += line_height

    color = COLOR_MAP.get(tag, (0,0,0))
    draw.text((x, y), token, fill=color, font=font)
    x += token_width

# ===== CROP IMAGE =====
final_height = y + line_height + PADDING
img = img.crop((0, 0, MAX_WIDTH, final_height))

img.save(output_png)
print("Saved to", output_png)
