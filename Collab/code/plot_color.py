from PIL import Image, ImageDraw, ImageFont

# 你的 model_index 数据
#model_index = [[0, "Let"], [0, "'s"], [0, " assume"], [0, " the"], [2, " cost"], [0, " price"], [2, " of"], [0, " the"], [0, " item"], [0, " is"], [2, " $"], [2, "100"], [2, ".\n\n"], [0, "The"], [0, " shop"], [0, "keeper"], [2, " fixes"], [0, " the"], [0, " marked"], [0, " price"], [0, " "], [0, "35"], [0, "%"], [0, " above"], [0, " the"], [2, " cost"], [0, " price"], [2, ","], [0, " so"], [0, " the"], [0, " marked"], [0, " price"], [0, " is"], [2, ":\n"], [1, "$"], [0, "100"], [1, " +"], [2, " ("], [0, "35"], [1, "/"], [0, "100"], [0, ")"], [1, " *"], [0, " $"], [0, "100"], [1, " ="], [2, " $"], [0, "100"], [0, " +"], [0, " $"], [0, "35"], [0, " ="], [2, " $"], [0, "135"], [2, "\n\n"], [0, "The"], [0, " shop"], [0, "keeper"], [2, " allows"], [0, " a"], [0, " "], [0, "20"], [0, "%"], [0, " discount"], [0, " on"], [0, " the"], [0, " marked"], [0, " price"], [0, ","], [0, " so"], [0, " the"], [0, " selling"], [0, " price"], [0, " is"], [0, ":\n"], [0, "$"], [0, "135"], [0, " -"], [0, " ("], [0, "20"], [0, "/"], [0, "100"], [0, ")"], [1, " *"], [0, " $"], [0, "135"], [0, " ="], [0, " $"], [0, "135"], [0, " -"], [0, " $"], [0, "27"], [0, " ="], [0, " $"], [0, "108"], [2, "\n\n"], [0, "The"], [0, " profit"], [1, " is"], [0, " the"], [2, " difference"], [0, " between"], [0, " the"], [0, " selling"], [0, " price"], [0, " and"], [0, " the"], [0, " cost"], [0, " price"], [2, ":\n"], [0, "$"], [0, "108"], [0, " -"], [0, " $"], [0, "100"], [0, " ="], [0, " $"], [0, "8"], [0, "\n\n"], [0, "To"], [2, " find"], [0, " the"], [0, " percentage"], [0, " of"], [0, " gain"], [0, ","], [0, " we"], [0, " divide"], [0, " the"], [0, " profit"], [0, " by"], [0, " the"], [0, " cost"], [0, " price"], [0, " and"], [0, " multiply"], [0, " by"], [0, " "], [0, "100"], [2, ":\n"], [0, "($"], [0, "8"], [0, " /"], [0, " $"], [0, "100"], [0, ")"], [1, " *"], [0, " "], [0, "100"], [0, " ="], [2, " "], [0, "8"], [2, "%\n\n"], [0, "So"], [0, ","], [0, " the"], [0, " shop"], [0, "keeper"], [2, " wants"], [0, " to"], [2, " achieve"], [0, " a"], [0, " "], [0, "8"], [0, "%"], [0, " gain"], [0, "."], [0, " The"], [0, " answer"], [0, " is"], [0, ":"], [0, " "], [0, "8"], [0, "%"], [0, "<|end_of_text|>"]]
#model_index = [[1, "To"], [1, " solve"], [1, " this"], [1, " problem"], [1, ","], [1, " we"], [1, " can"], [1, " use"], [1, " the"], [1, " following"], [1, " steps"], [1, ":\n\n"], [1, "1"], [1, "."], [1, " Create"], [1, " a"], [1, " function"], [1, " to"], [1, " check"], [1, " if"], [1, " a"], [1, " number"], [1, " is"], [1, " prime"], [1, ".\n"], [1, "2"], [1, "."], [1, " Create"], [1, " a"], [1, " function"], [1, " to"], [1, " calculate"], [1, " the"], [1, " factorial"], [1, " of"], [1, " a"], [1, " number"], [1, ".\n"], [1, "3"], [1, "."], [1, " Iterate"], [1, " through"], [1, " the"], [1, " range"], [1, " of"], [1, " "], [1, "1"], [1, " to"], [1, " n"], [1, ","], [1, " and"], [1, " for"], [1, " each"], [1, " number"], [1, ","], [1, " check"], [1, " if"], [1, " it"], [1, " is"], [1, " prime"], [1, "."], [1, " If"], [1, " it"], [1, " is"], [1, ","], [1, " calculate"], [1, " its"], [1, " factorial"], [1, " and"], [1, " add"], [1, " it"], [1, " to"], [1, " the"], [1, " cumulative"], [1, " total"], [1, ".\n\n"], [1, "Here"], [1, " is"], [1, " a"], [1, " Python"], [1, " solution"], [1, ":\n\n"], [1, "```"], [1, "python"], [1, "\n"], [1, "def"], [1, " is"], [1, "_prime"], [1, "(n"], [1, "):\n"], [1, "   "], [1, " if"], [1, " n"], [1, " <="], [1, " "], [1, "1"], [1, ":\n"], [1, "       "], [1, " return"], [1, " False"], [1, "\n"], [1, "   "], [1, " if"], [1, " n"], [1, " =="], [1, " "], [1, "2"], [1, ":\n"], [1, "       "], [1, " return"], [1, " True"], [1, "\n"], [1, "   "], [1, " if"], [1, " n"], [2, " %"], [1, " "], [1, "2"], [1, " =="], [1, " "], [1, "0"], [1, ":\n"], [1, "       "], [1, " return"], [1, " False"], [1, "\n"], [1, "   "], [1, " max"], [1, "_div"], [1, "isor"], [1, " ="], [1, " int"], [1, "(n"], [1, "**"], [1, "0"], [1, "."], [1, "5"], [1, ")"], [1, " +"], [1, " "], [1, "1"], [1, "\n"], [1, "   "], [1, " for"], [1, " d"], [1, " in"], [1, " range"], [1, "("], [1, "3"], [1, ","], [1, " max"], [1, "_div"], [1, "isor"], [1, ","], [1, " "], [0, "2"], [1, "):\n"], [1, "       "], [1, " if"], [1, " n"], [1, " %"], [1, " d"], [1, " =="], [1, " "], [2, "0"], [1, ":\n"], [1, "           "], [1, " return"], [1, " False"], [1, "\n"], [1, "   "], [1, " return"], [1, " True"], [1, "\n\n"], [1, "def"], [1, " factorial"], [1, "(n"], [1, "):\n"], [1, "   "], [1, " if"], [1, " n"], [1, " =="], [1, " "], [1, "0"], [1, ":\n"], [1, "       "], [1, " return"], [1, " "], [1, "1"], [1, "\n"], [1, "   "], [1, " else"], [1, ":\n"], [1, "       "], [1, " return"], [1, " n"], [1, " *"], [1, " factorial"], [1, "(n"], [1, "-"], [1, "1"], [1, ")\n\n"], [1, "def"], [1, " cumulative"], [1, "_factor"], [2, "ial"], [1, "(n"], [1, "):\n"], [1, "   "], [1, " total"], [1, " ="], [1, " "], [1, "0"], [1, "\n"], [1, "   "], [1, " for"], [1, " i"], [1, " in"], [1, " range"], [1, "("], [1, "1"], [2, ","], [1, " n"], [1, "+"], [1, "1"], [1, "):\n"], [1, "       "], [1, " if"], [1, " is"], [1, "_prime"], [1, "(i"], [1, "):\n"], [1, "           "], [1, " total"], [1, " +="], [1, " factorial"], [1, "(i"], [1, ")\n"], [1, "   "], [1, " return"], [1, " total"], [1, "\n\n"], [1, "print"], [1, "(c"], [1, "um"], [1, "ulative"], [1, "_factor"], [1, "ial"], [1, "("], [1, "10"], [1, "))\n"], [1, "``"], [1, "`\n\n"], [1, "This"], [1, " code"], [1, " will"], [1, " print"], [1, " the"], [1, " cumulative"], [1, " total"], [1, " of"], [1, " the"], [1, " factorial"], [1, " values"], [1, " of"], [1, " all"], [1, " prime"], [1, " numbers"], [1, " within"], [1, " the"], [1, " range"], [1, " of"], [1, " "], [1, "1"], [1, " through"], [1, " to"], [1, " and"], [1, " including"], [1, " "], [1, "10"], [1, "."], [1, "<|end_of_text|>"]]
model_index = [[0, "Yes"], [2, ","], [2, " the"], [0, " genre"], [2, " of"], [1, " a"], [0, " book"], [2, " can"], [0, " heavily"], [0, " influence"], [1, " its"], [0, " sales"], [0, " success"], [1, "."], [2, " Different"], [0, " genres"], [2, " appeal"], [1, " to"], [1, " different"], [0, " audiences"], [1, ","], [1, " and"], [2, " readers"], [0, " are"], [0, " more"], [0, " likely"], [1, " to"], [1, " purchase"], [0, " books"], [0, " that"], [1, " align"], [0, " with"], [0, " their"], [0, " interests"], [1, "."], [2, " For"], [2, " example"], [2, ","], [2, " romance"], [0, " novels"], [0, " tend"], [0, " to"], [0, " sell"], [0, " well"], [0, " among"], [0, " women"], [0, ","], [2, " while"], [2, " science"], [0, " fiction"], [2, " and"], [0, " fantasy"], [0, " novels"], [0, " tend"], [0, " to"], [1, " sell"], [0, " well"], [0, " among"], [0, " men"], [2, "."], [2, " Additionally"], [2, ","], [2, " certain"], [0, " genres"], [0, ","], [1, " such"], [1, " as"], [0, " self"], [2, "-help"], [1, " and"], [1, " business"], [1, " books"], [0, ","], [0, " are"], [0, " often"], [0, " purchased"], [0, " by"], [0, " readers"], [0, " who"], [0, " are"], [0, " looking"], [1, " for"], [1, " practical"], [1, " advice"], [0, " or"], [1, " information"], [0, "."], [2, " The"], [0, " genre"], [0, " of"], [1, " a"], [1, " book"], [0, " can"], [1, " also"], [1, " influence"], [1, " its"], [2, " marketing"], [2, " and"], [1, " distribution"], [2, " strategies"], [1, ","], [1, " as"], [1, " publishers"], [0, " and"], [0, " retailers"], [0, " may"], [0, " target"], [0, " specific"], [0, " genres"], [0, " to"], [0, " specific"], [0, " audiences"], [1, "."], [2, " Overall"], [0, ","], [0, " the"], [0, " genre"], [0, " of"], [1, " a"], [0, " book"], [0, " can"], [1, " play"], [1, " a"], [1, " significant"], [1, " role"], [1, " in"], [0, " its"], [0, " sales"], [0, " success"], [2, "."], [2, "<|end_of_text|>"]]

# 定义背景颜色（文字始终黑色）
bg_colors = {
    0: (255, 220, 220),   # 白色
    1: (200, 220, 255),   # 浅蓝色
    2: (220, 255, 220),   # 浅绿色
}

text_color = (0, 0, 0)

# 创建图片
width, height = 500, 1000
image = Image.new("RGB", (width, height), (255, 255, 255))
draw = ImageDraw.Draw(image)

# 字体
font = ImageFont.truetype("DejaVuSans.ttf", 20)

#font = ImageFont.load_default()

# 起始位置
x, y = 10, 10
line_height = 30
margin = 10

for index, token in model_index:
    if token == "\n" or token == ".\n":
        y += line_height
        x = margin
        continue

    # 测量 token 宽高
    w, h = draw.textsize(token, font=font)

    # 换行判断
    if x + w > width - margin:
        y += line_height
        x = margin

    # 画背景框
    draw.rectangle([x, y, x + w, y + h], fill=bg_colors.get(index, (255, 200, 200)))

    # 写黑色文字
    draw.text((x, y), token, fill=text_color, font=font)

    x += w

# 保存图片
image.save("model_index_colored_instruction.png")
print("✅ 图片保存为 model_index_colored_bg_text.png")
