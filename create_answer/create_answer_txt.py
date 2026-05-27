import json
import os
import re
import numpy as np
from tqdm import tqdm
import pyarrow.feather as feather
# === 1. 标准化词汇规则 ===
contractions = {
    "aint": "ain't", "arent": "aren't", "cant": "can't", "couldve": "could've",
    "couldnt": "couldn't", "couldn'tve": "couldn't've", "couldnt've": "couldn't've",
    "didnt": "didn't", "doesnt": "doesn't", "dont": "don't", "hadnt": "hadn't",
    "hadnt've": "hadn't've", "hadn'tve": "hadn't've", "hasnt": "hasn't", "havent": "haven't",
    "hed": "he'd", "hed've": "he'd've", "he'dve": "he'd've", "hes": "he's", "howd": "how'd",
    "howll": "how'll", "hows": "how's", "Id've": "I'd've", "I'dve": "I'd've", "Im": "I'm",
    "Ive": "I've", "isnt": "isn't", "itd": "it'd", "itd've": "it'd've", "it'dve": "it'd've",
    "itll": "it'll", "let's": "let's", "maam": "ma'am", "mightnt": "mightn't",
    "mightnt've": "mightn't've", "mightn'tve": "mightn't've", "mightve": "might've",
    "mustnt": "mustn't", "mustve": "must've", "neednt": "needn't", "notve": "not've",
    "oclock": "o'clock", "oughtnt": "oughtn't", "ow's'at": "'ow's'at", "'ows'at": "'ow's'at",
    "'ow'sat": "'ow's'at", "shant": "shan't", "shed've": "she'd've", "she'dve": "she'd've",
    "she's": "she's", "shouldve": "should've", "shouldnt": "shouldn't", "shouldnt've": "shouldn't've",
    "shouldn'tve": "shouldn't've", "somebody'd": "somebodyd", "somebodyd've": "somebody'd've",
    "somebody'dve": "somebody'd've", "somebodyll": "somebody'll", "somebodys": "somebody's",
    "someoned": "someone'd", "someoned've": "someone'd've", "someone'dve": "someone'd've",
    "someonell": "someone'll", "someones": "someone's", "somethingd": "something'd",
    "somethingd've": "something'd've", "something'dve": "something'd've", "somethingll": "something'll",
    "thats": "that's", "thered": "there'd", "thered've": "there'd've", "there'dve": "there'd've",
    "therere": "there're", "theres": "there's", "theyd": "they'd", "theyd've": "they'd've",
    "they'dve": "they'd've", "theyll": "they'll", "theyre": "they're", "theyve": "they've",
    "twas": "'twas", "wasnt": "wasn't", "wed've": "we'd've", "we'dve": "we'd've", "weve": "we've",
    "werent": "weren't", "whatll": "what'll", "whatre": "what're", "whats": "what's",
    "whatve": "what've", "whens": "when's", "whered": "where'd", "wheres": "where's",
    "whereve": "where've", "whod": "who'd", "whod've": "who'd've", "who'dve": "who'd've",
    "wholl": "who'll", "whos": "who's", "whove": "who've", "whyll": "why'll", "whyre": "why're",
    "whys": "why's", "wont": "won't", "wouldve": "would've", "wouldnt": "wouldn't",
    "wouldnt've": "wouldn't've", "wouldn'tve": "wouldn't've", "yall": "y'all", "yall'll": "y'all'll",
    "y'allll": "y'all'll", "yall'd've": "y'all'd've", "y'alld've": "y'all'd've", "y'all'dve": "y'all'd've",
    "youd": "you'd", "youd've": "you'd've", "you'dve": "you'd've", "youll": "you'll",
    "youre": "you're", "youve": "you've",
}

manual_map = {
    "none": "0", "zero": "0", "one": "1", "two": "2", "three": "3", "four": "4",
    "five": "5", "six": "6", "seven": "7", "eight": "8", "nine": "9", "ten": "10",
}
articles = ["a", "an", "the"]
period_strip = re.compile(r"(?!<=\d)(\.)(?!\d)")
comma_strip = re.compile(r"(\d)(\,)(\d)")
punct = [
    ";", r"/", "[", "]", '"', "{", "}", "(", ")", "=", "+", "\\", "_", "-",
    ">", "<", "@", "`", ",", "?", "!",
]

def normalize_word(token):
    """与 make_arrow_vqa 完全一致的标准化函数"""
    _token = token
    for p in punct:
        if (p + " " in token or " " + p in token) or (re.search(comma_strip, token) is not None):
            _token = _token.replace(p, "")
        else:
            _token = _token.replace(p, " ")
    token = period_strip.sub("", _token, re.UNICODE)

    _token = []
    temp = token.lower().split()
    for word in temp:
        word = manual_map.setdefault(word, word)
        if word not in articles:
            _token.append(word)
    for i, word in enumerate(_token):
        if word in contractions:
            _token[i] = contractions[word]
    token = " ".join(_token)
    token = token.replace(",", "").replace('x ray', 'xray')
    return token

# === 2. 提取答案 ===
def extract_vqa_rad_answers(data_root, output_txt):
    all_answers = []

    for split in ["train", "val", "test"]:
        json_path = os.path.join(data_root, f"{split}set.json")
        if not os.path.exists(json_path):
            print(f"⚠️ 文件不存在：{json_path}")
            continue

        with open(json_path, "r", encoding="utf-8") as f:
            samples = json.load(f)
            for sample in tqdm(samples, desc=f"Processing {split}"):
                ans = sample.get("answer", None)
                if ans is None:
                    continue
                ans = normalize_word(str(ans).lower())
                if ans:
                    all_answers.append(ans)

    unique_answers = sorted(set(all_answers))

    with open(output_txt, "w", encoding="utf-8") as f:
        for ans in unique_answers:
            f.write(ans + "\n")

    print(f"✅ 共提取 {len(unique_answers)} 个唯一答案，已保存至 {output_txt}")

def extract_vqa_slack_answers(data_root, output_txt):
    all_answers = []

    for split in ["train", "validate", "test"]:
        json_path = os.path.join(data_root, f"{split}.json")
        if not os.path.exists(json_path):
            print(f"⚠️ 文件不存在：{json_path}")
            continue

        with open(json_path, "r", encoding="utf-8") as f:
            samples = json.load(f)
            for sample in tqdm(samples, desc=f"Processing {split}"):
                if sample.get("q_lang") != "en":
                    continue
                ans = sample.get("answer", None)
                if ans is None:
                    continue
                ans = normalize_word(str(ans).lower())
                if ans:
                    all_answers.append(ans)

    unique_answers = sorted(set(all_answers))

    with open(output_txt, "w", encoding="utf-8") as f:
        for ans in unique_answers:
            f.write(ans + "\n")

    print(f"✅ 共提取 {len(unique_answers)} 个唯一答案，已保存至 {output_txt}")


def extract_vqa_arrow_answers(data_root, output_txt):
    all_answers = []
    # 正则表达式：匹配引号内的内容（单引号或双引号）
    # 模式说明：'([^']+)' 匹配单引号内的非单引号字符；"([^"]+)" 匹配双引号内的非双引号字符
    pattern = re.compile(r"'([^']+)'|\"([^\"]+)\"")

    for split in ["vqa_medvqa_2019_train", "vqa_medvqa_2019_val", "vqa_medvqa_2019_test"]:
        arrow_path = os.path.join(data_root, f"{split}.arrow")
        if not os.path.exists(arrow_path):
            print(f"⚠️ 文件不存在：{arrow_path}")
            continue

        # 读取arrow文件
        table = feather.read_table(arrow_path)
        # 转换为DataFrame再转字典列表（兼容旧版本PyArrow）
        df = table.to_pandas()
        samples = df.to_dict('records')

        for sample in tqdm(samples, desc=f"Processing {split}"):
            # 提取answers字段
            ans = sample.get("answers", None)
            if ans is None:
                continue

            # 将答案转换为字符串，便于正则匹配
            ans_str = str(ans).lower()
            # 提取所有引号内的内容（忽略引号类型）
            matches = pattern.findall(ans_str)
            # 处理匹配结果（matches是元组列表，取非空值）
            for match in matches:
                # 每个match是('单引号内容', '双引号内容')，取其中非空的那个
                answer = match[0] if match[0] else match[1]
                # 归一化处理
                normalized_ans = normalize_word(answer)
                if normalized_ans:
                    all_answers.append(normalized_ans)

    # 去重并排序
    unique_answers = sorted(set(all_answers))

    # 保存结果
    with open(output_txt, "w", encoding="utf-8") as f:
        for ans in unique_answers:
            f.write(ans + "\n")

    print(f"✅ 共提取 {len(unique_answers)} 个唯一答案，已保存至 {output_txt}")

# === 3. 示例调用 ===
if __name__ == "__main__":
    # extract_vqa_arrow_answers(
    #     data_root="../data/finetune_arrows",
    #     output_txt="./MEDVQA2019_answers.txt"
    # )
    extract_vqa_slack_answers("../data/finetune_data/slack","./slack_answers.txt")
    # arrow_path = "D:/gitee/myvqa/data/vqa_medvqa_2019_train.arrow"
    # table = feather.read_table(arrow_path)
    # print("Arrow文件中的所有字段名：", table.column_names)
