import torch
from transformers import RobertaTokenizer, RobertaModel
import numpy as np
from tqdm import tqdm

# === 配置部分 ===
MODEL_DIR = "../download/roberta-base"  # RoBERTa 模型所在文件夹（即包含 config.json 的文件夹）
TXT_PATH = "MEDVQA2019_answers.txt"  # 答案文件路径
OUTPUT_PT = "MEDVQA2019_answers_features.pt"  # 保存为 PyTorch 格式
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# === 1. 加载模型与分词器 ===
tokenizer = RobertaTokenizer.from_pretrained(MODEL_DIR)
model = RobertaModel.from_pretrained(MODEL_DIR).to(DEVICE)
model.eval()

# === 2. 读取答案 ===
with open(TXT_PATH, "r", encoding="utf-8") as f:
    answers = [line.strip() for line in f if line.strip()]

print(f"Loaded {len(answers)} unique answers.")

# === 3. 编码并提取特征 ===
features = []

with torch.no_grad():
    for text in tqdm(answers, desc="Extracting features"):
        inputs = tokenizer(text, return_tensors="pt", truncation=True, padding=True).to(DEVICE)
        outputs = model(**inputs)
        # 使用 [CLS] token 对应的向量作为句子表示
        cls_embedding = outputs.last_hidden_state[:, 0, :].squeeze().cpu()
        features.append(cls_embedding)

# === 4. 保存特征 ===
features_tensor = torch.stack(features)
torch.save(features_tensor, OUTPUT_PT)
print(f"Feature shape: {features_tensor.shape}")
