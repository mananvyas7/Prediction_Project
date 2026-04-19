from transformers import AutoTokenizer, AutoModelForSequenceClassification
from scipy.special import softmax
import pandas as pd
from tqdm import tqdm
import torch

# Step 1: Load master dataset
df = pd.read_csv("master_dataset.csv")

# Step 2: Load FinBERT model and tokenizer
model_name = "yiyanghkust/finbert-tone"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForSequenceClassification.from_pretrained(model_name)

# Step 3: Use GPU if available for faster processing
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)

# Step 4: Define sentiment function
def get_finbert_sentiment(text):
    inputs = tokenizer(text, return_tensors="pt", truncation=True, padding=True).to(device)
    with torch.no_grad():
        outputs = model(**inputs)
    scores = softmax(outputs.logits.detach().cpu().numpy()[0])
    return scores[0], scores[1], scores[2]  # Negative, Neutral, Positive

# Step 5: Apply sentiment to headlines
neg, neu, pos = [], [], []
tqdm.pandas(desc="🔍 Analyzing headlines")
for headline in tqdm(df["Event_Headline"].fillna("No Event").astype(str)):
    n, ne, p = get_finbert_sentiment(headline)
    neg.append(n)
    neu.append(ne)
    pos.append(p)

# Step 6: Add new sentiment columns
df["FinBERT_Negative"] = neg
df["FinBERT_Neutral"] = neu
df["FinBERT_Positive"] = pos

# Step 7: Save updated file
df.to_csv("master_dataset_with_finbert.csv", index=False)
print("✅ Done! File saved as master_dataset_with_finbert.csv")
