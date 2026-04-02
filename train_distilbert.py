import pandas as pd
from sklearn.model_selection import train_test_split
from transformers import DistilBertTokenizerFast, DistilBertForSequenceClassification, Trainer, TrainingArguments
from datasets import Dataset
import torch

# ✅ 1. Load dataset
print("📘 Loading dataset...")
df = pd.read_csv("data/merged_spam_dataset.csv")

# ✅ 2. Clean & prepare labels
print("🧹 Cleaning dataset...")
if 'label' not in df.columns:
    raise ValueError("❌ No 'label' column found in dataset!")

# Map text labels to numeric (if needed)
if df['label'].dtype == object:
    df['label'] = df['label'].str.lower().map({
        'spam': 1, 
        'ham': 0, 
        'not spam': 0, 
        'safe': 0,
        'legit': 0,
        'fraud': 1,
        'scam': 1
    })

# Drop rows with unknown labels
df = df.dropna(subset=['label'])
df["label"] = df["label"].astype(int)

# Keep only relevant columns
df = df[["text", "label"]]
df = df.dropna()

print(f"✅ Clean dataset: {len(df)} samples (labels: {df['label'].nunique()} classes)")

# ✅ 3. Train-test split
train_texts, test_texts, train_labels, test_labels = train_test_split(
    df["text"].tolist(),
    df["label"].tolist(),
    test_size=0.2,
    random_state=42
)
print(f"📊 Train samples: {len(train_texts)}, Test samples: {len(test_texts)}")

# ✅ 4. Tokenizer
print("🧠 Loading tokenizer...")
tokenizer = DistilBertTokenizerFast.from_pretrained("distilbert-base-uncased")

def tokenize(batch):
    return tokenizer(batch["text"], padding=True, truncation=True, max_length=256)

# ✅ 5. Create Dataset objects
train_df = pd.DataFrame({"text": train_texts, "label": train_labels})
test_df = pd.DataFrame({"text": test_texts, "label": test_labels})
train_dataset = Dataset.from_pandas(train_df).map(tokenize, batched=True)
test_dataset = Dataset.from_pandas(test_df).map(tokenize, batched=True)

# ✅ 6. Load model
print("⚙️ Loading DistilBERT model...")
model = DistilBertForSequenceClassification.from_pretrained("distilbert-base-uncased", num_labels=2)

# ✅ 7. Training arguments
training_args = TrainingArguments(
    output_dir="./results",
    num_train_epochs=2,
    per_device_train_batch_size=8,
    per_device_eval_batch_size=8,
    warmup_steps=100,
    weight_decay=0.01,
    logging_dir="./logs",
    logging_steps=50,
    save_strategy="epoch",    # keeps periodic saving
    do_eval=True              # ✅ replaces evaluation_strategy for older versions
)


# ✅ 8. Define Trainer
print("🚀 Starting training...")
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=test_dataset,
    tokenizer=tokenizer
)

# ✅ 9. Train model
trainer.train()

# ✅ 10. Save model
model.save_pretrained("trained_distilbert_spam_model")
tokenizer.save_pretrained("trained_distilbert_spam_model")

print("🎉 Training complete! Model saved to 'trained_distilbert_spam_model/'")


