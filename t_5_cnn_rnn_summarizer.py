import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from transformers import T5Tokenizer, T5ForConditionalGeneration, get_linear_schedule_with_warmup
from datasets import load_dataset
from torch.optim import AdamW
from evaluate import load as load_metric
import os

# ================================
# 1. Dataset prep
# ================================
dataset = load_dataset("cnn_dailymail", "3.0.0", split="train[:35000]")  # 20k samples

tokenizer = T5Tokenizer.from_pretrained("t5-small")
MAX_LEN = 256

class SummarizationDataset(torch.utils.data.Dataset):
    def __init__(self, data):
        self.texts = data["article"]
        self.summaries = data["highlights"]

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        source = tokenizer(
            "summarize: " + self.texts[idx],
            truncation=True, padding="max_length", max_length=MAX_LEN, return_tensors="pt"
        )
        target = tokenizer(
            self.summaries[idx],
            truncation=True, padding="max_length", max_length=256, return_tensors="pt"
        )
        labels = target["input_ids"].squeeze()
        labels[labels == tokenizer.pad_token_id] = -100  # ignore pad tokens
        return {
            "input_ids": source["input_ids"].squeeze(),
            "attention_mask": source["attention_mask"].squeeze(),
            "labels": labels,
            "target_text": self.summaries[idx]
        }

train_dataset = SummarizationDataset(dataset)
train_loader = DataLoader(train_dataset, batch_size=8, shuffle=True)  # batch_size = 16

# ================================
# 2. CNN+RNN pre-encoder block
# ================================
class CNNRNNBlock(nn.Module):
    def __init__(self, embed_dim=512, hidden_dim=256):
        super().__init__()
        self.conv = nn.Conv1d(embed_dim, embed_dim, kernel_size=3, padding=1)
        self.relu = nn.ReLU()
        self.lstm = nn.LSTM(embed_dim, hidden_dim, batch_first=True, bidirectional=True)
        self.linear = nn.Linear(hidden_dim * 2, embed_dim)

    def forward(self, x):
        x = x.permute(0, 2, 1)
        x = self.relu(self.conv(x))
        x = x.permute(0, 2, 1)
        out, _ = self.lstm(x)
        return self.linear(out)

# ================================
# 3. Hybrid Model
# ================================
class HybridSummarizer(nn.Module):
    def __init__(self):
        super().__init__()
        self.t5 = T5ForConditionalGeneration.from_pretrained("t5-small")
        self.cnn_rnn = CNNRNNBlock(embed_dim=self.t5.config.d_model)

    def forward(self, input_ids, attention_mask, labels=None):
        embeddings = self.t5.encoder.embed_tokens(input_ids)
        enhanced = self.cnn_rnn(embeddings)
        return self.t5(inputs_embeds=enhanced, attention_mask=attention_mask, labels=labels)

    def generate_summary(self, text, max_len=512):
        inputs = tokenizer("summarize: " + text,
                           return_tensors="pt", truncation=True, max_length=MAX_LEN
                          ).to(next(self.parameters()).device)
        embeddings = self.t5.encoder.embed_tokens(inputs["input_ids"])
        enhanced = self.cnn_rnn(embeddings)
        enc_out = self.t5.encoder(inputs_embeds=enhanced, attention_mask=inputs["attention_mask"])
        output_ids = self.t5.generate(encoder_outputs=enc_out,
                                      attention_mask=inputs["attention_mask"],
                                      max_length=max_len)
        return tokenizer.decode(output_ids[0], skip_special_tokens=True)

# ================================
# 4. Setup training & scheduler
# ================================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = HybridSummarizer().to(device)
optimizer = AdamW(model.parameters(), lr=1e-4)  # LR = 1e-4

rouge = load_metric("rouge")
num_epochs = 20  # 15 epochs
total_steps = len(train_loader) * num_epochs
warmup_steps = int(0.1 * total_steps)  # 10% warmup
scheduler = get_linear_schedule_with_warmup(optimizer, warmup_steps, total_steps)

# FP16 mixed precision
scaler = torch.cuda.amp.GradScaler()

# Checkpoint setup
ckpt_dir = "checkpoints"
os.makedirs(ckpt_dir, exist_ok=True)
last_ckpt_path = os.path.join(ckpt_dir, "hybrid_last.pth")
best_ckpt_path = os.path.join(ckpt_dir, "hybrid_best.pth")

best_rougeL = 0.0
start_epoch = 0

if os.path.exists(last_ckpt_path):
    with torch.serialization.safe_globals([torch.optim.Adam, torch.optim.lr_scheduler.LambdaLR]):
      cp = torch.load(last_ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(cp["model_state"])
    optimizer.load_state_dict(cp["optimizer_state"])
    scheduler.load_state_dict(cp["scheduler_state"])
    start_epoch = cp["epoch"] + 1
    best_rougeL = cp.get("best_rougeL", 0.0)
    print(f"Resuming from epoch {start_epoch}, best ROUGE-L so far: {best_rougeL:.2f}%")

# ================================
# 5. Training loop
# ================================
for epoch in range(start_epoch, num_epochs):
    model.train()
    total_loss = 0.0
    for i, batch in enumerate(train_loader):
        optimizer.zero_grad()
        with torch.cuda.amp.autocast():  # FP16 context
            outputs = model(
                input_ids=batch["input_ids"].to(device),
                attention_mask=batch["attention_mask"].to(device),
                labels=batch["labels"].to(device)
            )
            loss = outputs.loss
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()

        total_loss += loss.item()
        if i % 100 == 0:
            print(f"[Epoch {epoch}/{num_epochs}] Step {i}/{len(train_loader)}, Loss: {loss.item():.4f}")

    avg_loss = total_loss / len(train_loader)

    # --------------
    # Evaluation on 500 samples
    model.eval()
    preds, refs = [], []
    with torch.no_grad():
        for j in range(500):
            art = dataset[j]["article"]
            preds.append(model.generate_summary(art))
            refs.append(dataset[j]["highlights"])
    scores = rouge.compute(predictions=preds, references=refs, use_stemmer=True)
    rouge1, rougeL = scores["rouge1"] * 100, scores["rougeL"] * 100

    print(f"Epoch {epoch} Completed | Avg Loss: {avg_loss:.4f}")
    print(f"ROUGE-1: {rouge1:.2f}% | ROUGE-L: {rougeL:.2f}%")

    # Save checkpoints
    torch.save({
        "epoch": epoch,
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "scheduler_state": scheduler.state_dict(),
        "best_rougeL": best_rougeL
    }, last_ckpt_path)

    if rougeL > best_rougeL:
        best_rougeL = rougeL
        torch.save({
            "epoch": epoch,
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "scheduler_state": scheduler.state_dict(),
            "best_rougeL": best_rougeL
        }, best_ckpt_path)
        print(f"🎉 New best model with ROUGE-L: {best_rougeL:.2f}% saved.")

print("Training complete!")

# ================================
# 6. Inference example
# ================================
sample = dataset[0]["article"]
print("Article excerpt:\n", sample[:300], "...\n")
print("Summary:\n", model.generate_summary(sample))
