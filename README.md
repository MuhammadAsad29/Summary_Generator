# Hybrid CNN+RNN T5 Summarizer

This project implements a **hybrid text summarization model** by combining **CNN + RNN (pre-encoder)** with the **T5 Transformer**.  
The model is trained on the [CNN/DailyMail dataset](https://huggingface.co/datasets/cnn_dailymail) and evaluated with **ROUGE metrics**.

## 🚀 Features
- Hybrid architecture: CNN + BiLSTM before T5 encoder.
- Trained with **FP16 mixed precision** for efficiency.
- Implements **learning rate warmup + linear decay**.
- **Checkpoint saving** (last and best model).
- Can generate summaries from:
  - Plain text input
  - Images with text (OCR via Tesseract).

## 📂 Project Structure
```
.
├── t_5_cnn_rnn_summarizer.py   # Training & evaluation script
├── checkpoints/                # Stores last & best checkpoints
├── README.md                   # Project documentation
└── requirements.txt            # Dependencies
```

## ⚙️ Installation
```bash
pip install -r requirements.txt
```

## 🏋️ Training
Run the training script:
```bash
python t_5_cnn_rnn_summarizer.py
```

By default, it trains on **20k–35k samples** of CNN/DailyMail with **15–20 epochs**.  
Checkpoints are saved in the `checkpoints/` folder.

## 📊 Evaluation
The model is evaluated with **ROUGE-1 and ROUGE-L** after each epoch.

Example (after 19 epochs, 35k samples):
```
Epoch 19 Completed | Avg Loss: 2.3254
ROUGE-1: 32.30% | ROUGE-L: 23.69%
```

## 🔍 Testing the Model
You can test the model on **custom text** or **images**:

```python
from PIL import Image
import pytesseract

# Load best checkpoint
cp = torch.load("checkpoints/hybrid_best.pth", map_location=device, weights_only=False)
model.load_state_dict(cp["model_state"])
model.eval()

# Plain text test
article = "The stock market showed strong growth today as ..."
print(model.generate_summary(article))

# Image test (OCR + summary)
img = Image.open("news_article.png")
text = pytesseract.image_to_string(img)
print(model.generate_summary(text))
```

## 📦 Requirements
See `requirements.txt`:
```
torch>=2.0.0
torchvision
torchaudio
transformers>=4.30.0
datasets
evaluate
rouge_score
pytesseract
pillow
```

## 📌 Notes
- Trained using **Google Colab GPU (T4/A100)**.
- To continue training, load from the `last` checkpoint.
- Best checkpoint is saved automatically when ROUGE-L improves.

---
👨‍💻 Developed as part of an **NLP Summarization Project** using PyTorch + HuggingFace.
