# predict.py 片段
from transformers import BertForSequenceClassification, BertTokenizer

model = BertForSequenceClassification.from_pretrained("./models/best_model")
tokenizer = BertTokenizer.from_pretrained("./models/best_model")

inputs = tokenizer("这个产品质量不错", return_tensors="pt", padding=True, truncation=True, max_length=256)
outputs = model(**inputs)
pred_id = outputs.logits.argmax(-1).item()
pred_label = model.config.id2label[pred_id]  # ← 直接得到 "产品"
print(pred_label)