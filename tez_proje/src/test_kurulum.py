import torch
import easyocr
import xgboost
import transformers

print("Tüm kütüphaneler hazır! GPU aktif mi?:", torch.cuda.is_available())
