import os
import time
import torch
import numpy as np
import pandas as pd
from PIL import Image
from transformers import CLIPProcessor, CLIPModel

def main():
    input_csv = os.path.join("outputs", "dataset_with_ocr.csv")
    output_npz = os.path.join("outputs", "multimodal_features.npz")

    if not os.path.exists(input_csv):
        raise FileNotFoundError("Önce 02_extract_ocr.py çalıştırılmalı!")

    df = pd.read_csv(input_csv)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model_name = "openai/clip-vit-base-patch32"

    print(f"CLIP modeli ({model_name}) yükleniyor... Cihaz: {device}")
    model = CLIPModel.from_pretrained(model_name).to(device)
    processor = CLIPProcessor.from_pretrained(model_name)
    model.eval()

    img_embeds_list = []
    txt_embeds_list = []
    cos_sims_list = []

    batch_size = 32
    total = len(df)
    start_time = time.time()

    with torch.no_grad():
        for start_idx in range(0, total, batch_size):
            end_idx = min(start_idx + batch_size, total)
            batch_df = df.iloc[start_idx:end_idx]

            images = []
            texts = []
            for _, row in batch_df.iterrows():
                # Görseli RGB formatında aç
                img = Image.open(row["image_path"]).convert("RGB")
                images.append(img)
                # OCR metnini al (boşsa boş string)
                txt = str(row["ocr_text"]) if pd.notna(row["ocr_text"]) else ""
                texts.append(txt)

            # CLIP maks 77 token kabul eder (truncation=True ile güvenli kesme)
            inputs = processor(
                text=texts,
                images=images,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=77
            ).to(device)

            outputs = model(**inputs)

            # L2 Normalizasyonu (||v||_2 = 1 ve ||t||_2 = 1)
            img_embeds = outputs.image_embeds
            img_embeds = img_embeds / img_embeds.norm(p=2, dim=-1, keepdim=True)

            txt_embeds = outputs.text_embeds
            txt_embeds = txt_embeds / txt_embeds.norm(p=2, dim=-1, keepdim=True)

            # Çapraz-modlu kosinüs benzerliği: c_i = v_i^T * t_i
            cos_sim = (img_embeds * txt_embeds).sum(dim=-1, keepdim=True)

            img_embeds_list.append(img_embeds.cpu().numpy())
            txt_embeds_list.append(txt_embeds.cpu().numpy())
            cos_sims_list.append(cos_sim.cpu().numpy())

            if end_idx % 160 == 0 or end_idx == total:
                elapsed = time.time() - start_time
                print(f"[{end_idx}/{total}] işlendi | Geçen süre: {elapsed:.1f}s")

    # Tüm batch'leri birleştir
    V = np.vstack(img_embeds_list)       # (950, 512)
    T = np.vstack(txt_embeds_list)       # (950, 512)
    C = np.vstack(cos_sims_list)         # (950, 1)

    # Erken Birleştirme (Early Fusion): X_multimodal = [V || T || C] -> (950, 1025)
    X_multimodal = np.hstack([V, T, C])
    y = df["target_level"].values
    scores = df["severity_score"].values
    ids = df["id"].values

    np.savez_compressed(
        output_npz,
        X_multimodal=X_multimodal,
        V_image=V,
        T_text=T,
        C_cosine=C,
        y=y,
        severity_scores=scores,
        ids=ids
    )

    print("\n--- CLIP ÖZNİTELİK ÇIKARIM RAPORU ---")
    print(f"Görsel Matrisi (V): {V.shape}")
    print(f"Metin Matrisi (T): {T.shape}")
    print(f"Kosinüs Benzerliği (C): {C.shape} | Ortalama c_i: {C.mean():.4f} (Std: {C.std():.4f})")
    print(f"Birleşik Öznitelik Matrisi (X): {X_multimodal.shape}")
    print(f"Matris başarıyla kaydedildi: {output_npz}")

if __name__ == "__main__":
    main()