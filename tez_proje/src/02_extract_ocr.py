import os
import re
import time
import pandas as pd
import easyocr
from difflib import SequenceMatcher

def clean_text(text):
    if not isinstance(text, str):
        return ""
    # Fazla boşlukları ve satır sonlarını tek boşluğa indir
    text = re.sub(r"\s+", " ", text).strip()
    return text

def text_similarity(a, b):
    """
    Ground-Truth metin ile EasyOCR çıktısı arasındaki karakter benzerlik oranını (0-1) ölçer.
    """
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    return SequenceMatcher(None, a.lower(), b.lower()).ratio()

def main():
    input_csv = os.path.join("outputs", "dataset_targets.csv")
    output_csv = os.path.join("outputs", "dataset_with_ocr.csv")

    if not os.path.exists(input_csv):
        raise FileNotFoundError("Önce 01_build.py çalıştırılmalı!")

    df = pd.read_csv(input_csv)
    print(f"Toplam {len(df)} görsel için EasyOCR başlatılıyor (CPU modu)...")
    
    # İngilizce OCR okuyucusunu başlat (ilk çalışmada model ağırlıklarını otomatik indirir)
    reader = easyocr.Reader(["en"], gpu=False, verbose=False)

    ocr_texts = []
    similarities = []
    start_time = time.time()

    for idx, row in df.iterrows():
        img_path = row["image_path"]
        gt_text = clean_text(str(row["gt_text"]))

        try:
            # detail=0 sadece metin bloklarını liste olarak döndürür, paragraph=True satırları birleştirir
            results = reader.readtext(img_path, detail=0, paragraph=True)
            extracted = clean_text(" ".join(results))
        except Exception as e:
            print(f"[Uyarı] {img_path} okunamadı: {e}")
            extracted = ""

        sim = text_similarity(gt_text, extracted)
        ocr_texts.append(extracted)
        similarities.append(round(sim, 4))

        # Her 50 görselde bir ilerleme raporu yazdır
        if (idx + 1) % 50 == 0 or (idx + 1) == len(df):
            elapsed = time.time() - start_time
            avg_per_img = elapsed / (idx + 1)
            remaining = avg_per_img * (len(df) - (idx + 1))
            print(f"[{idx + 1}/{len(df)}] Geçen: {elapsed:.1f}s | Kalan tahmini: {remaining:.1f}s")

    df["ocr_text"] = ocr_texts
    df["ocr_gt_similarity"] = similarities

    df.to_csv(output_csv, index=False, encoding="utf-8")

    non_empty_ocr = (df["ocr_text"].str.len() > 0).sum()
    mean_sim = df["ocr_gt_similarity"].mean()

    print("\n--- OCR ÇIKARIM RAPORU ---")
    print(f"Metin tespit edilen görsel sayısı: {non_empty_ocr} / {len(df)} (%{non_empty_ocr/len(df)*100:.2f})")
    print(f"Ortalama OCR - Ground Truth Karakter Benzerliği: {mean_sim:.4f}")
    print(f"Sonuçlar kaydedildi: {output_csv}")

if __name__ == "__main__":
    main()