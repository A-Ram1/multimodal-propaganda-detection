import os
import json
import glob
import pandas as pd
import numpy as np

# 1. Metodolojideki 22 Propaganda Tekniği ve Retorik Şiddet Ağırlıkları (w_k)
TECHNIQUE_WEIGHTS = {
    # Tier 1: Hafif / Retorik Yönlendirme (w_k = 1)
    "Slogans": 1,
    "Repetition": 1,
    "Glittering generalities (Virtue)": 1,
    "Thought-terminating cliché": 1,
    "Thought-terminating cliches": 1,
    "Flag-waving": 1,
    "Appeal to authority": 1,
    "Bandwagon": 1,

    # Tier 2: Orta / Çarpıtma ve Mantık Safsataları (w_k = 2)
    "Loaded Language": 2,
    "Exaggeration/Minimisation": 2,
    "Doubt": 2,
    "Whataboutism": 2,
    "Causal Oversimplification": 2,
    "Obfuscation, Intentional vagueness, Confusion": 2,
    "Straw Man": 2,
    "Red Herring": 2,
    "Misrepresentation of Someone's Position (Straw Man)": 2,
    "Presenting Irrelevant Data (Red Herring)": 2,

    # Tier 3: Yüksek / Şiddetli Manipülasyon ve Kutupsallaştırma (w_k = 3)
    "Name calling/Labeling": 3,
    "Smears": 3,
    "Appeal to fear/prejudice": 3,
    "Appeal to (Strong) Emotions": 3,
    "Black-and-white Fallacy/Dictatorship": 3,
    "Reductio ad hitlerum": 3,
    "Transfer": 3
}

def compute_severity_score(labels, text, alpha=1.25):
    """
    Metodolojideki S_i = alpha * sum(w_k) formülünü hesaplar.
    """
    if not labels:
        return 0.0
    
    base_score = 0
    for lbl in labels:
        # Eşleşmeyen isim varyasyonu olursa varsayılan 2 (orta) ata
        weight = TECHNIQUE_WEIGHTS.get(lbl.strip(), 2)
        base_score += weight

    # Görsel ve metin birlikte varsa çok-modlu etkileşim katsayısı (alpha) uygulanır
    has_text = bool(text and str(text).strip())
    multiplier = alpha if has_text else 1.0
    return round(base_score * multiplier, 4)

def map_to_ordinal(score, q1, q2):
    """
    Sürekli S_i skorunu 4 sıralı hedef sınıfa (0, 1, 2, 3) dönüştürür.
    """
    if score == 0:
        return 0  # Sınıf 0: Propaganda Yok
    elif score <= q1:
        return 1  # Sınıf 1: Düşük Manipülasyon
    elif score <= q2:
        return 2  # Sınıf 2: Orta Manipülasyon
    else:
        return 3  # Sınıf 3: Yüksek Manipülasyon

def main():
    ann_dir = os.path.join("data", "datasets", "propaganda", "defaults", "annotations")
    img_dir = os.path.join("data", "datasets", "propaganda", "defaults", "images")
    os.makedirs("outputs", exist_ok=True)

    # Tüm annotation dosyalarını bul (.jsonl veya .json)
    ann_files = sorted(glob.glob(os.path.join(ann_dir, "*")))
    print(f"Bulunan etiket dosyaları: {[os.path.basename(f) for f in ann_files]}")

    records = []
    seen_ids = set()

    for file_path in ann_files:
        if os.path.isdir(file_path):
            continue
        split_name = os.path.splitext(os.path.basename(file_path))[0]
        with open(file_path, "r", encoding="utf-8") as f:
            content = f.read().strip()
            # Dosya JSON listesi mi yoksa satır satır JSONL mi kontrol et
            if content.startswith("["):
                items = json.loads(content)
            else:
                items = [json.loads(line) for line in content.splitlines() if line.strip()]

            for item in items:
                sample_id = str(item.get("id", ""))
                if sample_id in seen_ids:
                    continue
                seen_ids.add(sample_id)

                img_name = item.get("image", "")
                img_path = os.path.join(img_dir, img_name)
                if not os.path.exists(img_path):
                    continue

                labels = item.get("labels", [])
                gt_text = item.get("text", "")
                s_score = compute_severity_score(labels, gt_text, alpha=1.25)

                records.append({
                    "id": sample_id,
                    "split_origin": split_name,
                    "image_name": img_name,
                    "image_path": img_path,
                    "gt_text": gt_text.replace("\n", " ").strip(),
                    "labels": "|".join(labels),
                    "num_techniques": len(labels),
                    "severity_score": s_score
                })

    df = pd.DataFrame(records)

    # Pozitif (S_i > 0) örneklerin 33. ve 66. yüzdelik (tertile) eşiklerini hesapla
    positive_scores = df[df["severity_score"] > 0]["severity_score"]
    q1 = np.percentile(positive_scores, 33.33)
    q2 = np.percentile(positive_scores, 66.67)

    df["target_level"] = df["severity_score"].apply(lambda s: map_to_ordinal(s, q1, q2))

    out_csv = os.path.join("outputs", "dataset_targets.csv")
    df.to_csv(out_csv, index=False, encoding="utf-8")

    print("\n--- HEDEF DEĞİŞKEN OLUŞTURMA RAPORU ---")
    print(f"Toplam eşleşen görsel-etiket örneği: {len(df)}")
    print(f"Eşik Değerleri -> Q1 (33%): {q1:.2f} | Q2 (66%): {q2:.2f}")
    print("\nSınıf Dağılımı (target_level):")
    print(df["target_level"].value_counts().sort_index())
    print(f"\nTablo başarıyla kaydedildi: {out_csv}")

if __name__ == "__main__":
    main()