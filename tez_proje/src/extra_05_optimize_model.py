import os
import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.optimize import minimize

from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.utils.class_weight import compute_sample_weight
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    cohen_kappa_score,
    confusion_matrix,
    classification_report
)
from xgboost import XGBClassifier, XGBRegressor

RANDOM_STATE = 42

def extract_stylometric_features(df):
    """
    Propaganda diline özgü yapısal/stilometrik öznitelikleri çıkarır:
    - Karakter uzunluğu, kelime sayısı
    - BÜYÜK HARF oranı (bağırma/ajitasyon göstergesi)
    - Ünlem ve soru işareti sayıları
    """
    feats = []
    for txt in df["ocr_text"].fillna(""):
        s = str(txt).strip()
        char_len = len(s)
        words = s.split()
        word_count = len(words)
        alpha_chars = [c for c in s if c.isalpha()]
        upper_ratio = (sum(1 for c in alpha_chars if c.isupper()) / len(alpha_chars)) if alpha_chars else 0.0
        excl_count = s.count("!")
        quest_count = s.count("?")
        feats.append([char_len, word_count, upper_ratio, excl_count, quest_count])
    return np.array(feats, dtype=np.float32)

def discretize_with_thresholds(y_cont, thresholds):
    t0, t1, t2 = sorted(thresholds)
    preds = np.zeros_like(y_cont, dtype=int)
    preds[y_cont >= t0] = 1
    preds[y_cont >= t1] = 2
    preds[y_cont >= t2] = 3
    return preds

def optimize_thresholds(y_true, y_cont):
    """
    Eğitim seti Out-of-Fold (OOF) tahminleri üzerinde QWK'yı maksimize eden
    sıralı kesme eşiklerini (t0, t1, t2) Powell algoritmasıyla bulur.
    """
    def loss_func(thresholds):
        preds = discretize_with_thresholds(y_cont, thresholds)
        return -cohen_kappa_score(y_true, preds, weights="quadratic")

    init_thresholds = [0.5, 1.5, 2.5]
    res = minimize(loss_func, init_thresholds, method="Powell")
    return sorted(res.x)

def evaluate_predictions(y_true, y_pred):
    return {
        "Accuracy": round(accuracy_score(y_true, y_pred), 4),
        "Macro_F1": round(f1_score(y_true, y_pred, average="macro", zero_division=0), 4),
        "Weighted_F1": round(f1_score(y_true, y_pred, average="weighted", zero_division=0), 4),
        "QWK": round(cohen_kappa_score(y_true, y_pred, weights="quadratic"), 4)
    }

def main():
    npz_path = os.path.join("outputs", "multimodal_features.npz")
    csv_path = os.path.join("outputs", "dataset_with_ocr.csv")

    data = np.load(npz_path, allow_pickle=True)
    df = pd.read_csv(csv_path)

    V_img = data["V_image"]      # (950, 512)
    T_txt = data["T_text"]       # (950, 512)
    C_cos = data["C_cosine"]     # (950, 1)
    y = data["y"]                # (950,)
    S_stylo = extract_stylometric_features(df)  # (950, 5)

    # Birebir aynı 80/20 Stratified Split (Adil kıyaslama için)
    indices = np.arange(len(y))
    train_idx, test_idx = train_test_split(
        indices, test_size=0.20, stratify=y, random_state=RANDOM_STATE
    )

    y_train, y_test = y[train_idx], y[test_idx]

    # 1. Sadece Eğitim Seti Üzerinde Öğrenilen Ölçekleme + PCA (Veri sızıntısı yok)
    scaler_v = StandardScaler()
    pca_v = PCA(n_components=48, random_state=RANDOM_STATE)
    V_tr_pca = pca_v.fit_transform(scaler_v.fit_transform(V_img[train_idx]))
    V_te_pca = pca_v.transform(scaler_v.transform(V_img[test_idx]))

    scaler_t = StandardScaler()
    pca_t = PCA(n_components=48, random_state=RANDOM_STATE)
    T_tr_pca = pca_t.fit_transform(scaler_t.fit_transform(T_txt[train_idx]))
    T_te_pca = pca_t.transform(scaler_t.transform(T_txt[test_idx]))

    scaler_s = StandardScaler()
    S_tr_scaled = scaler_s.fit_transform(np.hstack([C_cos[train_idx], S_stylo[train_idx]]))
    S_te_scaled = scaler_s.transform(np.hstack([C_cos[test_idx], S_stylo[test_idx]]))

    # Yeni Kompakt Çok-Modlu Vektör: 48 (Görsel) + 48 (Metin) + 6 (Kosinüs + Stilometri) = 102-d
    X_tr_opt = np.hstack([V_tr_pca, T_tr_pca, S_tr_scaled])
    X_te_opt = np.hstack([V_te_pca, T_te_pca, S_te_scaled])

    print(f"Yeni Kompakt Öznitelik Boyutu: {X_tr_opt.shape[1]} (Varyans Koruma -> Görsel: %{pca_v.explained_variance_ratio_.sum()*100:.1f}, Metin: %{pca_t.explained_variance_ratio_.sum()*100:.1f})")

    # -------------------------------------------------------------------------
    # MODEL A: PCA + Stilometri + Nominal XGBClassifier
    # -------------------------------------------------------------------------
    sw_train = compute_sample_weight("balanced", y_train)
    clf_nom = XGBClassifier(
        n_estimators=250,
        max_depth=3,
        learning_rate=0.04,
        subsample=0.8,
        colsample_bytree=0.7,
        reg_lambda=2.0,
        objective="multi:softprob",
        num_class=4,
        eval_metric="mlogloss",
        random_state=RANDOM_STATE,
        n_jobs=-1
    )
    clf_nom.fit(X_tr_opt, y_train, sample_weight=sw_train)
    preds_nom = clf_nom.predict(X_te_opt)
    res_nom = evaluate_predictions(y_test, preds_nom)
    res_nom["Model"] = "PCA (102-d) + Nominal XGBoost"

    # -------------------------------------------------------------------------
    # MODEL B: PCA + Stilometri + Ordinal XGBRegressor (5-Fold OOF Thresholding)
    # -------------------------------------------------------------------------
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    oof_preds = np.zeros(len(y_train))

    reg_params = dict(
        n_estimators=250,
        max_depth=3,
        learning_rate=0.04,
        subsample=0.8,
        colsample_bytree=0.7,
        reg_lambda=2.0,
        objective="reg:squarederror",
        random_state=RANDOM_STATE,
        n_jobs=-1
    )

    for tr_f, val_f in skf.split(X_tr_opt, y_train):
        reg_fold = XGBRegressor(**reg_params)
        reg_fold.fit(X_tr_opt[tr_f], y_train[tr_f])
        oof_preds[val_f] = reg_fold.predict(X_tr_opt[val_f])

    # Eğitim seti OOF tahminlerinden optimal sıralı eşikleri öğren
    best_thresholds = optimize_thresholds(y_train, oof_preds)
    print(f"Öğrenilen Optimal Sıralı Eşikler (t0, t1, t2): {[round(t, 4) for t in best_thresholds]}")

    # Tüm eğitim seti üzerinde final Ordinal XGBoost eğitimi
    reg_final = XGBRegressor(**reg_params)
    reg_final.fit(X_tr_opt, y_train)
    test_cont_preds = reg_final.predict(X_te_opt)
    preds_ord = discretize_with_thresholds(test_cont_preds, best_thresholds)

    res_ord = evaluate_predictions(y_test, preds_ord)
    res_ord["Model"] = "PCA (102-d) + Ordinal XGBoost (Proposed)"

    # Karşılaştırma Tablosu
    baseline_row = {
        "Model": "Baseline Raw (1025-d) Nominal XGBoost",
        "Accuracy": 0.4526,
        "Macro_F1": 0.3111,
        "Weighted_F1": 0.4211,
        "QWK": 0.2598
    }

    comp_df = pd.DataFrame([baseline_row, res_nom, res_ord])[
        ["Model", "Accuracy", "Macro_F1", "Weighted_F1", "QWK"]
    ]

    print("\n=== MODEL OPTİMİZASYON KARŞILAŞTIRMA TABLOSU ===")
    print(comp_df.to_string(index=False))

    print("\n=== SINIF BAZLI RAPOR (ORDINAL XGBOOST - OPTİMİZE) ===")
    print(classification_report(
        y_test,
        preds_ord,
        target_names=["0: None", "1: Low", "2: Moderate", "3: High"],
        digits=4,
        zero_division=0
    ))

    # Güncellenmiş Confusion Matrix'i kaydet
    cm = confusion_matrix(y_test, preds_ord)
    labels = ["0: None", "1: Low", "2: Moderate", "3: High"]
    plt.figure(figsize=(7, 5.5))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=labels, yticklabels=labels,
        annot_kws={"size": 12, "weight": "bold"}
    )
    plt.title("Confusion Matrix — Optimized Ordinal Multimodal XGBoost", fontsize=12.5, pad=12)
    plt.xlabel("Predicted Propaganda Severity Level", fontsize=11)
    plt.ylabel("Ground-Truth Severity Level", fontsize=11)
    plt.tight_layout()
    plt.savefig(os.path.join("outputs", "confusion_matrix_optimized.png"), dpi=300)
    plt.close()

    comp_df.to_csv(os.path.join("outputs", "table_optimization_comparison.csv"), index=False)
    print("\nOptimize sonuçlar 'outputs/table_optimization_comparison.csv' ve 'confusion_matrix_optimized.png' olarak kaydedildi!")

if __name__ == "__main__":
    main()