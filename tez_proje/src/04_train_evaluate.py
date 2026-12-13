import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_sample_weight
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    cohen_kappa_score,
    confusion_matrix,
    classification_report
)
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

# Tekrarlanabilirlik (Reproducibility) için sabit tohum
RANDOM_STATE = 42

def get_xgb_model():
    return XGBClassifier(
        n_estimators=250,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_lambda=1.5,
        objective="multi:softprob",
        num_class=4,
        eval_metric="mlogloss",
        random_state=RANDOM_STATE,
        n_jobs=-1
    )

def evaluate_predictions(y_true, y_pred):
    acc = accuracy_score(y_true, y_pred)
    macro_f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
    weighted_f1 = f1_score(y_true, y_pred, average="weighted", zero_division=0)
    qwk = cohen_kappa_score(y_true, y_pred, weights="quadratic")
    return {
        "Accuracy": round(acc, 4),
        "Macro_F1": round(macro_f1, 4),
        "Weighted_F1": round(weighted_f1, 4),
        "QWK": round(qwk, 4)
    }

def plot_confusion_matrix(y_true, y_pred, save_path):
    cm = confusion_matrix(y_true, y_pred)
    labels = ["0: None", "1: Low", "2: Moderate", "3: High"]

    plt.figure(figsize=(7, 5.5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=labels,
        yticklabels=labels,
        cbar=True,
        annot_kws={"size": 12, "weight": "bold"}
    )
    plt.title("Confusion Matrix — Multimodal XGBoost (Early Fusion)", fontsize=13, pad=12)
    plt.xlabel("Predicted Propaganda Severity Level", fontsize=11)
    plt.ylabel("Ground-Truth Severity Level", fontsize=11)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()

def plot_ablation_chart(ablation_df, save_path):
    fig, ax = plt.subplots(figsize=(8, 4.8))
    x = np.arange(len(ablation_df))
    width = 0.25

    ax.bar(x - width, ablation_df["Accuracy"], width, label="Accuracy", color="#4C72B0")
    ax.bar(x, ablation_df["Macro_F1"], width, label="Macro F1-Score", color="#55A868")
    ax.bar(x + width, ablation_df["QWK"], width, label="Quadratic Weighted Kappa (QWK)", color="#C44E52")

    ax.set_ylabel("Score", fontsize=11)
    ax.set_title("Modality Ablation Study (XGBoost Classifier)", fontsize=13, pad=12)
    ax.set_xticks(x)
    ax.set_xticklabels(ablation_df["Modality"], fontsize=10)
    ax.set_ylim(0, 1.0)
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    ax.legend(frameon=True)

    for container in ax.containers:
        ax.bar_label(container, fmt="%.3f", padding=3, fontsize=8.5)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()

def run_alpha_sensitivity(df, X_multimodal, train_idx, test_idx):
    """
    Farklı alpha katsayıları (1.00 - 1.50) altında QWK ve Macro-F1 kararlılığını ölçer.
    """
    alphas = [1.00, 1.15, 1.25, 1.35, 1.50]
    results = []

    # Mevcut skorlardan temel ağırlık toplamını geri elde et (alpha=1.25 ile üretilmişti)
    has_text = df["gt_text"].fillna("").str.strip().str.len() > 0
    base_sum = np.where(has_text, df["severity_score"] / 1.25, df["severity_score"])

    for a in alphas:
        scores_a = np.where(has_text, base_sum * a, base_sum)
        pos_scores = scores_a[scores_a > 0]
        q1 = np.percentile(pos_scores, 33.33)
        q2 = np.percentile(pos_scores, 66.67)

        y_a = np.zeros(len(scores_a), dtype=int)
        y_a[(scores_a > 0) & (scores_a <= q1)] = 1
        y_a[(scores_a > q1) & (scores_a <= q2)] = 2
        y_a[scores_a > q2] = 3

        y_tr, y_te = y_a[train_idx], y_a[test_idx]
        sw = compute_sample_weight("balanced", y_tr)

        clf = get_xgb_model()
        clf.fit(X_multimodal[train_idx], y_tr, sample_weight=sw)
        preds = clf.predict(X_multimodal[test_idx])

        metrics = evaluate_predictions(y_te, preds)
        metrics["Alpha"] = a
        metrics["Q1_Threshold"] = round(q1, 2)
        metrics["Q2_Threshold"] = round(q2, 2)
        results.append(metrics)

    return pd.DataFrame(results)[["Alpha", "Q1_Threshold", "Q2_Threshold", "Accuracy", "Macro_F1", "QWK"]]

def main():
    npz_path = os.path.join("outputs", "multimodal_features.npz")
    csv_path = os.path.join("outputs", "dataset_with_ocr.csv")

    if not os.path.exists(npz_path):
        raise FileNotFoundError("Önce 03_extract_clip.py çalıştırılmalı!")

    data = np.load(npz_path, allow_pickle=True)
    df = pd.read_csv(csv_path)

    X_multi = data["X_multimodal"]   # (950, 1025)
    V_img = data["V_image"]          # (950, 512)
    T_txt = data["T_text"]           # (950, 512)
    y = data["y"]                    # (950,)

    # Stratified 80/20 Train-Test Ayrımı (İndeks bazlı tutarlı bölünme)
    indices = np.arange(len(y))
    train_idx, test_idx = train_test_split(
        indices,
        test_size=0.20,
        stratify=y,
        random_state=RANDOM_STATE
    )

    y_train, y_test = y[train_idx], y[test_idx]
    sample_weights = compute_sample_weight(class_weight="balanced", y=y_train)

    print(f"Eğitim seti boyutu: {len(train_idx)} | Test seti boyutu: {len(test_idx)}")

    # =========================================================================
    # DENEY 1: ABLATION STUDY (Görsel vs. Metin vs. Çok-Modlu Erken Birleştirme)
    # =========================================================================
    modalities = {
        "Visual Only (512-d)": V_img,
        "Text Only (512-d)": T_txt,
        "Multimodal Fusion (1025-d)": X_multi
    }

    ablation_rows = []
    main_y_pred = None

    for mod_name, X_feat in modalities.items():
        clf = get_xgb_model()
        clf.fit(X_feat[train_idx], y_train, sample_weight=sample_weights)
        preds = clf.predict(X_feat[test_idx])

        res = evaluate_predictions(y_test, preds)
        res["Modality"] = mod_name
        ablation_rows.append(res)

        if "Multimodal" in mod_name:
            main_y_pred = preds

    ablation_df = pd.DataFrame(ablation_rows)[["Modality", "Accuracy", "Macro_F1", "Weighted_F1", "QWK"]]
    print("\n=== TABLO 1: MODALITY ABLATION STUDY (XGBOOST) ===")
    print(ablation_df.to_string(index=False))

    print("\n=== SINIF BAZLI DETAYLI RAPOR (MULTIMODAL XGBOOST) ===")
    print(classification_report(
        y_test,
        main_y_pred,
        target_names=["0: None", "1: Low", "2: Moderate", "3: High"],
        digits=4,
        zero_division=0
    ))

    # =========================================================================
    # DENEY 2: SINIFLANDIRICI KIYASLAMASI (1025-d Multimodal Vektörler Üzerinde)
    # =========================================================================
    classifiers = {
        "Logistic Regression": LogisticRegression(max_iter=1000, class_weight="balanced", random_state=RANDOM_STATE),
        "SVM (RBF Kernel)": SVC(kernel="rbf", C=1.5, class_weight="balanced", random_state=RANDOM_STATE),
        "Random Forest": RandomForestClassifier(n_estimators=250, class_weight="balanced", random_state=RANDOM_STATE, n_jobs=-1),
        "XGBoost (Proposed)": get_xgb_model()
    }

    clf_rows = []
    for clf_name, model in classifiers.items():
        if "XGBoost" in clf_name:
            model.fit(X_multi[train_idx], y_train, sample_weight=sample_weights)
        else:
            model.fit(X_multi[train_idx], y_train)
        preds = model.predict(X_multi[test_idx])
        res = evaluate_predictions(y_test, preds)
        res["Classifier"] = clf_name
        clf_rows.append(res)

    clf_df = pd.DataFrame(clf_rows)[["Classifier", "Accuracy", "Macro_F1", "Weighted_F1", "QWK"]]
    print("\n=== TABLO 2: SINIFLANDIRICI KIYASLAMASI (1025-d MULTIMODAL) ===")
    print(clf_df.to_string(index=False))

    # =========================================================================
    # DENEY 3: ALPHA DUYARLILIK ANALİZİ (Sensitivity Analysis)
    # =========================================================================
    alpha_df = run_alpha_sensitivity(df, X_multi, train_idx, test_idx)
    print("\n=== TABLO 3: ALPHA ETKİLEŞİM KATSAYISI DUYARLILIK ANALİZİ ===")
    print(alpha_df.to_string(index=False))

    # Tabloları ve grafikleri kaydet
    ablation_df.to_csv(os.path.join("outputs", "table_ablation.csv"), index=False)
    clf_df.to_csv(os.path.join("outputs", "table_classifiers.csv"), index=False)
    alpha_df.to_csv(os.path.join("outputs", "table_alpha_sensitivity.csv"), index=False)

    plot_confusion_matrix(y_test, main_y_pred, os.path.join("outputs", "confusion_matrix.png"))
    plot_ablation_chart(ablation_df, os.path.join("outputs", "ablation_chart.png"))

    print("\nTüm tablolar (.csv) ve yüksek çözünürlüklü grafikler (.png) 'outputs/' klasörüne kaydedildi!")

if __name__ == "__main__":
    main()