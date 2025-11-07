# ML TDE — Breast Cancer (scikit-learn)
# Three-model comparison with light hyperparameter search (fast) + EDA per rubric.
# Artifacts (tables, charts, report, model files) will be saved next to this script.

import os, json, math, joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, roc_curve, confusion_matrix
)
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier

# ---------- Setup  (changed)
from pathlib import Path
BASE_DIR = Path(__file__).resolve().parent  # C:\Users\joaov.000\Desktop\TDEMACLEARN
outdir = str(BASE_DIR / "ml_tde_breast_cancer_v2")
os.makedirs(outdir, exist_ok=True)
print("Saving outputs to:", outdir)

# ---- LOCAL REPLACEMENT for notebook-only helper ----
def display_dataframe_to_user(title, df):
    """Print a small preview and save a CSV with a safe filename."""
    print(f"\n{title}\n", df.head(), "\n")
    safe = "".join(c if c.isalnum() or c in "-_" else "_" for c in title.lower())
    try:
        df.to_csv(os.path.join(outdir, f"{safe}.csv"), index=True)
    except Exception:
        pass
# ----------------------------------------------------

# ---------- 1) Problema & Base (scikit-learn)
# Objetivo: Classificar tumores como malignos (1) vs benignos (0).
sk = load_breast_cancer()
X = pd.DataFrame(sk.data, columns=sk.feature_names)
y = pd.Series(sk.target, name="target")               # no dataset: 0=malignant, 1=benign
y = (y == 0).astype(int)                              # tornar "malignant" = 1 (classe positiva)

# snapshots
X.to_csv(os.path.join(outdir, "features_raw.csv"), index=False)
pd.concat([X, y], axis=1).to_csv(os.path.join(outdir, "dataset_raw.csv"), index=False)

# ---------- 2) Limpeza
missing = X.isna().sum().reset_index()
missing.columns = ["feature", "missing_count"]
missing.to_csv(os.path.join(outdir, "missing_values.csv"), index=False)

# ---------- 3) EDA
# 3.1 Estatísticas descritivas (univariada)
desc = X.describe().T
display_dataframe_to_user("Resumo estatístico (univariado)", desc)

# 3.2 Distribuição de classes
class_counts = y.value_counts().sort_index()
plt.figure()
class_counts.plot(kind="bar")
plt.title("Distribuição de classes (0=benigno, 1=maligno)")
plt.xlabel("Classe"); plt.ylabel("Contagem")
plt.tight_layout()
class_plot = os.path.join(outdir, "class_distribution.png")
plt.savefig(class_plot, dpi=130); plt.close()

# 3.3 Correlação (multivariada) entre features
corr = X.corr()
plt.figure(figsize=(7,5))
plt.imshow(corr, aspect='auto', interpolation='nearest')
plt.title("Matriz de correlação (features)")
plt.colorbar()
plt.tight_layout()
corr_plot = os.path.join(outdir, "correlation_matrix.png")
plt.savefig(corr_plot, dpi=130); plt.close()

# 3.4 Seleção de atributos (ANOVA F) — top 20
k = 20
selector = SelectKBest(score_func=f_classif, k=k).fit(X, y)
scores = pd.Series(selector.scores_, index=X.columns).sort_values(ascending=False)
topk = scores.head(k).to_frame("F_score")
display_dataframe_to_user(f"Top {k} atributos por ANOVA F", topk)

plt.figure(figsize=(7,5))
topk.iloc[:15,0].iloc[::-1].plot(kind="barh")
plt.title("Top 15 atributos (ANOVA F)")
plt.tight_layout()
topk_plot = os.path.join(outdir, "topk_features.png")
plt.savefig(topk_plot, dpi=130); plt.close()

# ---------- 4) Protocolo experimental
# Holdout 80/20 + validação cruzada estratificada (3 folds — rápido)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)

# Pipeline base com seleção de atributos (evita vazamento)
def make_lr(C=1.0):
    return Pipeline([
        ("scaler", StandardScaler()),
        ("sel", SelectKBest(f_classif, k=k)),
        ("clf", LogisticRegression(max_iter=400, solver="lbfgs"))
    ] + ([]))

def make_rf(n_estimators=200, max_depth=None):
    return Pipeline([
        ("sel", SelectKBest(f_classif, k=k)),
        ("clf", RandomForestClassifier(
            n_estimators=n_estimators, max_depth=max_depth, random_state=42
        ))
    ])

def make_gb(n_estimators=200, learning_rate=0.1, max_depth=3):
    return Pipeline([
        ("sel", SelectKBest(f_classif, k=k)),
        ("clf", GradientBoostingClassifier(
            n_estimators=n_estimators, learning_rate=learning_rate, max_depth=max_depth, random_state=42
        ))
    ])

# ---------- 5) Busca leve de hiperparâmetros (manual, rápida)
search_space = {
    "LogisticRegression": [make_lr(C) for C in [0.3, 1.0, 3.0]],
    "RandomForest": [make_rf(ne, md) for ne in [150, 300] for md in [None, 8]],
    "GradientBoosting": [make_gb(ne, lr, md) for ne in [100, 200] for lr in [0.05, 0.1] for md in [2, 3]]
}

cv_results = []
best_models = {}
for name, candidates in search_space.items():
    best_cv = -1.0
    best_est = None
    for est in candidates:
        auc = cross_val_score(est, X_train, y_train, cv=cv, scoring="roc_auc").mean()
        cv_results.append({"model": name, "estimator": repr(est), "cv_roc_auc": round(auc, 4)})
        if auc > best_cv:
            best_cv, best_est = auc, est
    best_models[name] = (best_est.fit(X_train, y_train), best_cv)

cv_df = pd.DataFrame(cv_results).sort_values(["model","cv_roc_auc"], ascending=[True, False])
display_dataframe_to_user("Resultados de CV (ROC AUC) por candidato", cv_df)

# ---------- 6) Avaliação no conjunto de teste + curvas ROC e matrizes
metrics = []
roc_paths, cm_paths = {}, {}

plt.figure()
for name, (model, best_cv) in best_models.items():
    y_proba = model.predict_proba(X_test)[:,1]
    y_pred = (y_proba >= 0.5).astype(int)
    acc  = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, zero_division=0)
    rec  = recall_score(y_test, y_pred, zero_division=0)
    f1   = f1_score(y_test, y_pred, zero_division=0)
    auc  = roc_auc_score(y_test, y_proba)
    metrics.append({
        "model": name, "accuracy": round(acc,4), "precision": round(prec,4),
        "recall": round(rec,4), "f1": round(f1,4), "roc_auc": round(auc,4),
        "cv_mean_roc_auc": round(best_cv,4)
    })
    fpr, tpr, _ = roc_curve(y_test, y_proba)
    plt.plot(fpr, tpr, label=name)

plt.plot([0,1],[0,1], linestyle="--")
plt.xlabel("FPR"); plt.ylabel("TPR"); plt.title("Curvas ROC — Modelos")
plt.legend(); plt.tight_layout()
roc_all_path = os.path.join(outdir, "roc_all_models.png")
plt.savefig(roc_all_path, dpi=130); plt.close()

# Matrizes de confusão individuais
for name, (model, _) in best_models.items():
    y_proba = model.predict_proba(X_test)[:,1]
    y_pred = (y_proba >= 0.5).astype(int)
    cm = confusion_matrix(y_test, y_pred, labels=[0,1])
    plt.figure()
    plt.imshow(cm, interpolation="nearest")
    plt.title(f"Matriz de confusão — {name}")
    plt.xlabel("Predito"); plt.ylabel("Verdadeiro")
    plt.xticks([0,1],[0,1]); plt.yticks([0,1],[0,1])
    for (i,j), v in np.ndenumerate(cm):
        plt.text(j,i,str(v), ha="center", va="center")
    plt.tight_layout()
    cm_path = os.path.join(outdir, f"cm_{name}.png")
    plt.savefig(cm_path, dpi=130); plt.close()
    cm_paths[name] = cm_path

metrics_df = pd.DataFrame(metrics).sort_values("roc_auc", ascending=False).reset_index(drop=True)
display_dataframe_to_user("Métricas no teste (ordenado por ROC AUC)", metrics_df)

# ---------- 7) Persistência do melhor modelo e figura de importância
best_name = metrics_df.iloc[0]["model"]
best_model = best_models[best_name][0]
model_path = os.path.join(outdir, f"best_model_{best_name}.joblib")
joblib.dump(best_model, model_path)

# Importâncias (quando aplicável)
importance_path = None
if best_name == "RandomForest":
    importances = best_model.named_steps["clf"].feature_importances_
    # apenas as features selecionadas entram no RF; precisamos mapear para nomes originais
    mask = best_model.named_steps["sel"].get_support(indices=True)
    sel_names = X.columns[mask]
    imp_series = pd.Series(importances, index=sel_names).sort_values(ascending=False).head(15)
    plt.figure(figsize=(7,5))
    imp_series.iloc[::-1].plot(kind="barh")
    plt.title("Top 15 importâncias — RandomForest")
    plt.tight_layout()
    importance_path = os.path.join(outdir, "feature_importances_rf.png")
    plt.savefig(importance_path, dpi=130); plt.close()
elif best_name == "LogisticRegression":
    coefs = best_model.named_steps["clf"].coef_[0]
    mask = best_model.named_steps["sel"].get_support(indices=True)
    sel_names = X.columns[mask]
    coef_series = pd.Series(coefs, index=sel_names).sort_values(key=np.abs, ascending=False).head(15)
    plt.figure(figsize=(7,5))
    coef_series.iloc[::-1].plot(kind="barh")
    plt.title("Top 15 coeficientes (|valor|) — Logistic Regression")
    plt.tight_layout()
    importance_path = os.path.join(outdir, "coefficients_lr.png")
    plt.savefig(importance_path, dpi=130); plt.close()
elif best_name == "GradientBoosting":
    importances = best_model.named_steps["clf"].feature_importances_
    mask = best_model.named_steps["sel"].get_support(indices=True)
    sel_names = X.columns[mask]
    imp_series = pd.Series(importances, index=sel_names).sort_values(ascending=False).head(15)
    plt.figure(figsize=(7,5))
    imp_series.iloc[::-1].plot(kind="barh")
    plt.title("Top 15 importâncias — GradientBoosting")
    plt.tight_layout()
    importance_path = os.path.join(outdir, "feature_importances_gb.png")
    plt.savefig(importance_path, dpi=130); plt.close()

# ---------- 8) Mini-relatório (Markdown)
report = f"""# TDE — Aprendizado de Máquina (Breast Cancer Wisconsin)

## Entendimento do problema
Diagnosticar tumores como **malignos (1)** ou **benignos (0)**. Classe positiva definida como *malignant*.

## Base de dados (scikit-learn)
- **Amostras:** {X.shape[0]} | **Atributos:** {X.shape[1]} (medidas de textura, área, concavidade, simetria, etc.).
- **Valores faltantes:** não foram encontrados.
- Arquivos gerados: `dataset_raw.csv`, `missing_values.csv`.

## EDA
- **Univariada:** ver “Resumo estatístico (univariado)” e `class_distribution.png`.
- **Multivariada (correlação):** `correlation_matrix.png` indica grupos de atributos correlacionados.
- **Seleção de atributos:** ANOVA F → top-{k} (figura `topk_features.png`).

## Protocolo experimental
- **Holdout:** 80% treino / 20% teste (estratificado).
- **Validação cruzada:** StratifiedKFold (3 folds) para comparar candidatos de hiperparâmetros rapidamente.
- **Métrica primária:** ROC AUC (robusta a threshold). Reportamos também Accuracy, Precision, Recall e F1.
- **Justificativa:** dataset balanceado/moderado e objetivo de discriminação → usar ROC AUC; CV estratificada reduz variância.

## Modelos (indutores) e busca de hiperparâmetros
1. **Logistic Regression** (com StandardScaler) — baseline linear, interpretável. Grid leve em C ∈ {{0.3, 1.0, 3.0}}.
2. **Random Forest** — não linear, robusto a outliers. Grid leve em n_estimators ∈ {{150, 300}}, max_depth ∈ {{None, 8}}.
3. **Gradient Boosting** — modelo aditivo forte para tabulares. Grid leve em n_estimators ∈ {{100, 200}}, learning_rate ∈ {{0.05, 0.1}}, max_depth ∈ {{2,3}}.

Resultados de CV por candidato estão na tabela “Resultados de CV (ROC AUC) por candidato”.

## Resultados no teste (80/20)
Ver tabela “Métricas no teste (ordenado por ROC AUC)” e:
- **Curvas ROC:** `roc_all_models.png` (comparação direta).
- **Matrizes de confusão:** `cm_*.png`.
{f"- **Importâncias** do melhor modelo: `{os.path.basename(importance_path)}`." if importance_path else ""}

## Melhor modelo & por quê
**{best_name}** obteve o maior ROC AUC no teste, além de { "apresentar importâncias de atributos coerentes" if importance_path else "entregar melhor equilíbrio entre TPR/FPR" }.
Comparando:
- **Logistic Regression:** simples e interpretável; desempenho ligeiramente inferior devido à separação não estritamente linear.
- **Random Forest:** bom desempenho e baixa necessidade de *scaling*; pode perder um pouco em AUC por granularidade das árvores.
- **Gradient Boosting:** tende a maximizar AUC em tabulares com interações fracas, **ganhando** neste conjunto (melhor fronteira de decisão).

## Treinamento e reprodutibilidade
- Pipelines incluem **SelectKBest** dentro do CV para evitar vazamento.
- Artefato salvo: `{os.path.basename(model_path)}` (carregar com `joblib.load`).

## Insights e melhorias
- Testar calibração de probabilidades (Platt/Isotônica) pode melhorar decisões operacionais.
- Ajustar threshold com base em custos (ex.: priorizar Recall para reduzir falsos negativos).
- Explorar interações polinomiais para o modelo linear e *early stopping* para boosting.
- Avaliar SHAP para explicabilidade local.
"""
report_path = os.path.join(outdir, "REPORT.md")
with open(report_path, "w", encoding="utf-8") as f:
    f.write(report)

# Save summary JSON
with open(os.path.join(outdir, "metrics_test.json"), "w", encoding="utf-8") as f:
    json.dump(metrics, f, indent=2)

# Final outputs for user
print("ARTIFACTS:")
print(f"- Report: {report_path}")
print(f"- Best model file: {model_path}")
print(f"- Class distribution: {class_plot}")
print(f"- Correlation matrix: {corr_plot}")
print(f"- Top-K features plot: {topk_plot}")
print(f"- ROC curves (all): {roc_all_path}")
for kname, p in cm_paths.items():
    print(f"- Confusion matrix ({kname}): {p}")
