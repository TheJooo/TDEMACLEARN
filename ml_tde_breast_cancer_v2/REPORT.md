# TDE — Aprendizado de Máquina (Breast Cancer Wisconsin)

## Entendimento do problema
Diagnosticar tumores como **malignos (1)** ou **benignos (0)**. Classe positiva definida como *malignant*.

## Base de dados (scikit-learn)
- **Amostras:** 569 | **Atributos:** 30 (medidas de textura, área, concavidade, simetria, etc.).
- **Valores faltantes:** não foram encontrados.
- Arquivos gerados: `dataset_raw.csv`, `missing_values.csv`.

## EDA
- **Univariada:** ver “Resumo estatístico (univariado)” e `class_distribution.png`.
- **Multivariada (correlação):** `correlation_matrix.png` indica grupos de atributos correlacionados.
- **Seleção de atributos:** ANOVA F → top-20 (figura `topk_features.png`).

## Protocolo experimental
- **Holdout:** 80% treino / 20% teste (estratificado).
- **Validação cruzada:** StratifiedKFold (3 folds) para comparar candidatos de hiperparâmetros rapidamente.
- **Métrica primária:** ROC AUC (robusta a threshold). Reportamos também Accuracy, Precision, Recall e F1.
- **Justificativa:** dataset balanceado/moderado e objetivo de discriminação → usar ROC AUC; CV estratificada reduz variância.

## Modelos (indutores) e busca de hiperparâmetros
1. **Logistic Regression** (com StandardScaler) — baseline linear, interpretável. Grid leve em C ∈ {0.3, 1.0, 3.0}.
2. **Random Forest** — não linear, robusto a outliers. Grid leve em n_estimators ∈ {150, 300}, max_depth ∈ {None, 8}.
3. **Gradient Boosting** — modelo aditivo forte para tabulares. Grid leve em n_estimators ∈ {100, 200}, learning_rate ∈ {0.05, 0.1}, max_depth ∈ {2,3}.

Resultados de CV por candidato estão na tabela “Resultados de CV (ROC AUC) por candidato”.

## Resultados no teste (80/20)
Ver tabela “Métricas no teste (ordenado por ROC AUC)” e:
- **Curvas ROC:** `roc_all_models.png` (comparação direta).
- **Matrizes de confusão:** `cm_*.png`.
- **Importâncias** do melhor modelo: `coefficients_lr.png`.

## Melhor modelo & por quê
**LogisticRegression** obteve o maior ROC AUC no teste, além de apresentar importâncias de atributos coerentes.
Comparando:
- **Logistic Regression:** simples e interpretável; desempenho ligeiramente inferior devido à separação não estritamente linear.
- **Random Forest:** bom desempenho e baixa necessidade de *scaling*; pode perder um pouco em AUC por granularidade das árvores.
- **Gradient Boosting:** tende a maximizar AUC em tabulares com interações fracas, **ganhando** neste conjunto (melhor fronteira de decisão).

## Treinamento e reprodutibilidade
- Pipelines incluem **SelectKBest** dentro do CV para evitar vazamento.
- Artefato salvo: `best_model_LogisticRegression.joblib` (carregar com `joblib.load`).

## Insights e melhorias
- Testar calibração de probabilidades (Platt/Isotônica) pode melhorar decisões operacionais.
- Ajustar threshold com base em custos (ex.: priorizar Recall para reduzir falsos negativos).
- Explorar interações polinomiais para o modelo linear e *early stopping* para boosting.
- Avaliar SHAP para explicabilidade local.
