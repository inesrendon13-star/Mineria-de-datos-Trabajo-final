"""
Clasificación de tristeza persistente (Q26) en adolescentes — YRBS 2025
Base: data/processed/yrbs_2025_limpio.csv (generada por preparar_yrbs.py)
Ejecutar desde la raíz del proyecto: python modelo_yrbs.py
"""
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, make_scorer, precision_score, recall_score
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

SEED = 42
CSV = "data/processed/yrbs_2025_limpio.csv"

# --- 1. Carga -------------------------------------------------------------------
df = pd.read_csv(CSV, dtype={"raza_etnia": str})
y = df.pop("tristeza")  # 1 = Sí, 0 = No

# Edad se excluye: no fue significativa ni sola (chi2, p = 0.24) ni ajustada por las
# demás variables en la regresión logística (Wald, p = 0.95)
X = df.drop(columns="edad")
print(f"Base: {X.shape[0]} filas x {X.shape[1]} predictores")
print(f"Target: No = {(y == 0).sum()}, Sí = {(y == 1).sum()}\n")

NUM = ["uso_redes", "horas_sueno", "dias_actividad_fisica", "dias_desayuno", "cercania_escuela"]
CAT = ["sexo", "raza_etnia"]
BIN = ["bullying_escuela", "ciberbullying"]
assert set(NUM + CAT + BIN) == set(X.columns), "Hay columnas sin clasificar"

# --- 2. Preprocesamiento: escalado + One-Hot ----------------------------------
preprocesador = ColumnTransformer([
    ("num", StandardScaler(), NUM),
    ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT),
    ("bin", "passthrough", BIN),
])

# --- 3. Modelos con pesos de clase y validación cruzada estratificada (k=10) ---
# Sin SMOTE: el desbalance es moderado (ratio 1.8) y casi todas las variables son
# discretas (sexo, bullying, escalas enteras); SMOTE inventaría valores imposibles.
# En su lugar, los errores en la clase minoritaria (Sí) pesan más al entrenar.
# KNN no admite pesos de clase: se entrena con los datos tal cual.
PESO_SI = (y == 0).sum() / (y == 1).sum()   # ~1.8 para XGBoost

MODELOS = {
    "Baseline (siempre Sí)": DummyClassifier(strategy="constant", constant=1),
    "Log-Reg (referencia)": LogisticRegression(class_weight="balanced", max_iter=1000),
    "Random Forest": RandomForestClassifier(n_estimators=300, class_weight="balanced",
                                            random_state=SEED, n_jobs=-1),
    "XGBoost": XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.1,
                             scale_pos_weight=PESO_SI, eval_metric="logloss", random_state=SEED, n_jobs=-1),
    "KNN": KNeighborsClassifier(n_neighbors=5),
}

# Métricas en promedio macro: dan el mismo peso a ambas clases
METRICAS = {
    "Accuracy": "accuracy",
    "Precision": make_scorer(precision_score, average="macro", zero_division=0),
    "Recall": make_scorer(recall_score, average="macro"),
    "F1": make_scorer(f1_score, average="macro"),
    "ROC-AUC": "roc_auc",
}

cv = StratifiedKFold(n_splits=10, shuffle=True, random_state=SEED)
resultados = []
for nombre, modelo in MODELOS.items():
    pipe = Pipeline([("prep", preprocesador), ("modelo", modelo)])
    r = cross_validate(pipe, X, y, cv=cv, scoring=METRICAS, n_jobs=-1)
    fila = {"Modelo": nombre}
    for m in METRICAS:
        fila[m] = f"{r[f'test_{m}'].mean():.3f} ± {r[f'test_{m}'].std():.3f}"
    resultados.append(fila)

print("Validación cruzada estratificada (k=10) — métricas macro, media ± desv. estándar")
print(pd.DataFrame(resultados).set_index("Modelo").to_string())

# --- 4. Ajuste de hiperparámetros con validación cruzada anidada --------------
# Búsqueda interna (5 pliegues) elige hiperparámetros optimizando ROC-AUC;
# la CV externa (10 pliegues, la misma de arriba) mide el desempeño en datos que
# la búsqueda nunca vio. Así la métrica reportada no queda inflada por el ajuste.
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV

cv_interna = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

BUSQUEDAS = {
    "Random Forest (ajustado)": RandomizedSearchCV(
        Pipeline([("prep", preprocesador), ("modelo", RandomForestClassifier(
            n_estimators=300, class_weight="balanced", random_state=SEED, n_jobs=1))]),
        {"modelo__max_depth": [4, 6, 8, 10, None],
         "modelo__min_samples_leaf": [1, 5, 10, 20, 50],
         "modelo__max_features": ["sqrt", 0.5, None]},
        n_iter=15, scoring="roc_auc", cv=cv_interna, random_state=SEED, n_jobs=-1),
    "XGBoost (ajustado)": RandomizedSearchCV(
        Pipeline([("prep", preprocesador), ("modelo", XGBClassifier(
            scale_pos_weight=PESO_SI, eval_metric="logloss", random_state=SEED, n_jobs=1))]),
        {"modelo__max_depth": [2, 3, 4, 5],
         "modelo__learning_rate": [0.01, 0.03, 0.05, 0.1],
         "modelo__n_estimators": [200, 400, 600],
         "modelo__subsample": [0.7, 0.85, 1.0],
         "modelo__colsample_bytree": [0.6, 0.8, 1.0],
         "modelo__min_child_weight": [1, 5, 10]},
        n_iter=20, scoring="roc_auc", cv=cv_interna, random_state=SEED, n_jobs=-1),
    "KNN (ajustado)": GridSearchCV(
        Pipeline([("prep", preprocesador), ("modelo", KNeighborsClassifier())]),
        {"modelo__n_neighbors": [15, 25, 51, 75, 101, 151],
         "modelo__weights": ["uniform", "distance"],
         "modelo__p": [1, 2]},
        scoring="roc_auc", cv=cv_interna, n_jobs=-1),
}

ajustados = []
for nombre, busqueda in BUSQUEDAS.items():
    r = cross_validate(busqueda, X, y, cv=cv, scoring=METRICAS, n_jobs=1)
    fila = {"Modelo": nombre}
    for m in METRICAS:
        fila[m] = f"{r[f'test_{m}'].mean():.3f} ± {r[f'test_{m}'].std():.3f}"
    ajustados.append(fila)
    # Hiperparámetros finales: búsqueda sobre todos los datos
    busqueda.fit(X, y)
    params = {k.replace("modelo__", ""): v for k, v in busqueda.best_params_.items()}
    print(f"{nombre}: {params}")

print("\nValidación cruzada anidada (externa k=10, interna k=5) — métricas macro")
print(pd.DataFrame(resultados[1:2] + ajustados).set_index("Modelo").to_string())
