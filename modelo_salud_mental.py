"""
Clasificación binaria del estado mental (Healthy vs Stressed)
Dataset: mental_health_social_media_dataset.csv
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score, make_scorer, precision_score, recall_score
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

SEED = 42
CSV = "data/raw/mental_health_social_media_dataset.csv"
TARGET = "mental_state"

# --- 1. Carga y definición del problema binario -------------------------------
df = pd.read_csv(CSV)
print(f"Dataset original: {df.shape[0]} filas x {df.shape[1]} columnas")

df = df[df[TARGET].isin(["Healthy", "Stressed"])].reset_index(drop=True)
print(f"Tras quitar At_Risk: {df.shape[0]} filas\n")

# Variables eliminadas:
#  - estado mental (fuga de datos): miden lo mismo que el target
#  - identificadores: no aportan información predictiva
FUGA = ["stress_level", "anxiety_level", "mood_level"]
IDENTIFICADORES = ["person_name", "date"]
df = df.drop(columns=FUGA + IDENTIFICADORES)

# --- 2. Limpieza tras la auditoría --------------------------------------------
# Duplicados: registros con valores idénticos en todas las variables (solo
# cambiaban nombre y fecha). Se eliminan para que una copia no quede en
# entrenamiento y otra en prueba, lo que inflaría las métricas.
n_antes = len(df)
df = df.drop_duplicates().reset_index(drop=True)
print(f"Duplicados eliminados: {n_antes - len(df)} -> quedan {len(df)} filas")

# Redundancia: sleep_hours y physical_activity_min son funciones lineales casi
# exactas de daily_screen_time_min (|r| > 0.998). Se conserva solo la de pantalla.
REDUNDANTES = ["sleep_hours", "physical_activity_min"]
df = df.drop(columns=REDUNDANTES)
print(f"Variables redundantes eliminadas: {', '.join(REDUNDANTES)}\n")

X = df.drop(columns=TARGET)
y = (df[TARGET] == "Stressed").astype(int)  # 1 = Stressed, 0 = Healthy

print("Distribución del target:")
dist = df[TARGET].value_counts()
print(pd.DataFrame({"n": dist, "%": (dist / len(df) * 100).round(2)}).to_string())
print(f"Ratio de desbalance: {dist.max() / dist.min():.1f}\n")

print("Variables predictoras:")
for c in X.columns:
    tipo = "categórica" if X[c].dtype == object else "numérica"
    print(f"  - {c:<30} {tipo}")

NUM = X.select_dtypes("number").columns.tolist()
CAT = ["gender", "platform"]

# --- 3. Preprocesamiento: escalado + One-Hot ----------------------------------
preprocesador = ColumnTransformer([
    ("num", StandardScaler(), NUM),
    ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT),
])

# --- 4. Vista exploratoria: PCA en 2D -----------------------------------------
os.makedirs("figs", exist_ok=True)
X_prep = preprocesador.fit_transform(X)
pca = PCA(n_components=2, random_state=SEED)
pcs = pca.fit_transform(X_prep)
var = pca.explained_variance_ratio_

fig, ax = plt.subplots(figsize=(8, 6))
for valor, nombre, color in [(1, "Stressed", "#C8553D"), (0, "Healthy", "#3A6EA5")]:
    m = (y == valor).to_numpy()
    ax.scatter(pcs[m, 0], pcs[m, 1], s=10, alpha=0.5, c=color, label=f"{nombre} (n={m.sum()})")
ax.set_xlabel(f"PC1 ({var[0]:.1%} de la varianza)")
ax.set_ylabel(f"PC2 ({var[1]:.1%} de la varianza)")
ax.set_title("PCA 2D — Healthy vs Stressed")
ax.legend()
fig.tight_layout()
fig.savefig("figs/pca_2d.png", dpi=150)
plt.close(fig)

cargas = pd.DataFrame(pca.components_.T, index=preprocesador.get_feature_names_out(),
                      columns=["PC1", "PC2"]).round(3)
print(f"\nPCA: PC1 = {var[0]:.1%}, PC2 = {var[1]:.1%} (total {var.sum():.1%})")
print("Cargas (variables con |carga| > 0.3):")
print(cargas[(cargas.abs() > 0.3).any(axis=1)].to_string())
print("Figura guardada en figs/pca_2d.png")

# --- 5. Modelos con SMOTE y validación cruzada estratificada (k=10) -----------
# SMOTE va dentro del pipeline de imblearn: se aplica solo al pliegue de
# entrenamiento de cada iteración, nunca a los datos de prueba.
MODELOS = {
    "Baseline (siempre Stressed)": DummyClassifier(strategy="constant", constant=1),
    "Random Forest": RandomForestClassifier(n_estimators=300, random_state=SEED, n_jobs=-1),
    "XGBoost": XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.1,
                             eval_metric="logloss", random_state=SEED, n_jobs=-1),
    "KNN": KNeighborsClassifier(n_neighbors=5),
}

# Métricas en promedio macro: dan el mismo peso a Healthy (minoritaria) y Stressed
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
    pipe = ImbPipeline([
        ("prep", preprocesador),
        ("smote", SMOTE(random_state=SEED)),
        ("modelo", modelo),
    ])
    r = cross_validate(pipe, X, y, cv=cv, scoring=METRICAS, n_jobs=-1)
    fila = {"Modelo": nombre}
    for m in METRICAS:
        fila[m] = f"{r[f'test_{m}'].mean():.3f} ± {r[f'test_{m}'].std():.3f}"
    resultados.append(fila)

print("\nValidación cruzada estratificada (k=10) — métricas macro, media ± desv. estándar")
print(pd.DataFrame(resultados).set_index("Modelo").to_string())
