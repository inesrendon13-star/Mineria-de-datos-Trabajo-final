"""
Subproducto B/C: flujo en Orange Data Mining para tristeza persistente (YRBS 2025)
Reproduce con la API de Orange el flujo de widgets:
  File -> Select Columns -> Impute -> Preprocess -> {Logistic Regression, Tree,
  Random Forest, Naive Bayes} -> Test & Score (k=10) -> Confusion Matrix / ROC
  -> Tree Viewer / Save Model
Salidas:
  data/processed/yrbs_2025_orange.csv   base con tipos de Orange en el encabezado
  orange/flujo_tristeza.ows             flujo para abrir en Orange Canvas
  models/modelo_tristeza_orange.pkcls   regresión logística de Orange (Save Model)
Ejecutar desde la raíz del proyecto: python flujo_orange.py
"""
import os
import pickle

import numpy as np
import pandas as pd
from Orange.classification import (LogisticRegressionLearner, NaiveBayesLearner,
                                   RandomForestLearner, TreeLearner)
from Orange.data import Table
from Orange.evaluation import CrossValidation
from Orange.preprocess import Impute, Normalize
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score)

SEED = 42
CSV = "data/processed/yrbs_2025_limpio.csv"
CSV_ORANGE = "data/processed/yrbs_2025_orange.csv"
PKCLS = "models/modelo_tristeza_orange.pkcls"
OWS = "orange/flujo_tristeza.ows"

# --- 1. File: base con tipos declarados para Orange ------------------------------
# Prefijos del encabezado: "C#" continua, "D#" discreta, "cD#" variable objetivo discreta.
df = pd.read_csv(CSV, dtype={"raza_etnia": str})
df["tristeza"] = df["tristeza"].map({1: "Sí", 0: "No"})
for b in ["bullying_escuela", "ciberbullying"]:
    df[b] = df[b].map({1: "Sí", 0: "No"})
TIPOS = {"tristeza": "cD#", "sexo": "D#", "raza_etnia": "D#",
         "bullying_escuela": "D#", "ciberbullying": "D#"}
df.columns = [TIPOS.get(c, "C#") + c for c in df.columns]
os.makedirs(os.path.dirname(CSV_ORANGE), exist_ok=True)
df.to_csv(CSV_ORANGE, index=False)

datos = Table.from_file(CSV_ORANGE)
print(f"File: {len(datos)} filas | objetivo: {datos.domain.class_var.name} "
      f"{datos.domain.class_var.values}")

# --- 2. Select Columns: se excluye edad (no significativa, p = 0.95) -------------
atributos = [a for a in datos.domain.attributes if a.name != "edad"]
datos = datos.transform(datos.domain.__class__(atributos, datos.domain.class_var))
print(f"Select Columns: {len(atributos)} predictores -> {', '.join(a.name for a in atributos)}")

# --- 3. Impute: mediana/moda (la base limpia no tiene nulos; el nodo queda como salvaguarda)
datos = Impute()(datos)
print(f"Impute: nulos restantes = {int(np.isnan(datos.X).sum())}")

# --- 4. Preprocess + modelos -----------------------------------------------------
# Los learners de Orange aplican One-Hot a las discretas de forma interna (Continuize);
# después, Normalize estandariza (media 0, DE 1), como el widget Preprocess.
normalizar = Normalize(norm_type=Normalize.NormalizeBySD)
PREP_LR = list(LogisticRegressionLearner.preprocessors) + [normalizar]
LEARNERS = {
    "Logistic Regression": LogisticRegressionLearner(C=1.0, preprocessors=PREP_LR),
    "Tree": TreeLearner(max_depth=5, min_samples_leaf=50, min_samples_split=100),
    "Random Forest": RandomForestLearner(n_estimators=300, min_samples_leaf=20, random_state=SEED),
    "Naive Bayes": NaiveBayesLearner(),
}
for n, l in LEARNERS.items():
    l.name = n

# --- 5. Test & Score: validación cruzada estratificada k=10 ----------------------
cv = CrossValidation(k=10, stratified=True, random_state=SEED)
res = cv(datos, list(LEARNERS.values()))
y = res.actual.astype(int)
i_si = datos.domain.class_var.values.index("Sí")
y_si = (y == i_si).astype(int)

UMBRAL = 0.37  # el mismo del modelo final en Python (Youden)
filas, matrices = [], {}
for k, nombre in enumerate(LEARNERS):
    p_si = res.probabilities[k][:, i_si]
    pred = (p_si >= UMBRAL).astype(int)
    filas.append({
        "Modelo": nombre,
        "AUC": roc_auc_score(y_si, p_si),
        "CA": accuracy_score(y_si, pred),
        "F1": f1_score(y_si, pred, average="macro"),
        "Precision": precision_score(y_si, pred, average="macro"),
        "Recall": recall_score(y_si, pred, average="macro"),
    })
    matrices[nombre] = confusion_matrix(y_si, pred)
tabla = pd.DataFrame(filas).set_index("Modelo").round(3)
print(f"\nTest & Score — CV estratificada k=10, umbral {UMBRAL}, métricas macro")
print(tabla.to_string())

print("\nConfusion Matrix — Logistic Regression (filas: real, columnas: predicho)")
print(pd.DataFrame(matrices["Logistic Regression"], index=["Real No", "Real Sí"],
                   columns=["Pred No", "Pred Sí"]).to_string())

# --- 6. Tree Viewer: reglas IF-THEN del árbol ------------------------------------
arbol = LEARNERS["Tree"](datos)
reglas = []


def recorrer(nodo, condiciones):
    if not nodo.children:
        dist = nodo.value / nodo.value.sum()
        reglas.append((" Y ".join(condiciones) or "(todos)", dist[i_si], int(nodo.value.sum())))
        return
    for hijo in nodo.children:
        if hijo is not None:
            recorrer(hijo, condiciones + [hijo.description and f"{nodo.attr.name} {hijo.description}"])


recorrer(arbol.root, [])
reglas = pd.DataFrame(reglas, columns=["condiciones", "p_si", "n"]).query("n >= 100")
print(f"\nTree Viewer — {arbol.node_count()} nodos. Reglas con mayor y menor riesgo (n >= 100):")
for _, r in pd.concat([reglas.nlargest(3, "p_si"), reglas.nsmallest(2, "p_si")]).iterrows():
    print(f"  SI {r.condiciones} ENTONCES P(tristeza) = {r.p_si:.0%}  (n = {r.n})")

# --- 7. Save Model: regresión logística entrenada con toda la base ----------------
modelo = LEARNERS["Logistic Regression"](datos)
os.makedirs(os.path.dirname(PKCLS), exist_ok=True)
with open(PKCLS, "wb") as f:
    pickle.dump(modelo, f)
with open(PKCLS, "rb") as f:
    cargado = pickle.load(f)
p = cargado(datos[:1], cargado.Probs)[0, i_si]
print(f"\nSave Model: {PKCLS} — prueba de recarga, caso 1: P(Sí) = {p:.3f}")

tabla.to_csv("data/processed/orange_test_and_score.csv")
reglas.sort_values("p_si", ascending=False).to_csv("data/processed/orange_reglas_arbol.csv", index=False)
