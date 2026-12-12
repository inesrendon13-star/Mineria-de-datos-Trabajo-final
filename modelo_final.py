"""
Modelo final: regresión logística para tristeza persistente (Q26) — YRBS 2025
Base: data/processed/yrbs_2025_limpio.csv (generada por preparar_yrbs.py)
Salidas: models/modelo_tristeza_logreg.pkl y figuras en figs/
Ejecutar desde la raíz del proyecto: python modelo_final.py
"""
import os
import pickle

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
import statsmodels.api as sm
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SEED = 42
CSV = "data/processed/yrbs_2025_limpio.csv"
MODELO_PKL = "models/modelo_tristeza_logreg.pkl"

# Paleta (tinta, ejes, series) para las figuras
TINTA, TINTA_2, REJILLA, EJE = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
AZUL, NARANJA = "#257de0", "#f47230"

# --- 1. Datos -------------------------------------------------------------------
df = pd.read_csv(CSV, dtype={"raza_etnia": str})
y = df.pop("tristeza")                # 1 = Sí, 0 = No
X = df.drop(columns="edad")           # edad: no significativa (ver modelo_yrbs.py)

NUM = ["uso_redes", "horas_sueno", "dias_actividad_fisica", "dias_desayuno", "cercania_escuela"]
CAT = ["sexo", "raza_etnia"]
BIN = ["bullying_escuela", "ciberbullying"]
print(f"Base: {X.shape[0]} filas x {X.shape[1]} predictores | Sí = {y.mean():.1%}\n")

# --- 2. Pipeline ------------------------------------------------------------------
# - Numéricas estandarizadas: cada OR se lee como "por +1 desviación estándar".
# - One-Hot con categoría de referencia (Mujer; raza/etnia 7, el grupo más grande),
#   para que los coeficientes sean identificables e interpretables.
# - Sin penalización ni pesos de clase: coeficientes = máxima verosimilitud (iguales a
#   statsmodels) y probabilidades calibradas a la prevalencia real. El desbalance se
#   maneja con el umbral de decisión, no alterando las probabilidades.
preprocesador = ColumnTransformer([
    ("num", StandardScaler(), NUM),
    ("cat", OneHotEncoder(drop=["Mujer", "7"], handle_unknown="ignore", sparse_output=False), CAT),
    ("bin", "passthrough", BIN),
], verbose_feature_names_out=False)

pipe = Pipeline([
    ("prep", preprocesador),
    ("modelo", LogisticRegression(penalty=None, solver="newton-cg", tol=1e-10, max_iter=1000)),
])

# --- 3. Umbral de decisión (probabilidades fuera de muestra, CV k=10) -------------
# Se elige el umbral que maximiza el índice de Youden (sensibilidad + especificidad - 1):
# equilibra detectar casos de tristeza y evitar falsas alarmas.
cv = StratifiedKFold(n_splits=10, shuffle=True, random_state=SEED)
proba_oof = cross_val_predict(pipe, X, y, cv=cv, method="predict_proba")[:, 1]
fpr, tpr, umbrales = roc_curve(y, proba_oof)
i = np.argmax(tpr - fpr)
UMBRAL = round(float(umbrales[i]), 2)
sens = ((proba_oof >= UMBRAL) & (y == 1)).sum() / (y == 1).sum()
espec = ((proba_oof < UMBRAL) & (y == 0)).sum() / (y == 0).sum()
print(f"Umbral elegido (Youden): {UMBRAL}  -> sensibilidad {sens:.3f}, especificidad {espec:.3f}\n")

# --- 4. Desempeño con el umbral elegido (por pliegue, CV k=10) --------------------
pred_oof = (proba_oof >= UMBRAL).astype(int)
filas = []
for _, prueba in cv.split(X, y):
    yt, pt, pr = y.iloc[prueba], proba_oof[prueba], pred_oof[prueba]
    filas.append({
        "Accuracy": accuracy_score(yt, pr),
        "Precision": precision_score(yt, pr, average="macro"),
        "Recall": recall_score(yt, pr, average="macro"),
        "F1": f1_score(yt, pr, average="macro"),
        "ROC-AUC": roc_auc_score(yt, pt),
    })
metricas = pd.DataFrame(filas)
print(f"Validación cruzada estratificada (k=10), umbral {UMBRAL} — métricas macro")
print(metricas.agg(["mean", "std"]).T.round(3).rename(columns={"mean": "media", "std": "desv."}).to_string(), "\n")

mc = confusion_matrix(y, pred_oof)
print("Matriz de confusión (agregada de los 10 pliegues):")
print(pd.DataFrame(mc, index=["Real No", "Real Sí"], columns=["Pred No", "Pred Sí"]).to_string(), "\n")

# --- 5. Modelo final: entrenamiento con toda la base ------------------------------
pipe.fit(X, y)
nombres = pipe["prep"].get_feature_names_out()

# Inferencia con statsmodels sobre la misma matriz (mismos coeficientes) para IC y p
Z = pd.DataFrame(pipe["prep"].transform(X), columns=nombres)
sm_fit = sm.Logit(y.to_numpy(), sm.add_constant(Z)).fit(disp=0)
assert np.allclose(sm_fit.params[nombres], pipe["modelo"].coef_[0], atol=1e-3), "Coeficientes no coinciden"

ETIQUETAS = {
    "uso_redes": "Uso de redes sociales (+1 DE)", "horas_sueno": "Horas de sueño (+1 DE)",
    "dias_actividad_fisica": "Días de actividad física (+1 DE)", "dias_desayuno": "Días de desayuno (+1 DE)",
    "cercania_escuela": "Cercanía con la escuela (+1 DE)", "sexo_Hombre": "Hombre",
    "bullying_escuela": "Bullying en la escuela", "ciberbullying": "Ciberbullying",
}
# Códigos raceeth del CDC (guía 2025, orden de opciones de Q4); referencia: 7 = blanco
RAZAS = {"2": "asiático", "3": "negro/afroamericano", "4": "hispano/latino",
         "8": "múltiple, hispano", "9": "múltiple, no hispano",
         "Otro": "otro grupo"}
ETIQUETAS.update({n: f"Raza/etnia: {RAZAS[n.split('_')[-1]]}"
                  for n in nombres if n.startswith("raza_etnia_")})

ic = np.exp(sm_fit.conf_int().loc[nombres])
tabla_or = pd.DataFrame({
    "variable": [ETIQUETAS[n] for n in nombres],
    "coef_log_odds": sm_fit.params[nombres].to_numpy(),
    "OR": np.exp(sm_fit.params[nombres]).to_numpy(),
    "IC95_inf": ic[0].to_numpy(), "IC95_sup": ic[1].to_numpy(),
    "p": sm_fit.pvalues[nombres].to_numpy(),
}, index=nombres)
print("Razones de momios del modelo final (todas las filas):")
print(tabla_or.drop(columns="variable").round(3).assign(p=tabla_or.p.map(lambda v: f"{v:.1e}")).to_string(), "\n")

# --- 6. Guardado del modelo (.pkl) ------------------------------------------------
# El pipeline completo recibe las respuestas en la escala de la base limpia y
# devuelve la probabilidad; el umbral define la etiqueta "en riesgo".
os.makedirs(os.path.dirname(MODELO_PKL), exist_ok=True)
paquete = {
    "pipeline": pipe,
    "umbral": UMBRAL,
    "variables": {"numericas": NUM, "categoricas": CAT, "binarias": BIN},
    "categorias": {c: sorted(X[c].unique().tolist()) for c in CAT},
    "rangos": {c: (int(X[c].min()), int(X[c].max())) for c in NUM},
    "metricas_cv": metricas.mean().round(3).to_dict(),
    "odds_ratios": tabla_or.to_dict(orient="index"),
    "version_sklearn": sklearn.__version__,
}
with open(MODELO_PKL, "wb") as f:
    pickle.dump(paquete, f)

# Comprobación: recargar y predecir un caso
with open(MODELO_PKL, "rb") as f:
    cargado = pickle.load(f)
ejemplo = X.iloc[[0]]
p = cargado["pipeline"].predict_proba(ejemplo)[0, 1]
print(f"Modelo guardado en {MODELO_PKL} (sklearn {sklearn.__version__})")
print(f"Prueba de recarga — caso 1: P(tristeza) = {p:.3f} -> "
      f"{'En riesgo' if p >= cargado['umbral'] else 'Sin riesgo'} (real: {'Sí' if y.iloc[0] else 'No'})\n")

# --- 7. Figuras -------------------------------------------------------------------
os.makedirs("figs", exist_ok=True)
plt.rcParams.update({"font.size": 10, "text.color": TINTA, "axes.labelcolor": TINTA_2,
                     "xtick.color": TINTA_2, "ytick.color": TINTA_2, "axes.edgecolor": EJE})


def limpiar_ejes(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(color=REJILLA, linewidth=0.8)
    ax.set_axisbelow(True)


# 7.1 Curva ROC (fuera de muestra)
auc = roc_auc_score(y, proba_oof)
fig, ax = plt.subplots(figsize=(6, 5.5))
ax.plot([0, 1], [0, 1], color=EJE, linewidth=1, linestyle="--")
ax.text(0.62, 0.55, "Azar (AUC 0.50)", color=TINTA_2, fontsize=9, rotation=40)
ax.plot(fpr, tpr, color=AZUL, linewidth=2)
ax.scatter(1 - espec, sens, s=60, color=AZUL, edgecolor="white", linewidth=2, zorder=3)
ax.annotate(f"Umbral {UMBRAL}\nsensibilidad {sens:.2f}\nespecificidad {espec:.2f}",
            (1 - espec, sens), xytext=(1 - espec + 0.08, sens - 0.22), fontsize=9, color=TINTA,
            arrowprops={"arrowstyle": "-", "color": TINTA_2, "linewidth": 0.8})
ax.set(xlim=(0, 1), ylim=(0, 1.01), xlabel="1 − especificidad (falsas alarmas)",
       ylabel="Sensibilidad (tristeza detectada)")
ax.set_title(f"Curva ROC — regresión logística (AUC {auc:.3f}, CV k=10)", loc="left", fontsize=11)
limpiar_ejes(ax)
fig.tight_layout()
fig.savefig("figs/roc_logreg.png", dpi=150)
plt.close(fig)

# 7.2 Matriz de confusión
fig, ax = plt.subplots(figsize=(5.5, 4.8))
ax.imshow(mc, cmap=matplotlib.colors.LinearSegmentedColormap.from_list("azul", ["#cce3fd", "#1757ac"]))
for (r, c), v in np.ndenumerate(mc):
    ax.text(c, r, f"{v:,}\n{v / mc[r].sum():.0%} de la fila", ha="center", va="center",
            color="white" if v > mc.max() * 0.5 else TINTA, fontsize=10)
ax.set_xticks([0, 1], ["Sin riesgo", "En riesgo"])
ax.set_yticks([0, 1], ["No", "Sí"])
ax.set(xlabel="Predicción del modelo", ylabel="Tristeza real (Q26)")
ax.set_title(f"Matriz de confusión — umbral {UMBRAL}, CV k=10", loc="left", fontsize=11)
ax.tick_params(length=0)
for s in ax.spines.values():
    s.set_visible(False)
fig.tight_layout()
fig.savefig("figs/matriz_confusion_logreg.png", dpi=150)
plt.close(fig)

# 7.3 Razones de momios (forest plot): naranja = aumenta riesgo, azul = protege
t = tabla_or.sort_values("OR")
colores = np.where(t.p >= 0.05, EJE, np.where(t.OR > 1, NARANJA, AZUL))
fig, ax = plt.subplots(figsize=(9, 6))
ax.axvline(1, color=TINTA_2, linewidth=1)
ax.hlines(range(len(t)), t.IC95_inf, t.IC95_sup, color=colores, linewidth=2)
ax.scatter(t.OR, range(len(t)), s=60, color=colores, edgecolor="white", linewidth=2, zorder=3)
for k, (o, sup) in enumerate(zip(t.OR, t.IC95_sup)):
    ax.text(sup * 1.04, k, f"{o:.2f}", va="center", fontsize=9, color=TINTA)
ax.set_yticks(range(len(t)), t.variable)
ax.set_xscale("log")
ax.set_xticks([0.4, 0.6, 0.8, 1, 1.5, 2, 3], ["0.4", "0.6", "0.8", "1", "1.5", "2", "3"])
ax.set_xlabel("Razón de momios (IC 95%, escala log)")
ax.set_title("Factores asociados a tristeza persistente", loc="left", fontsize=11, pad=34)
ax.text(0, 1.015, "Naranja: aumenta el riesgo · Azul: protege · Gris: no significativo (p ≥ 0.05)\n"
        "Referencias: mujer, raza/etnia blanca. Numéricas: por +1 desviación estándar (DE)",
        transform=ax.transAxes, fontsize=9, color=TINTA_2)
limpiar_ejes(ax)
ax.grid(axis="y", visible=False)
fig.tight_layout()
fig.savefig("figs/odds_ratios_logreg.png", dpi=150)
plt.close(fig)

print("Figuras: figs/roc_logreg.png, figs/matriz_confusion_logreg.png, figs/odds_ratios_logreg.png")
