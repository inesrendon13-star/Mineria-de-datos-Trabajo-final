"""
Preparación de la base: uso de redes sociales y tristeza persistente en adolescentes
Dataset: CDC Youth Risk Behavior Survey (YRBS) 2025 — data/raw/yrbs_2025.csv
Target: Q26 "Sintió tristeza o desesperanza casi diario por >= 2 semanas" -> 1 = Sí, 0 = No
Ejecutar desde la raíz del proyecto: python preparar_yrbs.py
"""
import os

import pandas as pd

CSV = "data/raw/yrbs_2025.csv"
SALIDA = "data/processed/yrbs_2025_limpio.csv"

# --- 1. Carga -------------------------------------------------------------------
df = pd.read_csv(CSV, low_memory=False)
print(f"Dataset original: {df.shape[0]} filas x {df.shape[1]} columnas\n")

# --- 2. Selección de variables ----------------------------------------------------
# Se conservan solo el target y los predictores elegidos. Todo lo demás queda fuera:
#  - FUGA: miden salud mental (Q25 autolesión, Q27-Q30 suicidio, Q81 salud mental,
#    Q82 ayuda emocional, Q98 consejería, Q105 concentración)
#  - Diseño muestral e identificadores: weight, stratum, psu, site, schoolid, record...
#  - Por nulos: Q75 equipos deportivos (33.6%), Q104 supervisión parental (39.0%)
#    (Q83 sueño tiene 18.5% de nulos pero se conserva: es variable central del proyecto)
#  - Por redundancia: Q3 grado escolar (rho = 0.89 con Q1 edad)
TARGET = "q26"
PREDICTORES = ["q77", "q83", "q1", "q2", "raceeth", "q73", "q72", "q23", "q24", "q102"]
df = df[[TARGET] + PREDICTORES]

# --- 3. Casos completos -----------------------------------------------------------
n_antes = len(df)
df = df.dropna().reset_index(drop=True)
print(f"Filas con algún nulo eliminadas: {n_antes - len(df)} -> quedan {len(df)} filas")
# Los perfiles repetidos NO se eliminan: con respuestas de pocas categorías es normal
# que dos estudiantes distintos contesten igual; son personas diferentes.
print(f"Perfiles repetidos (se conservan, son estudiantes distintos): {df.duplicated().sum()}\n")

# --- 4. Recodificación (códigos del cuestionario -> valores interpretables) -------
base = pd.DataFrame({
    "tristeza": (df["q26"] == 1).astype(int),                   # 1 = Sí, 0 = No
    "uso_redes": df["q77"].astype(int),                          # 1 no usa ... 8 >1 vez/hora
    "horas_sueno": (df["q83"] + 3).astype(int),                  # 1 = <=4 h ... 7 = >=10 h
    "edad": (df["q1"] + 11).astype(int),                         # 1 = <=12 ... 7 = >=18
    "sexo": df["q2"].map({1: "Mujer", 2: "Hombre"}),
    "raza_etnia": df["raceeth"].astype(int).astype(str),         # categórica (códigos CDC)
    "dias_actividad_fisica": (df["q73"] - 1).astype(int),        # 0 a 7 días
    "dias_desayuno": (df["q72"] - 1).astype(int),                # 0 a 7 días
    "bullying_escuela": (df["q23"] == 1).astype(int),            # 1 = Sí
    "ciberbullying": (df["q24"] == 1).astype(int),               # 1 = Sí
    "cercania_escuela": (6 - df["q102"]).astype(int),            # 1 muy en desacuerdo ... 5 muy de acuerdo
})

# Raza/etnia: grupos con menos de 100 personas se agrupan en "Otro" para evitar
# columnas One-Hot casi vacías
conteo = base["raza_etnia"].value_counts()
minoritarios = conteo[conteo < 100].index
base["raza_etnia"] = base["raza_etnia"].where(~base["raza_etnia"].isin(minoritarios), "Otro")
print(f"Raza/etnia agrupada en 'Otro': códigos {', '.join(sorted(minoritarios))}")
print(f"  {base['raza_etnia'].value_counts().to_dict()}\n")

# --- 5. Resumen y guardado --------------------------------------------------------
dist = base["tristeza"].map({1: "Sí", 0: "No"}).value_counts()
print("Distribución del target (tristeza):")
print(pd.DataFrame({"n": dist, "%": (dist / len(base) * 100).round(1)}).to_string())
print(f"Ratio de desbalance: {dist.max() / dist.min():.2f}\n")

NUM = ["uso_redes", "horas_sueno", "edad", "dias_actividad_fisica", "dias_desayuno", "cercania_escuela"]
CAT = ["sexo", "raza_etnia"]
BIN = ["bullying_escuela", "ciberbullying"]
assert set(NUM + CAT + BIN + ["tristeza"]) == set(base.columns), "Hay columnas sin clasificar"
print(f"Variables predictoras ({len(NUM + CAT + BIN)}):")
print(f"  Numéricas/ordinales ({len(NUM)}): {', '.join(NUM)}")
print(f"  Categóricas ({len(CAT)})       : {', '.join(CAT)}")
print(f"  Binarias 0/1 ({len(BIN)})      : {', '.join(BIN)}\n")

os.makedirs(os.path.dirname(SALIDA), exist_ok=True)
base.to_csv(SALIDA, index=False)
print(f"Base limpia guardada en {SALIDA}: {base.shape[0]} filas x {base.shape[1]} columnas")
