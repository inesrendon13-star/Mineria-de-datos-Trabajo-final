"""
Predicción de síntomas depresivos a partir del uso de redes sociales
Dataset: smmh.csv — Social Media and Mental Health (Kaggle, souvikahmed071)
Target: Q18 "How often do you feel depressed or down?" -> Bajo (1-3) / Alto (4-5)
"""
import pandas as pd

CSV = "data/raw/smmh.csv"
SEED = 42

# --- 1. Carga y renombrado ------------------------------------------------------
df = pd.read_csv(CSV)
df.columns = [
    "timestamp", "age", "gender", "relationship", "occupation", "organization",
    "uses_sm", "platforms", "time_sm",
    "q09_sin_proposito", "q10_distraccion_sm", "q11_inquietud",
    "q12_distraido", "q13_preocupacion", "q14_concentracion",
    "q15_comparacion", "q16_sentir_comparacion", "q17_validacion",
    "q18_deprimido", "q19_interes", "q20_sueno",
]
print(f"Dataset original: {df.shape[0]} filas x {df.shape[1]} columnas\n")

# --- 2. Limpieza de registros (auditoría) -------------------------------------
LIKERT = [c for c in df.columns if c.startswith("q")]

no_usuarios = df["uses_sm"] == "No"              # dicen no usar redes pero reportan uso
edad_invalida = df["age"] > 90                   # 91 años y "University Student"
respuesta_plana = df[LIKERT].nunique(axis=1) == 1  # mismo valor en las 12 Likert

eliminar = no_usuarios | edad_invalida | respuesta_plana
print("Registros eliminados:")
print(f"  No usuarios con uso reportado : {no_usuarios.sum()}")
print(f"  Edad inválida (> 90)          : {edad_invalida.sum()}")
print(f"  Respuestas planas             : {respuesta_plana.sum()}")
print(f"  Total (registros únicos)      : {eliminar.sum()}")
df = df[~eliminar].reset_index(drop=True)
print(f"Quedan {len(df)} filas\n")

# --- 3. Transformación de variables -------------------------------------------
# Género: respuestas libres minoritarias se agrupan en "Other"
df["gender"] = df["gender"].where(df["gender"].isin(["Male", "Female"]), "Other")

# Tiempo en redes: rangos -> punto medio en horas (variable ordinal numérica)
HORAS = {
    "Less than an Hour": 0.5, "Between 1 and 2 hours": 1.5,
    "Between 2 and 3 hours": 2.5, "Between 3 and 4 hours": 3.5,
    "Between 4 and 5 hours": 4.5, "More than 5 hours": 5.5,
}
df["horas_sm"] = df["time_sm"].map(HORAS)

# Plataformas: selección múltiple -> una columna 0/1 por plataforma + conteo
plataformas = df["platforms"].fillna("").str.get_dummies(sep=", ").add_prefix("usa_")
df = pd.concat([df, plataformas], axis=1)
df["n_plataformas"] = plataformas.sum(axis=1)

# --- 4. Variables eliminadas ---------------------------------------------------
FUGA = ["q12_distraido", "q13_preocupacion", "q14_concentracion", "q19_interes"]  # síntomas
SIN_SENAL = ["q16_sentir_comparacion"]                                           # AUC = 0.50
REDUNDANTES = ["organization"]           # 35 nulos/"N/A" y repite occupation
TECNICAS = ["timestamp", "uses_sm", "platforms", "time_sm"]  # ya transformadas o constantes
df = df.drop(columns=FUGA + SIN_SENAL + REDUNDANTES + TECNICAS)

# --- 5. Target binario -----------------------------------------------------------
y = (df.pop("q18_deprimido") >= 4).astype(int)   # 1 = Alto, 0 = Bajo
X = df

dist = y.map({0: "Bajo (1-3)", 1: "Alto (4-5)"}).value_counts()
print("Distribución del target:")
print(pd.DataFrame({"n": dist, "%": (dist / len(y) * 100).round(1)}).to_string())
print(f"Ratio de desbalance: {dist.max() / dist.min():.2f}\n")

NUM = ["age", "horas_sm", "n_plataformas", "q09_sin_proposito", "q10_distraccion_sm",
       "q11_inquietud", "q15_comparacion", "q17_validacion", "q20_sueno"]
CAT = ["gender", "relationship", "occupation"]
BIN = plataformas.columns.tolist()

print(f"Variables predictoras ({X.shape[1]}):")
print(f"  Numéricas/ordinales ({len(NUM)}): {', '.join(NUM)}")
print(f"  Categóricas ({len(CAT)})       : {', '.join(CAT)}")
print(f"  Plataformas 0/1 ({len(BIN)})   : {', '.join(BIN)}")
assert set(NUM + CAT + BIN) == set(X.columns), "Hay columnas sin clasificar"
print("\nCategorías:")
for c in CAT:
    print(f"  {c}: {X[c].value_counts().to_dict()}")
