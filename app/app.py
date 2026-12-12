"""
App de inferencia: riesgo de tristeza persistente en adolescentes
Modelo: regresión logística entrenada con CDC YRBS 2025 (modelo_final.py)
Ejecutar: streamlit run app.py
"""
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

AQUI = Path(__file__).parent
RUTAS_MODELO = [AQUI / "modelo_tristeza_logreg.pkl", AQUI.parent / "models" / "modelo_tristeza_logreg.pkl"]
PREVALENCIA = 0.356  # proporción de "Sí" en la base de entrenamiento

# --- Opciones de respuesta (redacción del cuestionario YRBS 2025) ----------------
USO_REDES = {
    "No uso redes sociales": 1, "Unas pocas veces al mes": 2, "Una vez a la semana": 3,
    "Unas pocas veces a la semana": 4, "Una vez al día": 5, "Varias veces al día": 6,
    "Aproximadamente una vez por hora": 7, "Más de una vez por hora": 8,
}
HORAS_SUENO = {"4 horas o menos": 4, "5 horas": 5, "6 horas": 6, "7 horas": 7,
               "8 horas": 8, "9 horas": 9, "10 horas o más": 10}
CERCANIA = {"Muy en desacuerdo": 1, "En desacuerdo": 2, "Ni de acuerdo ni en desacuerdo": 3,
            "De acuerdo": 4, "Muy de acuerdo": 5}
RAZA = {  # códigos raceeth del CDC; 1, 5 y 6 se agruparon en "Otro" al entrenar
    "Blanco/a": "7", "Hispano/a o latino/a": "4", "Negro/a o afroamericano/a": "3",
    "Asiático/a": "2", "Múltiple, hispano/a": "8", "Múltiple, no hispano/a": "9",
    "Indígena americano/a o nativo/a de Alaska": "Otro",
    "Medio Oriente o Norte de África": "Otro", "Nativo/a de Hawái o islas del Pacífico": "Otro",
}
NOMBRES = {
    "uso_redes": "Frecuencia de uso de redes sociales", "horas_sueno": "Horas de sueño",
    "dias_actividad_fisica": "Días de actividad física", "dias_desayuno": "Días que desayuna",
    "cercania_escuela": "Cercanía con la gente de su escuela", "sexo_Hombre": "Sexo",
    "bullying_escuela": "Bullying en la escuela", "ciberbullying": "Ciberbullying",
}


@st.cache_resource
def cargar_modelo():
    for ruta in RUTAS_MODELO:
        if ruta.exists():
            with open(ruta, "rb") as f:
                return pickle.load(f)
    st.error("No se encontró modelo_tristeza_logreg.pkl junto a app.py ni en ../models/")
    st.stop()


def contribuciones(paquete, caso):
    """Aporte de cada variable a los log-odds, relativo al perfil de referencia
    (numéricas en su promedio; mujer; raza/etnia blanca; sin bullying)."""
    pipe = paquete["pipeline"]
    z = pipe["prep"].transform(caso)[0]
    aporte = pd.Series(z * pipe["modelo"].coef_[0], index=pipe["prep"].get_feature_names_out())
    raza = aporte[aporte.index.str.startswith("raza_etnia_")].sum()
    aporte = aporte[~aporte.index.str.startswith("raza_etnia_")]
    aporte["raza_etnia"] = raza
    return aporte.rename(lambda n: NOMBRES.get(n, "Raza/etnia"))


# --- Interfaz -------------------------------------------------------------------
st.set_page_config(page_title="Riesgo de tristeza persistente", page_icon="🧭", layout="wide")
paquete = cargar_modelo()
umbral = paquete["umbral"]

st.title("Riesgo de tristeza persistente en adolescentes")
st.caption("Modelo de regresión logística entrenado con 7,294 respuestas de la encuesta "
           "CDC Youth Risk Behavior Survey 2025 · Equipo 3, Minería de Datos, Anáhuac Puebla")

tab_pred, tab_modelo = st.tabs(["Predicción", "Sobre el modelo"])

with tab_pred:
    col_form, col_res = st.columns([1, 1], gap="large")

    with col_form:
        with st.form("cuestionario"):
            st.subheader("Cuestionario")
            st.markdown("**Hábitos digitales y descanso**")
            redes = st.selectbox("¿Con qué frecuencia usas redes sociales?", list(USO_REDES), index=5)
            sueno = st.selectbox("En una noche de escuela, ¿cuántas horas duermes?", list(HORAS_SUENO), index=3)

            st.markdown("**Estilo de vida** (últimos 7 días)")
            actividad = st.slider("Días con al menos 60 minutos de actividad física", 0, 7, 3)
            desayuno = st.slider("Días que desayunaste", 0, 7, 4)

            st.markdown("**Entorno social** (últimos 12 meses)")
            bullying = st.radio("¿Sufriste bullying en la escuela?", ["No", "Sí"], horizontal=True)
            ciber = st.radio("¿Sufriste bullying electrónico (redes, mensajes)?", ["No", "Sí"], horizontal=True)
            cercania = st.select_slider("«Me siento cercano/a a la gente de mi escuela»",
                                        list(CERCANIA), value="De acuerdo")

            st.markdown("**Datos demográficos**")
            sexo = st.radio("Sexo", ["Mujer", "Hombre"], horizontal=True)
            raza = st.selectbox("Raza/etnia", list(RAZA))

            enviado = st.form_submit_button("Calcular riesgo", type="primary", width="stretch")

    caso = pd.DataFrame([{
        "uso_redes": USO_REDES[redes], "horas_sueno": HORAS_SUENO[sueno],
        "sexo": sexo, "raza_etnia": RAZA[raza],
        "dias_actividad_fisica": actividad, "dias_desayuno": desayuno,
        "bullying_escuela": int(bullying == "Sí"), "ciberbullying": int(ciber == "Sí"),
        "cercania_escuela": CERCANIA[cercania],
    }])

    with col_res:
        st.subheader("Resultado")
        if not enviado:
            st.info("Llena el cuestionario y presiona **Calcular riesgo**.")
        else:
            p = float(paquete["pipeline"].predict_proba(caso)[0, 1])
            en_riesgo = p >= umbral

            c1, c2 = st.columns(2)
            c1.metric("Probabilidad de tristeza persistente", f"{p:.0%}",
                      f"{(p - PREVALENCIA) * 100:+.0f} pts vs. promedio ({PREVALENCIA:.0%})",
                      delta_color="inverse")
            c2.metric("Clasificación", "En riesgo" if en_riesgo else "Sin riesgo elevado",
                      help=f"Se marca «En riesgo» cuando la probabilidad es ≥ {umbral:.0%} "
                           "(umbral de Youden).")
            st.progress(p, text=f"Umbral de decisión: {umbral:.0%}")
            if en_riesgo:
                st.warning("El perfil se parece al de estudiantes que reportaron sentirse tristes o sin "
                           "esperanza casi todos los días durante 2 semanas o más.")
            else:
                st.success("El perfil se parece más al de estudiantes que no reportaron tristeza persistente.")

            aporte = contribuciones(paquete, caso).sort_values()
            st.markdown("**¿Qué está moviendo la probabilidad?**")
            st.caption("Aporte de cada respuesta frente a un perfil de referencia "
                       "(valores promedio, mujer, blanca, sin bullying). Positivo = sube el riesgo.")
            suben = aporte[aporte > 0.05].sort_values(ascending=False)
            bajan = aporte[aporte < -0.05]
            cs, cb = st.columns(2)
            with cs:
                st.markdown("🔺 **Suben el riesgo**")
                for n, v in suben.items():
                    st.markdown(f"- {n} (×{np.exp(v):.2f} en los momios)")
                if suben.empty:
                    st.markdown("- Ninguna de forma notable")
            with cb:
                st.markdown("🔻 **Bajan el riesgo**")
                for n, v in bajan.items():
                    st.markdown(f"- {n} (×{np.exp(v):.2f} en los momios)")
                if bajan.empty:
                    st.markdown("- Ninguna de forma notable")

            with st.expander("Datos enviados al modelo"):
                st.dataframe(caso, hide_index=True)

        st.divider()
        st.caption("⚠️ Herramienta académica de tamizaje, **no es un diagnóstico**. Si tú o alguien "
                   "cercano se siente así, busca apoyo profesional. En México: **Línea de la Vida "
                   "800 911 2000** (24 horas, gratuita).")

with tab_modelo:
    st.subheader("Desempeño (validación cruzada estratificada, k = 10)")
    m = paquete["metricas_cv"]
    cols = st.columns(len(m))
    for col, (k, v) in zip(cols, m.items()):
        col.metric(k, f"{v:.3f}")
    st.caption(f"Métricas macro con umbral {umbral}. El umbral maximiza el índice de Youden "
               "(sensibilidad + especificidad − 1).")

    st.subheader("Razones de momios (OR)")
    tabla = pd.DataFrame(paquete["odds_ratios"]).T
    tabla = tabla[["variable", "OR", "IC95_inf", "IC95_sup", "p"]].sort_values("OR", ascending=False)
    tabla["Significativa"] = np.where(tabla["p"].astype(float) < 0.05, "Sí", "No")
    st.dataframe(tabla.rename(columns={"variable": "Variable", "IC95_inf": "IC 95% inf.",
                                       "IC95_sup": "IC 95% sup.", "p": "valor p"}),
                 hide_index=True, width="stretch",
                 column_config={"OR": st.column_config.NumberColumn(format="%.2f"),
                                "IC 95% inf.": st.column_config.NumberColumn(format="%.2f"),
                                "IC 95% sup.": st.column_config.NumberColumn(format="%.2f"),
                                "valor p": st.column_config.NumberColumn(format="%.1e")})
    st.caption("Numéricas por +1 desviación estándar. Referencias: mujer; raza/etnia blanca (código 7). "
               "OR > 1 aumenta el riesgo; OR < 1 protege.")

    st.subheader("Datos y limitaciones")
    st.markdown(
        "- **Fuente:** CDC Youth Risk Behavior Survey 2025, estudiantes de preparatoria de EE. UU. (14–18 años).\n"
        "- **Target:** Q26, tristeza o desesperanza casi diaria durante ≥ 2 semanas en el último año.\n"
        "- Estudio transversal: el modelo identifica **asociaciones**, no causas.\n"
        "- No usa los pesos muestrales de la encuesta; las probabilidades reflejan la muestra, "
        "no la población nacional.\n"
        "- Edad excluida: no fue significativa (p = 0.95)."
    )
