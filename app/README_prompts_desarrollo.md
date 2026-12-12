# App: riesgo de tristeza persistente en adolescentes

**Equipo 3 · Minería de Datos · Maestría en Comunicación Digital e Hipermedia · Universidad Anáhuac Puebla**

Aplicación web en Streamlit que carga el modelo entrenado (`modelo_tristeza_logreg.pkl`, regresión
logística de scikit-learn) y estima en tiempo real la probabilidad de tristeza persistente a partir de
nueve respuestas del cuestionario CDC YRBS 2025.

## Cómo ejecutarla

```bash
pip install -r requirements.txt
streamlit run app.py
```

Se abre en `http://localhost:8501`. El archivo `modelo_tristeza_logreg.pkl` debe estar en la misma carpeta
que `app.py`. Si no está ahí, la app lo busca en `../models/`.

> El `.pkl` se generó con scikit-learn 1.7.2. La versión está fija en `requirements.txt` porque otra versión
> puede no cargar el modelo.

## Arquitectura

```
Formulario (Streamlit)  ->  DataFrame con 9 variables  ->  pipeline del .pkl
                                                           ├─ StandardScaler (numéricas)
                                                           ├─ OneHotEncoder  (sexo, raza/etnia)
                                                           └─ LogisticRegression
                                                                  │
                         probabilidad  <- predict_proba ──────────┘
                              │
          ├─ métrica: probabilidad vs. prevalencia (35.6 %)
          ├─ clasificación: "En riesgo" si p ≥ umbral (0.37, índice de Youden)
          └─ explicación: aporte de cada respuesta a los log-odds (coef × valor transformado)
```

| Archivo | Función |
|---|---|
| `app.py` | Interfaz, carga del modelo (`st.cache_resource`), inferencia y explicación |
| `modelo_tristeza_logreg.pkl` | Diccionario con `pipeline`, `umbral`, variables, categorías, rangos, métricas de CV y razones de momios |
| `requirements.txt` | Dependencias con la versión de scikit-learn fija |

La app tiene dos pestañas:

1. **Predicción:** cuestionario, probabilidad, clasificación, factores que suben o bajan el riesgo y aviso de
   que no es un diagnóstico, con el teléfono de la Línea de la Vida.
2. **Sobre el modelo:** métricas de validación cruzada, tabla de razones de momios con IC 95 % y limitaciones.

## Desarrollo con IA generativa (historial de prompts)

**Herramienta:** Claude (Anthropic, 2026), mediante Claude Code en Visual Studio Code.

El código lo generó el asistente. El equipo dio las indicaciones, revisó cada salida, ejecutó las pruebas
y tomó las decisiones de diseño: modelo, umbral y variables.

### 1. Prompt de arquitectura

> "Pues ahora sí rífate todo lo demás […]" (instrucción del equipo para completar los entregables del guion,
> incluida la app del Subproducto D).

El asistente propuso Streamlit por su integración directa con scikit-learn. La app lee el diccionario del
`.pkl` en lugar de reconstruir el preprocesamiento, así el escalado y el One-Hot son idénticos a los del
entrenamiento.

### 2. Carga del modelo e inferencia

- El `.pkl` guarda el **pipeline completo**: preprocesamiento y modelo. La app solo arma un `DataFrame` con
  las mismas columnas y la escala de la base limpia, por ejemplo horas de sueño de 4 a 10 y raza/etnia como
  código de texto del CDC.
- Las opciones del formulario reproducen la redacción del cuestionario YRBS 2025 (Q77, Q83, Q73, Q72, Q23,
  Q24, Q102, Q2 y raceeth), traducidas al español.
- Explicación de la predicción: como el modelo es lineal, el aporte de cada respuesta es
  `coeficiente × valor transformado`, y `exp(aporte)` se muestra como multiplicador de los momios.

### 3. Depuración

| Problema detectado | Corrección |
|---|---|
| Streamlit 1.65 marca `use_container_width` como obsoleto | Se cambió a `width="stretch"` |
| La tarjeta de clasificación mostraba una flecha ↑ sin sentido junto al umbral | El umbral se movió al texto de la barra de progreso y a la ayuda de la métrica |
| Los valores p de la tabla aparecían como `0.0e+0` | El `.pkl` los guardaba redondeados a 4 decimales; ahora se guardan completos |
| La raza/etnia aparecía como código ("Raza/etnia 9") | Se agregaron etiquetas en español según la guía del CDC. La tabla de la guía tiene una errata en la fila D; se usó el orden de las opciones de Q4 (D = hispano/latino) |

### 4. Pruebas

- `streamlit.testing.v1.AppTest` cargó la app sin excepciones. Un perfil de alto riesgo (ciberbullying,
  bullying, uso de redes más de una vez por hora, 4 horas de sueño) da 81 % con la clasificación
  "En riesgo". El perfil por defecto da 29 %, "Sin riesgo elevado".
- Prueba en navegador con Playwright: las capturas `figs/app_formulario.png`, `figs/app_resultado.png` y
  `figs/app_modelo.png` muestran la app funcionando.

## Limitaciones

- Es una herramienta académica de tamizaje, **no un diagnóstico clínico**.
- El modelo se entrenó con estudiantes de preparatoria de EE. UU. de 14 a 18 años. Aplicarlo a otra
  población requiere validarlo antes.
- No usa los pesos muestrales de la encuesta: las probabilidades reflejan la muestra, no la población
  nacional.

## Referencia de IA

Anthropic. (2026). *Claude* (Versión Claude Opus 5.5) [Modelo de lenguaje grande]. https://claude.ai
