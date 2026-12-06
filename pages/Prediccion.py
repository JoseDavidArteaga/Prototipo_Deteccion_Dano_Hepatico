import altair as alt
import pandas as pd
import streamlit as st

from utils import hepatitis_prep as hp
from utils.icons import icono
from utils.modelo import fuera_de_rango, predecir, preparar_entrada
from utils.ui import encabezado, cargar_desarrollo, cargar_modelo, etiqueta_umbral, load_css, panel, umbral_actual

load_css()
encabezado("stethoscope", "Predicción individual")
panel("Análisis puntual", "Evalúe a una persona",
      "Ingrese la edad, el sexo y los análisis disponibles. Puede dejar vacío un análisis que no tenga: "
      "el modelo lo completa a partir de personas con un perfil parecido (imputación KNN).")

modelo = cargar_modelo()
u = umbral_actual()

# Valores de ejemplo: mediana de cada grupo en los datos de desarrollo
dev = cargar_desarrollo()
ejemplos = {"Vacío (escribir valores)": None}
for nombre in ["Donante", "Hepatitis", "Fibrosis", "Cirrosis"]:
    g = dev[dev["target_label"] == nombre]
    fila = g[hp.NUM_COLS].median().round(1).to_dict()
    fila["Sex"] = g["Sex"].mode().iat[0]
    ejemplos[f"Persona típica: {nombre.lower()}"] = fila
preset = st.selectbox("Cargar un ejemplo", list(ejemplos), help="Usa la mediana de cada grupo del conjunto de desarrollo.")
v = ejemplos[preset] or {}

AYUDA = {  # descripción y unidad supuesta (la fuente no documenta las unidades)
    "ALB": "Albúmina (g/L)", "ALP": "Fosfatasa alcalina (U/L)", "ALT": "Alanina aminotransferasa (U/L)",
    "AST": "Aspartato aminotransferasa (U/L)", "BIL": "Bilirrubina (µmol/L)", "CHE": "Colinesterasa (kU/L)",
    "CHOL": "Colesterol (mmol/L)", "CREA": "Creatinina (µmol/L)", "GGT": "Gamma-glutamil transferasa (U/L)",
    "PROT": "Proteínas totales (g/L)",
}

with st.form("formulario"):
    c1, c2 = st.columns(2)
    edad = c1.number_input("Edad (años)", min_value=18, max_value=100, value=int(v.get("Age", 47)))
    sexo = c2.selectbox("Sexo", ["m", "f"], index=0 if v.get("Sex", "m") == "m" else 1,
                        format_func=lambda s: "Masculino" if s == "m" else "Femenino")
    st.markdown("**Análisis de sangre** (deje vacío lo que no tenga)")
    cols = st.columns(5)
    valores = {}
    for i, c in enumerate(hp.LAB_COLS):
        valores[c] = cols[i % 5].number_input(c, min_value=0.0, value=v.get(c), step=0.1, format="%.1f",
                                              help=AYUDA[c] + " · unidad supuesta, no documentada por la fuente")
    enviar = st.form_submit_button("Evaluar", type="primary")

if enviar:
    entrada = pd.DataFrame([{"Age": edad, "Sex": sexo, **valores}])
    try:
        X = preparar_entrada(entrada)
    except ValueError as e:
        st.error(str(e))
        st.stop()
    r = predecir(modelo, X, u).iloc[0]
    p = r["P(enfermo)"]

    if r["Alerta"] == "Pedir prueba":
        clase, ico = ("alta", "alert-triangle") if p >= 0.5 else ("mod", "alert-circle")
        titulo = "Alerta: se recomienda la prueba confirmatoria"
    else:
        clase, ico, titulo = "baja", "check-circle", "Sin alerta: no se recomienda la prueba por ahora"
    st.markdown(f'<div class="result-alert {clase}">{icono(ico, 22)}<div><strong>{titulo}</strong><br>'
                f'Probabilidad de enfermedad hepática: <strong>{p*100:.1f} %</strong> '
                f'(umbral {etiqueta_umbral(u)}).</div></div>', unsafe_allow_html=True)

    c1, c2, c3 = st.columns(3)
    c1.metric("P(enfermo)", f"{p*100:.1f} %")
    c2.metric("Nivel de riesgo", r["Nivel de riesgo"])
    c3.metric("Etapa orientativa", r["Etapa orientativa"], help="La etapa no es fiable (hepatitis y fibrosis se confunden). Úsela solo como orientación.")

    probs = pd.DataFrame({"Clase": [hp.CLASES[k] for k in range(5)],
                          "Probabilidad": [r[f"P({hp.CLASES[k]})"] for k in range(5)]})
    st.altair_chart(alt.Chart(probs).mark_bar(cornerRadiusEnd=4).encode(
        x=alt.X("Probabilidad:Q", axis=alt.Axis(format="%"), scale=alt.Scale(domain=[0, 1])),
        y=alt.Y("Clase:N", sort=None, title=None),
        color=alt.condition(alt.datum.Clase == "Donante", alt.value("#94A3B8"), alt.value("#0F766E")),
        tooltip=["Clase", alt.Tooltip("Probabilidad:Q", format=".1%")]).properties(height=190), use_container_width=True)

    fuera = fuera_de_rango(X.iloc[0].to_dict())
    with st.expander("Valores fuera del rango de referencia y cociente AST/ALT", expanded=True):
        if fuera:
            st.markdown("\n".join(f"- {f}" for f in fuera))
        else:
            st.markdown("Ningún analito fuera de los rangos de referencia usados.")
        if X["AST"].notna().iat[0] and X["ALT"].notna().iat[0] and X["ALT"].iat[0] > 0:
            st.markdown(f"Cociente de De Ritis (AST/ALT): **{X['AST'].iat[0] / X['ALT'].iat[0]:.2f}** "
                        "(mayor que 1 sugiere daño crónico).")
    st.caption("Resultado de apoyo a la decisión: no constituye un diagnóstico y debe interpretarlo un profesional de salud.")
