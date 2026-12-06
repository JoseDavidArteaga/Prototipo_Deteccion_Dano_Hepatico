import altair as alt
import pandas as pd
import streamlit as st

from config import UMBRAL_FASE4, UMBRAL_RECOMENDADO
from utils import hepatitis_prep as hp
from utils.ui import (encabezado, cargar_curva, cargar_desarrollo, cargar_importancia, cargar_metricas, cargar_test,
                      etiqueta_umbral, load_css, panel, stats_html, umbral_actual)

load_css()
encabezado("dashboard", "Dashboard del modelo")

met, curva, imp = cargar_metricas(), cargar_curva(), cargar_importancia()
u = umbral_actual()
clave = "0.14" if abs(u - UMBRAL_RECOMENDADO) < 1e-9 else str(UMBRAL_FASE4)
t, d = met["test"][clave], met["desarrollo_oof"][clave]

panel("Resumen", f"Desempeño con el umbral {etiqueta_umbral(u)}",
      "Modelo SVM con kernel RBF entrenado con 521 personas (train + validación). "
      "El test son 94 personas que el modelo nunca vio; el desarrollo usa predicciones fuera de fold (3 particiones).")

st.markdown(stats_html([
    (f"{t['deteccion_enfermos']*100:.0f} %", f"detección de enfermos en test ({t['detectados']}/{t['enfermos']}) · meta ≥ 90 %", ""),
    (f"{t['falsas_alarmas']*100:.1f} %", f"falsas alarmas en test ({t['falsas_alarmas_n']}/{t['donantes']}) · meta ≤ 10 %", "amber"),
    (f"{d['deteccion_enfermos']*100:.1f} %", "detección en desarrollo (fuera de fold, 64 enfermos)", ""),
    (f"{d['falsas_alarmas']*100:.1f} %", "falsas alarmas en desarrollo", "amber"),
    (f"{met['auc_alerta_test']:.3f}", "AUC de la alerta en test", ""),
]), unsafe_allow_html=True)

# ---------------------------------------------------------------- comparación con la práctica actual
st.subheader("Frente a lo que se hace hoy")
prev = 64 / 515   # prevalencia de enfermos entre enfermos y donantes del desarrollo
pa = met["practica_actual_desarrollo"]
estrategias = pd.DataFrame([
    {"Estrategia": "Pedir la prueba a todos", "det": 1.0, "fa": 1.0},
    {"Estrategia": "Práctica actual (rangos de referencia)", "det": pa["deteccion_enfermos"], "fa": pa["falsas_alarmas"]},
    {"Estrategia": f"Modelo (umbral {u:g})", "det": d["deteccion_enfermos"], "fa": d["falsas_alarmas"]},
])
estrategias["Pruebas por 1 000 personas"] = (1000 * (prev * estrategias["det"] + (1 - prev) * estrategias["fa"])).round()
estrategias["Enfermos perdidos por 1 000"] = (1000 * prev * (1 - estrategias["det"])).round(1)
c1, c2 = st.columns([1, 1], gap="large")
with c1:
    st.altair_chart(alt.Chart(estrategias).mark_bar(cornerRadiusEnd=4).encode(
        x=alt.X("Pruebas por 1 000 personas:Q"),
        y=alt.Y("Estrategia:N", sort=None, title=None, axis=alt.Axis(labelLimit=280)),
        color=alt.Color("Estrategia:N", legend=None, scale=alt.Scale(domain=list(estrategias["Estrategia"]),
                                                                    range=["#94A3B8", "#B45309", "#0F766E"])),
        tooltip=["Estrategia", "Pruebas por 1 000 personas", "Enfermos perdidos por 1 000"],
    ).properties(height=180), use_container_width=True)
with c2:
    tabla = estrategias.rename(columns={"Pruebas por 1 000 personas": "Pruebas / 1 000", "Enfermos perdidos por 1 000": "Perdidos / 1 000"})
    st.dataframe(tabla[["Estrategia", "Pruebas / 1 000", "Perdidos / 1 000"]], hide_index=True, use_container_width=True,
                 column_config={"Estrategia": st.column_config.TextColumn(width="medium")})
st.caption("Desarrollo fuera de fold, prevalencia del estudio (12,4 %). La práctica actual se aproxima con límites "
           "de referencia habituales en adultos; las unidades no están confirmadas por la fuente.")

# ---------------------------------------------------------------- curva del umbral
st.subheader("¿Por qué ese umbral?")
largo = curva.melt("umbral", var_name="Métrica", value_name="Proporción").replace(
    {"deteccion": "Detección de enfermos (C1)", "falsas_alarmas": "Falsas alarmas en sanos (C2)"})
zona = curva[(curva["deteccion"] >= 0.9) & (curva["falsas_alarmas"] <= 0.1)]
base = alt.Chart(largo).mark_line(strokeWidth=2.5).encode(
    x=alt.X("umbral:Q", title="Umbral sobre P(enfermo)"), y=alt.Y("Proporción:Q", scale=alt.Scale(domain=[0, 1])),
    color=alt.Color("Métrica:N", scale=alt.Scale(range=["#0F766E", "#B45309"]),
                    legend=alt.Legend(orient="bottom", labelLimit=320, title=None)))
capas = [base, alt.Chart(pd.DataFrame({"u": [u]})).mark_rule(strokeDash=[5, 4], color="#0F172A").encode(x="u:Q")]
if len(zona):
    capas.insert(0, alt.Chart(pd.DataFrame({"a": [zona["umbral"].min()], "b": [zona["umbral"].max()]}))
                 .mark_rect(opacity=0.12, color="#0F766E").encode(x="a:Q", x2="b:Q"))
st.altair_chart(alt.layer(*capas).properties(height=300), use_container_width=True)
st.caption(f"Zona sombreada: umbrales que cumplen C1 (detección ≥ 90 %) y C2 (falsas alarmas ≤ 10 %) a la vez "
           f"({zona['umbral'].min():.2f} a {zona['umbral'].max():.2f}). Línea discontinua: umbral elegido en la barra lateral.")

# ---------------------------------------------------------------- importancia y matriz de confusión
c1, c2 = st.columns(2, gap="large")
with c1:
    st.subheader("¿En qué se fija el modelo?")
    imp["Tipo"] = imp["variable"].map(lambda v: "Demográfica" if v in ("Age", "Sex") else ("Renal" if v == "CREA" else "Hepática"))
    st.altair_chart(alt.Chart(imp).mark_bar().encode(
        x=alt.X("importancia:Q", title="Caída del F1 macro al permutar"), y=alt.Y("variable:N", sort="-x", title=None),
        color=alt.Color("Tipo:N", scale=alt.Scale(domain=["Hepática", "Renal", "Demográfica"],
                                                  range=["#0F766E", "#B45309", "#94A3B8"])),
        tooltip=["variable", alt.Tooltip("importancia:Q", format=".3f")]).properties(height=320),
        use_container_width=True)
    st.caption("Importancia por permutación en test. 4 de las 5 primeras son marcadores hepáticos (criterio C3).")
with c2:
    st.subheader("Matriz de confusión (test)")
    nombres = [hp.CLASES[k] for k in range(5)]
    cm = pd.DataFrame(met["matriz_confusion_test"], index=[f"Real: {n}" for n in nombres], columns=nombres)
    st.dataframe(cm, use_container_width=True)
    st.caption("Clase más probable (5 categorías). La etapa es orientativa: hepatitis y fibrosis se confunden, "
               f"por eso la decisión usa la alerta binaria. F1 macro en test: {t['f1_macro']:.3f}.")

# ---------------------------------------------------------------- datos
st.subheader("Los datos")
datos = pd.concat([cargar_desarrollo(), cargar_test()])
dist = datos["target_label"].value_counts().reindex([hp.CLASES[k] for k in range(5)]).rename_axis("Clase").reset_index(name="Personas")
c1, c2 = st.columns([2, 3], gap="large")
with c1:
    st.altair_chart(alt.Chart(dist).mark_bar(color="#0F766E").encode(
        x=alt.X("Clase:N", sort=None, title=None), y="Personas:Q", tooltip=["Clase", "Personas"]).properties(height=260),
        use_container_width=True)
    st.caption("615 personas: 86,7 % donantes sanos y 75 enfermos.")
with c2:
    st.dataframe(datos[hp.FEATURES_ENTRADA + ["target_label"]].rename(columns={"target_label": "Diagnóstico"}),
                 height=300, use_container_width=True, hide_index=True)
