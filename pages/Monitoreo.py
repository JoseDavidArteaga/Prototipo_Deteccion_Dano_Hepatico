import numpy as np
import pandas as pd
import streamlit as st

from config import EJEMPLO_LOTE
from utils import hepatitis_prep as hp
from utils.modelo import p_enfermo, preparar_entrada
from utils.ui import encabezado, cargar_desarrollo, cargar_modelo, load_css, panel, stats_html, umbral_actual

load_css()
encabezado("activity", "Monitoreo del modelo")
panel("Mantenimiento", "¿Los datos nuevos se parecen a los de entrenamiento?",
      "Un modelo pierde validez si cambian los pacientes, el laboratorio o las unidades (deriva de datos). "
      "Esta página compara un lote nuevo con los datos de desarrollo mediante el índice PSI y la tasa de alertas.")


def psi(referencia, nuevo):
    """Population Stability Index: < 0,10 estable · 0,10–0,25 cambio moderado · > 0,25 cambio importante.
    Con lotes de menos de 200 registros se usan 5 tramos en vez de 10 para reducir el ruido."""
    ref, new = referencia.dropna(), nuevo.dropna()
    if len(new) < 5:
        return np.nan
    bins = 10 if len(new) >= 200 else 5
    cortes = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    cortes[0], cortes[-1] = -np.inf, np.inf
    a = np.histogram(ref, cortes)[0] / len(ref)
    b = np.histogram(new, cortes)[0] / len(new)
    a, b = np.clip(a, 1e-4, None), np.clip(b, 1e-4, None)
    return float(np.sum((b - a) * np.log(b / a)))


origen = st.radio("Lote a analizar", ["Último lote de la Predicción masiva", "Archivo de ejemplo (test)", "Subir un CSV"], horizontal=True)
X = None
if origen.startswith("Último"):
    X = st.session_state.get("lote")
    if X is None:
        st.info("Todavía no se ha procesado un lote en la página de Predicción masiva.")
elif origen.startswith("Archivo"):
    X = preparar_entrada(pd.read_csv(EJEMPLO_LOTE))
else:
    f = st.file_uploader("CSV con las mismas columnas de la predicción masiva", type="csv")
    if f is not None:
        try:
            X = preparar_entrada(pd.read_csv(f))
        except (ValueError, pd.errors.ParserError) as e:
            st.error(str(e))
if X is None:
    st.stop()

dev = cargar_desarrollo()
ref = hp.ClinicalCleaner().fit(dev[hp.FEATURES_ENTRADA]).transform(dev[hp.FEATURES_ENTRADA])
nuevo = hp.ClinicalCleaner().fit(X).transform(X)

filas = []
for c in hp.NUM_COLS:
    v = psi(ref[c], nuevo[c])
    estado = "—" if np.isnan(v) else ("Estable" if v < 0.10 else "Moderado" if v < 0.25 else "Importante")
    filas.append({"Variable": c, "Mediana entrenamiento": round(ref[c].median(), 1), "Mediana lote": round(nuevo[c].median(), 1),
                  "% vacíos lote": round(nuevo[c].isna().mean() * 100, 1), "PSI": None if np.isnan(v) else round(v, 3), "Estado": estado})
tabla = pd.DataFrame(filas)

u = umbral_actual()
tasa_lote = float((p_enfermo(cargar_modelo(), X) >= u).mean())
tasa_ref = float(((dev["target"].isin(hp.CLASES_ENFERMO)).mean()))
n_imp = int((tabla["Estado"] == "Importante").sum())
st.markdown(stats_html([
    (len(X), "registros en el lote", ""),
    (f"{tasa_lote*100:.1f} %", f"del lote recibe alerta (umbral {u:g})", "amber"),
    (f"{tasa_ref*100:.1f} %", "prevalencia de enfermos en entrenamiento", ""),
    (n_imp, "variables con cambio importante", "red" if n_imp else ""),
]), unsafe_allow_html=True)
COLOR_ESTADO = {"Estable": "background-color:#ECFDF5;color:#065F46;font-weight:600",
                "Moderado": "background-color:#FFFBEB;color:#92400E;font-weight:600",
                "Importante": "background-color:#FEF2F2;color:#991B1B;font-weight:600"}
st.dataframe(tabla.style.map(lambda e: COLOR_ESTADO.get(e, ""), subset=["Estado"]).format(precision=1).format(precision=3, subset=["PSI"], na_rep="—"),
             hide_index=True, use_container_width=True)
st.caption("PSI con 10 tramos (5 si el lote tiene menos de 200 registros). Con lotes pequeños el PSI es ruidoso: "
           "úselo como señal para revisar, no como prueba definitiva.")

st.subheader("Plan de monitoreo y mantenimiento")
st.markdown(
    """
| Qué se vigila | Frecuencia | Señal de alerta | Acción |
|---|---|---|---|
| Deriva de datos (PSI por variable) | Mensual | PSI > 0,25 en alguna variable | Revisar unidades y procedencia del laboratorio |
| Tasa de alertas | Mensual | Muy distinta de la esperada (13–17 % según el umbral, con la prevalencia del estudio) | Revisar umbral y población atendida |
| Detección y falsas alarmas (con resultados confirmados) | Trimestral | Detección < 90 % o falsas alarmas > 10 % | Recalibrar el umbral; si persiste, reentrenar |
| Desempeño por sexo y edad | Trimestral | Diferencias que se mantienen en el tiempo | Revisar equidad y datos de esos grupos |

**Reentrenamiento:** repetir las Fases 3 y 4 del notebook con los datos nuevos confirmados, comparar contra el modelo
actual con el mismo protocolo (validación cruzada agrupada y test aislado) y reemplazarlo solo si cumple C1, C2 y C3.
"""
)
