import numpy as np
import pandas as pd
import streamlit as st

from config import EJEMPLO_LOTE, PLANTILLA_LOTE
from utils import hepatitis_prep as hp
from utils.modelo import predecir, preparar_entrada
from utils.ui import encabezado, cargar_modelo, etiqueta_umbral, load_css, panel, stats_html, umbral_actual

load_css()
encabezado("upload", "Predicción masiva")
panel("Carga por lote", "Evalúe muchas personas a la vez",
      "Suba un CSV con las columnas <strong>Age, Sex, ALB, ALP, ALT, AST, BIL, CHE, CHOL, CREA, GGT, PROT</strong>. "
      "Puede dejar celdas vacías en los análisis. Si el archivo trae la columna <strong>Category</strong> "
      "(diagnóstico real), la app también mide qué tan bien acertó.")

c1, c2 = st.columns(2)
c1.download_button("Descargar plantilla", PLANTILLA_LOTE.read_bytes(), "plantilla_lote.csv", "text/csv",
                   use_container_width=True, icon=":material/description:")
c2.download_button("Descargar ejemplo (94 personas del test, con diagnóstico)", EJEMPLO_LOTE.read_bytes(),
                   "ejemplo_lote.csv", "text/csv", use_container_width=True, icon=":material/table_view:")

archivo = st.file_uploader("Seleccione un archivo CSV", type="csv")
usar_ejemplo = st.checkbox("O usar directamente el archivo de ejemplo")
if archivo is None and not usar_ejemplo:
    st.stop()

try:
    datos = pd.read_csv(archivo) if archivo is not None else pd.read_csv(EJEMPLO_LOTE)
    X = preparar_entrada(datos)
except (UnicodeDecodeError, pd.errors.ParserError, ValueError) as e:
    st.error(f"No fue posible procesar el archivo: {e}")
    st.stop()

st.session_state["lote"] = X          # disponible para la página de Monitoreo
u = umbral_actual()
res = pd.concat([datos.reset_index(drop=True), predecir(cargar_modelo(), X, u).reset_index(drop=True)], axis=1)

n_alerta = int((res["Alerta"] == "Pedir prueba").sum())
st.markdown(stats_html([
    (len(res), "registros evaluados", ""),
    (n_alerta, f"con alerta (umbral {etiqueta_umbral(u)})", "red"),
    (f"{n_alerta / len(res) * 100:.1f} %", "pruebas confirmatorias pedidas", "amber"),
    (int((res["Nivel de riesgo"] == "Alto").sum()), "con riesgo alto (P ≥ 50 %)", "red"),
]), unsafe_allow_html=True)

# Si el archivo trae el diagnóstico real, se evalúa la alerta
if "Category" in datos.columns:
    y = hp.codificar_objetivo(datos["Category"].reset_index(drop=True))["target"]
    if y.notna().all():
        alerta = (res["Alerta"] == "Pedir prueba").values
        enf, don = np.isin(y, hp.CLASES_ENFERMO), (y == 0).values
        st.success(f"Con diagnóstico real: detectó {int(alerta[enf].sum())} de {int(enf.sum())} enfermos "
                   f"y dio {int(alerta[don].sum())} falsas alarmas entre {int(don.sum())} donantes sanos.")

filtro = st.radio("Mostrar", ["Todos", "Con alerta", "Sin alerta"], horizontal=True)
vista = res if filtro == "Todos" else res[res["Alerta"] == ("Pedir prueba" if filtro == "Con alerta" else "Sin alerta")]
vista = vista.sort_values("P(enfermo)", ascending=False)
st.caption(f"Mostrando {len(vista)} de {len(res)} registros, ordenados de mayor a menor riesgo.")
st.dataframe(vista, height=420, use_container_width=True, hide_index=True,
             column_config={"P(enfermo)": st.column_config.ProgressColumn("P(enfermo)", format="%.3f", min_value=0, max_value=1)})
st.download_button("Descargar resultados", vista.to_csv(index=False).encode("utf-8"),
                   "predicciones_dano_hepatico.csv", "text/csv", icon=":material/download:")
