import streamlit as st

from utils.icons import icono

from config import APP_TITLE, UMBRAL_FASE4, UMBRAL_RECOMENDADO

st.set_page_config(page_title=APP_TITLE, page_icon=":material/monitor_heart:", layout="wide", initial_sidebar_state="expanded")

paginas = [
    st.Page("pages/Inicio.py", title="Inicio", icon=":material/home:", default=True),
    st.Page("pages/Dashboard.py", title="Dashboard", icon=":material/dashboard:"),
    st.Page("pages/Prediccion.py", title="Predicción individual", icon=":material/stethoscope:"),
    st.Page("pages/Prediccion_Masiva.py", title="Predicción masiva", icon=":material/upload_file:"),
    st.Page("pages/Monitoreo.py", title="Monitoreo", icon=":material/monitoring:"),
    st.Page("pages/Acerca.py", title="Acerca", icon=":material/info:"),
]
pg = st.navigation(paginas)

# Barra lateral común: el umbral de alerta se comparte entre todas las páginas
with st.sidebar:
    st.markdown(f'<div class="brand">{icono("heart-pulse", 26)}<span>Daño hepático</span></div>', unsafe_allow_html=True)
    st.caption("Prototipo CRISP-DM · Fase 6")
    opciones = {f"{UMBRAL_RECOMENDADO:.2f} · recomendado (Fase 5)": UMBRAL_RECOMENDADO,
                f"{UMBRAL_FASE4:.3f} · elegido en la Fase 4": UMBRAL_FASE4}
    elegido = st.radio("Umbral de alerta sobre P(enfermo)", list(opciones), index=0,
                       help="Se recomienda pedir la prueba confirmatoria cuando la probabilidad de enfermedad "
                            "supera este valor. 0,14 detecta más enfermos con algo más de falsas alarmas.")
    st.session_state["umbral"] = opciones[elegido]
    st.markdown('<p class="note">Herramienta de apoyo a la decisión: no reemplaza el criterio clínico.</p>',
                unsafe_allow_html=True)

pg.run()
