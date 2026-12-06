import streamlit as st

from config import UMBRAL_FASE4, UMBRAL_RECOMENDADO
from utils.icons import icono
from utils.ui import cargar_metricas, etiqueta_umbral, load_css, stats_html, umbral_actual

load_css()
met = cargar_metricas()
u = umbral_actual()
clave = "0.14" if abs(u - UMBRAL_RECOMENDADO) < 1e-9 else str(UMBRAL_FASE4)
t, d, pa = met["test"][clave], met["desarrollo_oof"][clave], met["practica_actual_desarrollo"]
prev = 64 / 515   # prevalencia de enfermos entre enfermos y donantes del desarrollo
pruebas = lambda det, fa: prev * det + (1 - prev) * fa
reduccion = 1 - pruebas(d["deteccion_enfermos"], d["falsas_alarmas"]) / pruebas(pa["deteccion_enfermos"], pa["falsas_alarmas"])

st.markdown(
    """
    <div class="hero">
        <div class="kicker">Proyecto CRISP-DM · Prototipo de despliegue</div>
        <h1>Detección temprana de daño hepático</h1>
        <p>Usa los análisis de sangre de rutina (edad, sexo y 10 analitos) para estimar la probabilidad de
        hepatitis, fibrosis o cirrosis y decidir a quién ofrecerle primero una prueba confirmatoria.</p>
        <div class="badges">
            <span class="badge">SVM (kernel RBF)</span><span class="badge">HCV data · UCI</span>
            <span class="badge">Predicción individual y masiva</span><span class="badge">Monitoreo de deriva</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

st.markdown(stats_html([
    (f"{t['detectados']}/{t['enfermos']}", "enfermos detectados en el test", ""),
    (f"{t['falsas_alarmas_n']}/{t['donantes']}", "donantes sanos con falsa alarma", "amber"),
    (f"−{reduccion*100:.0f} %", "pruebas confirmatorias frente a revisar rangos de referencia", ""),
    ("4 de 5", "variables más influyentes con sentido clínico", ""),
]), unsafe_allow_html=True)
st.caption(f"Umbral {etiqueta_umbral(u)}. Detección y falsas alarmas: test (94 personas que el modelo nunca vio). "
           "Reducción de pruebas: desarrollo fuera de fold, con la prevalencia del estudio (Fase 5).")

st.markdown(
    f"""
    <div class="card-grid">
        <div class="card"><h4>{icono("dashboard")} Dashboard</h4><p>Desempeño del modelo, comparación con la práctica actual, curva del umbral e importancia de las variables.</p></div>
        <div class="card"><h4>{icono("stethoscope")} Predicción individual</h4><p>Ingrese los análisis de una persona y obtenga su probabilidad de enfermedad y la recomendación de alerta.</p></div>
        <div class="card"><h4>{icono("upload")} Predicción masiva</h4><p>Suba un CSV con muchos registros y descargue las probabilidades y alertas de cada uno.</p></div>
        <div class="card"><h4>{icono("activity")} Monitoreo</h4><p>Compare un lote nuevo con los datos de entrenamiento para detectar cambios (deriva) antes de confiar en el modelo.</p></div>
    </div>
    """,
    unsafe_allow_html=True,
)

st.info("Elija el umbral de alerta en la barra lateral y luego una página del menú. "
        "El resultado es un apoyo a la decisión clínica: no es un diagnóstico.")
