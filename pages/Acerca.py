import sklearn
import streamlit as st

from config import APP_TITLE
from utils.ui import encabezado, load_css, panel

load_css()
encabezado("info", "Acerca del prototipo")
panel("Contexto", APP_TITLE,
      "Prototipo académico que despliega el modelo construido con la metodología CRISP-DM "
      "(Fases 1 a 5) para apoyar la decisión de a quién ofrecer primero una prueba confirmatoria de daño hepático.")

st.markdown(
    """
<div class="card-grid">
  <div class="card"><h4>Datos</h4><p>HCV data (UCI Machine Learning Repository, dataset 571): 615 personas con edad, sexo,
  10 análisis de sangre y diagnóstico (donante, sospechoso, hepatitis, fibrosis, cirrosis).</p></div>
  <div class="card"><h4>Modelo</h4><p>SVM con kernel RBF (C = 0,1; gamma = 0,01; pesos de clase balanceados) dentro de un pipeline
  que limpia, crea el cociente AST/ALT, aplica Yeo-Johnson, imputa con KNN y selecciona variables por VIF.</p></div>
  <div class="card"><h4>Alerta</h4><p>Se recomienda la prueba cuando P(enfermo) = P(hepatitis) + P(fibrosis) + P(cirrosis)
  supera el umbral (0,14 recomendado; 0,257 elegido en la Fase 4).</p></div>
</div>
""",
    unsafe_allow_html=True,
)

st.subheader("Uso responsable")
st.markdown(
    """
- Es una **herramienta de apoyo**: no es un diagnóstico ni reemplaza el criterio del profesional de salud.
- La **etapa** que muestra la app es solo orientativa: el modelo no distingue bien hepatitis de fibrosis.
- Fue entrenado con **pocos datos de un único origen** (75 enfermos); antes de un uso real requiere validación externa.
- Las **unidades** de los analitos no están documentadas por la fuente; se asumen las convencionales.
- La detección fue algo menor en mujeres y en menores de 45 años (diferencia no concluyente): debe vigilarse.
"""
)

st.subheader("Detalles técnicos")
st.markdown(
    f"""
- Python · Streamlit · scikit-learn {sklearn.__version__} · pandas · Altair.
- El modelo se reentrena al iniciar la sesión con los datos de desarrollo (521 personas), igual que en la Fase 4,
  para no depender de un archivo binario atado a una versión de scikit-learn.
- `export_models.py` reproduce la partición, el modelo y las métricas a partir del CSV original.
- Autor: Jose David Arteaga Fernández · Curso de Inteligencia de Datos · Proyecto CRISP-DM.
"""
)
