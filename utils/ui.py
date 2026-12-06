"""Componentes compartidos: estilos, carga cacheada del modelo y de los datos."""
import json

import pandas as pd
import streamlit as st

from config import (BASE_DIR, CURVA_UMBRAL, DEV_CSV, IMPORTANCIA, METRICAS, TEST_CSV,
                    UMBRAL_FASE4, UMBRAL_RECOMENDADO)
from utils import hepatitis_prep as hp
from utils.icons import icono
from utils.modelo import construir_modelo


def load_css():
    st.markdown(f"<style>{(BASE_DIR / 'assets' / 'style.css').read_text(encoding='utf-8')}</style>",
                unsafe_allow_html=True)


@st.cache_data
def cargar_desarrollo():
    return pd.read_csv(DEV_CSV)


@st.cache_data
def cargar_test():
    return pd.read_csv(TEST_CSV)


@st.cache_data
def cargar_metricas():
    return json.loads(METRICAS.read_text(encoding="utf-8"))


@st.cache_data
def cargar_curva():
    return pd.read_csv(CURVA_UMBRAL)


@st.cache_data
def cargar_importancia():
    return pd.read_csv(IMPORTANCIA)


@st.cache_resource(show_spinner="Entrenando el modelo final (una vez por sesión)...")
def cargar_modelo():
    """Reentrena el modelo final con los mismos datos de desarrollo de la Fase 4.
    Entrenar al iniciar evita depender de un .joblib atado a una versión concreta de scikit-learn."""
    dev = cargar_desarrollo()
    return construir_modelo().fit(dev[hp.FEATURES_ENTRADA], dev["target"])


def encabezado(nombre_icono, titulo):
    """Título de página con icono en un recuadro de color."""
    st.markdown(f'<div class="page-head"><span class="page-ico">{icono(nombre_icono, 26)}</span><h1>{titulo}</h1></div>',
                unsafe_allow_html=True)


def umbral_actual():
    return st.session_state.get("umbral", UMBRAL_RECOMENDADO)


def stats_html(items):
    """items: lista de (valor, texto, clase_css)."""
    celdas = "".join(f'<div class="stat"><div class="v {c}">{v}</div><div class="t">{t}</div></div>' for v, t, c in items)
    return f'<div class="stat-grid">{celdas}</div>'


def panel(label, titulo, texto):
    st.markdown(f'<div class="panel"><span class="label">{label}</span><h3>{titulo}</h3><p>{texto}</p></div>',
                unsafe_allow_html=True)


def etiqueta_umbral(u):
    if abs(u - UMBRAL_RECOMENDADO) < 1e-9:
        return f"{u:.2f} (recomendado, Fase 5)"
    if abs(u - UMBRAL_FASE4) < 1e-9:
        return f"{u:.3f} (elegido en la Fase 4)"
    return f"{u:.2f}"
