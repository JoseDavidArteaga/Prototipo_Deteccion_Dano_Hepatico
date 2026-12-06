"""Modelo final del proyecto (Fase 4) y funciones de predicción."""
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC

from config import SEED
from utils import hepatitis_prep as hp

ENF = hp.CLASES_ENFERMO

# Rangos de referencia habituales en adultos (aproximan la práctica actual; unidades supuestas, H7)
LIMITES = {"ALT": (">", 40), "AST": (">", 40), "GGT": (">", 60), "BIL": (">", 21),
           "ALP": (">", 130), "ALB": ("<", 35), "CHE": ("<", 5.3)}


def construir_modelo():
    """Pipeline de preparación de la Fase 3 + SVM elegida en la Fase 4."""
    prep = hp.construir_preprocesador(imputador="knn", vif_umbral=10.0, random_state=SEED)
    svm = SVC(C=0.1, gamma=0.01, class_weight="balanced", probability=True, random_state=SEED)
    return Pipeline([("prep", prep), ("modelo", svm)])


def p_enfermo(modelo, X):
    """Probabilidad de enfermedad = P(hepatitis) + P(fibrosis) + P(cirrosis)."""
    return modelo.predict_proba(X)[:, ENF].sum(axis=1)


def regla_rangos(X):
    """Práctica actual aproximada: alerta si algún analito está fuera de su rango de referencia."""
    Xl = hp.ClinicalCleaner().fit(X).transform(X)
    fuera = pd.DataFrame({c: (Xl[c] > v) if op == ">" else (Xl[c] < v) for c, (op, v) in LIMITES.items()})
    return fuera.any(axis=1).values


def fuera_de_rango(fila):
    """Lista de analitos fuera de su rango de referencia para una persona."""
    res = []
    for c, (op, v) in LIMITES.items():
        x = fila.get(c)
        if x is None or pd.isna(x):
            continue
        if (op == ">" and x > v) or (op == "<" and x < v):
            res.append(f"{c} = {x:g} ({'alto' if op == '>' else 'bajo'}; referencia {op.replace('>', '≤').replace('<', '≥')} {v:g})")
    return res


def preparar_entrada(df):
    """Valida un DataFrame de entrada y devuelve solo las 12 columnas que usa el modelo."""
    faltan = [c for c in hp.FEATURES_ENTRADA if c not in df.columns]
    if faltan:
        raise ValueError("Faltan columnas requeridas: " + ", ".join(faltan))
    X = df[hp.FEATURES_ENTRADA].copy()
    for c in hp.NUM_COLS:
        X[c] = pd.to_numeric(X[c], errors="coerce")
    if X["Age"].isna().any():
        raise ValueError("La edad (Age) es obligatoria en todos los registros.")
    sexo = hp.normalizar_sexo(X["Sex"])
    if sexo.isna().any():
        raise ValueError("Sex debe ser 'm' o 'f' (también se aceptan male/female, masculino/femenino).")
    lab_vacios = X[hp.LAB_COLS].isna().mean(axis=1)
    if (lab_vacios > 0.5).any():
        raise ValueError("Hay registros con más de la mitad de los análisis vacíos; el modelo no puede evaluarlos.")
    return X


def predecir(modelo, X, umbral):
    """Probabilidad de enfermedad, alerta y etapa orientativa para cada registro."""
    proba = modelo.predict_proba(X)
    p = proba[:, ENF].sum(axis=1)
    etapa = pd.Series(modelo.predict(X)).map(hp.CLASES).values
    nivel = np.select([p >= 0.5, p >= umbral], ["Alto", "Moderado"], "Bajo")
    res = pd.DataFrame({"P(enfermo)": p.round(4), "Alerta": np.where(p >= umbral, "Pedir prueba", "Sin alerta"),
                        "Nivel de riesgo": nivel, "Etapa orientativa": etapa}, index=X.index)
    for k, nombre in hp.CLASES.items():
        res[f"P({nombre})"] = proba[:, k].round(4)
    return res
