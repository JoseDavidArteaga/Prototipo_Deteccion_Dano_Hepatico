"""Genera los datos y artefactos que usa la app, reproduciendo las Fases 3 a 5 del notebook.

Pasos:
1. Limpia el CSV original con el mismo módulo de la Fase 3 (utils/hepatitis_prep.py).
2. Reproduce la partición estratificada y agrupada (train 429 / val 92 / test 94, semilla 42).
3. Entrena el modelo final de la Fase 4 (SVM RBF, C=0.1, gamma=0.01) con desarrollo = train + val.
4. Calcula métricas en test, la curva del umbral (fuera de fold), la importancia de variables
   y la comparación con la práctica actual (rangos de referencia).

Uso:  python export_models.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.inspection import permutation_importance
from sklearn.metrics import confusion_matrix, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import (CURVA_UMBRAL, DATASETS_DIR, DEV_CSV, EJEMPLO_LOTE, IMPORTANCIA, METRICAS,
                    MODELS_DIR, PLANTILLA_LOTE, RAW_CSV, SEED, TEST_CSV, UMBRAL_FASE4,
                    UMBRAL_RECOMENDADO)
from utils import hepatitis_prep as hp
from utils.modelo import construir_modelo, p_enfermo, regla_rangos

ENF = hp.CLASES_ENFERMO


def folds_agrupados(df, k=5, seed=SEED):
    """Folds estratificados sobre unidades agrupadas (misma lógica de la Fase 3)."""
    u = df.groupby("group_id", sort=False)["target"].first()
    fold_u = pd.Series(-1, index=u.index)
    for f, (_, te) in enumerate(StratifiedKFold(k, shuffle=True, random_state=seed).split(u.index, u.values)):
        fold_u.iloc[te] = f
    fold = df["group_id"].map(fold_u).values
    return [(np.where(fold != f)[0], np.where(fold == f)[0]) for f in range(k)]


def metricas(y, pred, alerta):
    y, pred, alerta = np.asarray(y), np.asarray(pred), np.asarray(alerta, bool)
    enf, don = np.isin(y, ENF), y == 0
    m = {"deteccion_enfermos": float(alerta[enf].mean()), "falsas_alarmas": float(alerta[don].mean()),
         "pruebas_pedidas": float(alerta.mean()), "enfermos": int(enf.sum()), "donantes": int(don.sum()),
         "detectados": int(alerta[enf].sum()), "falsas_alarmas_n": int(alerta[don].sum()),
         "f1_macro": float(f1_score(y, pred, labels=range(5), average="macro", zero_division=0))}
    for k, nombre in hp.CLASES.items():
        m[f"recall_{nombre.lower()}"] = float((pred[y == k] == k).mean()) if (y == k).any() else None
    return m


def main():
    MODELS_DIR.mkdir(exist_ok=True)
    raw = pd.read_csv(RAW_CSV)
    df, _, informe = hp.limpiar_dataset(raw)
    df["Category"] = raw.loc[df.index, "Category"].values

    # --- Partición (Fase 3): unidades = grupos de duplicados, en orden de aparición -------------
    unidades = df.groupby("group_id", sort=False).agg(target=("target", "first"))
    u_dev, u_test = train_test_split(unidades.index, test_size=0.15, stratify=unidades["target"],
                                     shuffle=True, random_state=SEED)
    u_train, u_val = train_test_split(u_dev, test_size=0.15 / 0.85, stratify=unidades.loc[u_dev, "target"],
                                      shuffle=True, random_state=SEED)
    split = pd.Series("train", index=unidades.index)
    split[u_val], split[u_test] = "val", "test"
    df["split"] = df["group_id"].map(split)
    dev = pd.concat([df[df["split"] == "train"], df[df["split"] == "val"]])
    test = df[df["split"] == "test"]
    conteo = {s: int((df["split"] == s).sum()) for s in ["train", "val", "test"]}
    assert conteo == {"train": 429, "val": 92, "test": 94}, conteo

    columnas = hp.FEATURES_ENTRADA + ["Category", "target", "target_label", "group_id"]
    dev[columnas].to_csv(DEV_CSV, index=False)
    test[columnas].to_csv(TEST_CSV, index=False)
    test[hp.FEATURES_ENTRADA + ["Category"]].to_csv(EJEMPLO_LOTE, index=False)
    test[hp.FEATURES_ENTRADA].head(3).to_csv(PLANTILLA_LOTE, index=False)

    X_dev, y_dev = dev[hp.FEATURES_ENTRADA], dev["target"]
    X_te, y_te = test[hp.FEATURES_ENTRADA], test["target"]

    # --- Modelo final (Fase 4) ----------------------------------------------------------------
    modelo = construir_modelo().fit(X_dev, y_dev)
    p_te, pred_te = p_enfermo(modelo, X_te), modelo.predict(X_te)

    # Umbral de la Fase 4: mayor umbral con recall >= 0.90 fuera de fold (semilla 42)
    enf_dev, don_dev = np.isin(y_dev, ENF), (y_dev == 0).values
    oof = {}
    for s in [42, 123, 2026]:
        proba = cross_val_predict(clone(modelo), X_dev, y_dev, cv=folds_agrupados(dev, seed=s), method="predict_proba")
        oof[s] = proba[:, ENF].sum(axis=1)
    candidatos = np.sort(np.unique(oof[42]))[::-1]
    umbral_oof = next(float(t) for t in candidatos if (oof[42][enf_dev] >= t).mean() >= 0.90)

    # Curva de operación (Fase 5): media de 3 particiones fuera de fold
    grid = np.round(np.arange(0.02, 0.99, 0.01), 2)
    curva = pd.DataFrame({"umbral": grid,
                          "deteccion": [np.mean([(oof[s][enf_dev] >= t).mean() for s in oof]) for t in grid],
                          "falsas_alarmas": [np.mean([(oof[s][don_dev] >= t).mean() for s in oof]) for t in grid]})
    curva.to_csv(CURVA_UMBRAL, index=False)

    # Importancia por permutación en test (criterio C3)
    imp = permutation_importance(modelo, X_te, y_te, scoring="f1_macro", n_repeats=30, random_state=SEED)
    pd.DataFrame({"variable": X_te.columns, "importancia": imp.importances_mean, "desv": imp.importances_std}) \
        .sort_values("importancia", ascending=False).to_csv(IMPORTANCIA, index=False)

    # Métricas
    met = {"umbral_fase4": UMBRAL_FASE4, "umbral_recomendado": UMBRAL_RECOMENDADO, "umbral_oof_reproducido": umbral_oof,
           "auc_alerta_test": float(roc_auc_score(np.isin(y_te, ENF), p_te)),
           "test": {str(t): metricas(y_te, pred_te, p_te >= t) for t in [UMBRAL_FASE4, UMBRAL_RECOMENDADO]},
           "desarrollo_oof": {str(t): {"deteccion_enfermos": float(np.mean([(oof[s][enf_dev] >= t).mean() for s in oof])),
                                       "falsas_alarmas": float(np.mean([(oof[s][don_dev] >= t).mean() for s in oof]))}
                              for t in [UMBRAL_FASE4, UMBRAL_RECOMENDADO]},
           "practica_actual_test": metricas(y_te, pred_te, regla_rangos(X_te)),
           "practica_actual_desarrollo": {"deteccion_enfermos": float(regla_rangos(X_dev)[enf_dev].mean()),
                                          "falsas_alarmas": float(regla_rangos(X_dev)[don_dev].mean())},
           "matriz_confusion_test": confusion_matrix(y_te, pred_te, labels=range(5)).tolist(),
           "tamanos": conteo, "limpieza": informe}
    METRICAS.write_text(json.dumps(met, indent=2, ensure_ascii=False), encoding="utf-8")

    t4 = met["test"][str(UMBRAL_FASE4)]
    print(f"Umbral fuera de fold reproducido: {umbral_oof:.4f} (Fase 4: {UMBRAL_FASE4})")
    print(f"Test con umbral {UMBRAL_FASE4}: {t4['detectados']}/{t4['enfermos']} enfermos, "
          f"{t4['falsas_alarmas_n']}/{t4['donantes']} falsas alarmas, F1 macro {t4['f1_macro']:.3f}")
    print("Top 5 importancia:", list(pd.read_csv(IMPORTANCIA)["variable"].head(5)))


if __name__ == "__main__":
    main()
