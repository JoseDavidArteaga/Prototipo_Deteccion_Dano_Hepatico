from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATASETS_DIR = BASE_DIR / "datasets"
MODELS_DIR = BASE_DIR / "models"

APP_TITLE = "Detección Temprana de Daño Hepático"
SEED = 42

RAW_CSV = DATASETS_DIR / "HepatitisCdata.csv"        # dataset original (UCI, dataset 571)
DEV_CSV = DATASETS_DIR / "desarrollo.csv"            # train + validación (521 personas)
TEST_CSV = DATASETS_DIR / "test.csv"                 # test aislado (94 personas)
EJEMPLO_LOTE = DATASETS_DIR / "ejemplo_lote.csv"     # archivo de ejemplo para la predicción masiva
PLANTILLA_LOTE = DATASETS_DIR / "plantilla_lote.csv"

METRICAS = MODELS_DIR / "metricas.json"
CURVA_UMBRAL = MODELS_DIR / "curva_umbral.csv"
IMPORTANCIA = MODELS_DIR / "importancia.csv"

# Umbrales sobre P(enfermo) = P(hepatitis) + P(fibrosis) + P(cirrosis)
UMBRAL_FASE4 = 0.257         # elegido en la Fase 4 (fuera de fold, detección >= 90 %)
UMBRAL_RECOMENDADO = 0.14    # recomendado en la Fase 5 (mínimo costo, más margen para C1)
