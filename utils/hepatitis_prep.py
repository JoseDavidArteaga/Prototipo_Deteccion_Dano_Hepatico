# ==========================================================================================
# hepatitis_prep.py · Módulo de preparación de datos (CRISP-DM · Fase 3)
# Proyecto: Detección temprana de daño hepático (HCV data, UCI dataset 571)
# ------------------------------------------------------------------------------------------
# FUENTE ÚNICA DE VERDAD: la limpieza que se ejecuta en el notebook y la que ejecuta el
# pipeline serializado (producción) son exactamente estas funciones. Así se garantiza
# paridad entrenamiento/inferencia y el pipeline .joblib puede cargarse en otra sesión
# importando este módulo.
# PARTE 1 (este bloque): esquema, reglas de limpieza y reporte de calidad.
# PARTE 2 (se agrega en el Paso 2): transformadores scikit-learn y fábrica del pipeline.
# ==========================================================================================
import re
import unicodedata
import numpy as np
import pandas as pd

# ---------------- 1. Esquema y constantes del dominio ----------------
ID_RAW, ID_COL, TARGET_RAW = 'Unnamed: 0', 'record_id', 'Category'
LAB_COLS = ['ALB', 'ALP', 'ALT', 'AST', 'BIL', 'CHE', 'CHOL', 'CREA', 'GGT', 'PROT']
NUM_COLS = ['Age'] + LAB_COLS                 # 11 numéricas de entrada
CAT_COLS = ['Sex']                            # 1 categórica de entrada
FEATURES_ENTRADA = ['Age', 'Sex'] + LAB_COLS  # lo único que el modelo puede recibir

# Codificación del objetivo: orden clínico (0 = sano ... 4 = daño más avanzado)
CLASES = {0: 'Donante', 1: 'Sospechoso', 2: 'Hepatitis', 3: 'Fibrosis', 4: 'Cirrosis'}
CODIGO_A_CLASE = {'0': 0, '0s': 1, '1': 2, '2': 3, '3': 4}   # prefijo del texto original
CLASES_ENFERMO = [2, 3, 4]                    # definición de "enfermo" de la Fase 1 (C1)

# Variables cuya precisión de registro difiere entre donantes y pacientes (Fase 2, A5)
COLS_PRECISION_ENTERA = ['ALB', 'BIL', 'CREA']

# Variantes aceptadas de sexo -> forma canónica ('m'/'f'); lo no reconocido pasa a NaN
SEXO_CANONICO = {'m': 'm', 'male': 'm', 'masculino': 'm', 'h': 'm', 'hombre': 'm',
                 'f': 'f', 'female': 'f', 'femenino': 'f', 'mujer': 'f'}

# Criterios de inclusión (población objetivo: adultos con diagnóstico y panel suficiente)
EDAD_MIN, EDAD_MAX = 18, 100
MAX_FRAC_LAB_FALTANTE = 0.5


# ---------------- 2. Estandarización de texto / encoding ----------------
def normalizar_texto(serie):
    """Unicode NFKC + espacios colapsados + strip + minúsculas. Los NaN se conservan."""
    def _norm(v):
        if pd.isna(v):
            return np.nan
        v = unicodedata.normalize('NFKC', str(v))      # unifica anchos/compatibilidad Unicode
        return re.sub(r'\s+', ' ', v).strip().lower()  # espacios múltiples, bordes, mayúsculas
    return serie.map(_norm)


def normalizar_sexo(serie):
    """Lleva cualquier variante a 'm'/'f'; lo no reconocido queda como NaN (se imputa luego)."""
    return normalizar_texto(serie).map(SEXO_CANONICO)


def codificar_objetivo(serie):
    """'0=Blood Donor' -> 0 ... '3=Cirrhosis' -> 4. Se basa en el PREFIJO del código, no en
    el texto libre, para tolerar variaciones de escritura. No reconocido -> NaN."""
    codigo = normalizar_texto(serie).str.extract(r'^\s*(\d+s?)\s*=', expand=False)
    target = codigo.map(CODIGO_A_CLASE)
    return pd.DataFrame({'target': target,
                         'target_label': target.map(CLASES),
                         'target_bin': target.isin(CLASES_ENFERMO).astype(int)},
                        index=serie.index)


# ---------------- 3. Reglas clínicas fila a fila (SIN estado => sin fuga) ----------------
def _redondeo_clinico(x):
    """Redondeo 'half-up' (7.5 -> 8), el habitual en informes de laboratorio."""
    return np.floor(x + 0.5)


def aplicar_reglas_clinicas(X, armonizar_precision=True):
    """Aplica reglas deterministas que NO aprenden nada de los datos (no hay .fit), por lo
    que pueden ejecutarse antes de la partición sin riesgo de fuga.
    Devuelve (X_limpio, flags) donde flags documenta cada corrección por registro."""
    X = X.copy()
    flags = pd.DataFrame(index=X.index)

    # R1. Texto: forma canónica de Sex
    if 'Sex' in X:
        sexo_original = X['Sex']
        X['Sex'] = normalizar_sexo(X['Sex'])
        flags['sex_no_reconocido'] = X['Sex'].isna() & sexo_original.notna()

    num = [c for c in NUM_COLS if c in X]
    # R2. Tipos: coerción numérica; texto como '?' o '-' pasa a NaN y se marca
    nulos_antes = X[num].isna()
    X[num] = X[num].apply(pd.to_numeric, errors='coerce')
    flags['texto_en_numerica'] = (X[num].isna() & ~nulos_antes).any(axis=1)

    # R3. Dominio: una concentración/actividad <= 0 es imposible -> NaN
    labs = [c for c in LAB_COLS if c in X]
    no_pos = X[labs] <= 0
    flags['analito_no_positivo'] = no_pos.any(axis=1)
    X[labs] = X[labs].mask(no_pos)

    # R4. Edad fuera del rango de la población objetivo -> NaN (el registro se evalúa en E3)
    if 'Age' in X:
        fuera = ~X['Age'].between(EDAD_MIN, EDAD_MAX) & X['Age'].notna()
        flags['edad_fuera_rango'] = fuera
        X.loc[fuera, 'Age'] = np.nan

    # R5. Coherencia lógica: la albúmina es parte de la proteína total => ALB <= PROT.
    #     Si se viola, el valor no fiable es ALB (Fase 2: ID 217, ALB=82.2 es el máximo
    #     absoluto y está fuera de 3xIQR) -> ALB = NaN para que la imputación lo reemplace.
    if {'ALB', 'PROT'} <= set(X.columns):
        viol = X['ALB'] > X['PROT']
        flags['alb_mayor_que_prot'] = viol
        X.loc[viol, 'ALB'] = np.nan

    # R6. Armonización de precisión (Fase 2, A5): ALB y BIL vienen sin decimales en
    #     pacientes y con 1 decimal en donantes; CREA al revés. Se lleva TODO a la precisión
    #     común más gruesa (entero) para que el modelo no pueda aprender "cómo se escribió
    #     el número" (atajo de lote) en vez de la fisiología.
    if armonizar_precision:
        for c in [c for c in COLS_PRECISION_ENTERA if c in X]:
            X[c] = _redondeo_clinico(X[c])
    return X, flags


# ---------------- 4. Limpieza completa del dataset de entrenamiento ----------------
def limpiar_dataset(df_raw, armonizar_precision=True):
    """Pipeline de limpieza (pandas) para el dataset etiquetado. Devuelve:
       df_limpio : ID + predictores limpios + objetivo codificado + grupo de duplicados
       flags     : banderas de QA por registro (NO son predictores)
       informe   : conteos de cada criterio de exclusión / corrección"""
    df = df_raw.copy()
    # Encabezados: NFKC + strip; la columna índice heredada se renombra a 'record_id'
    df.columns = [unicodedata.normalize('NFKC', str(c)).strip() for c in df.columns]
    df = df.rename(columns={ID_RAW: ID_COL})

    y = codificar_objetivo(df[TARGET_RAW])
    X, flags = aplicar_reglas_clinicas(df[FEATURES_ENTRADA], armonizar_precision)
    out = pd.concat([df[[ID_COL]], X, y], axis=1)

    # Duplicados PARCIALES: mismos 10 analitos con distinta edad/sexo (Fase 2, A2).
    # Se calculan sobre los valores ORIGINALES (antes de redondear) para no crear falsos
    # duplicados por la armonización. Ambos registros se conservan, pero comparten un
    # group_id para que nunca queden repartidos entre train y test (fuga por individuo).
    labs_orig = df[LAB_COLS].apply(pd.to_numeric, errors='coerce')
    completos = labs_orig.notna().all(axis=1)
    es_dup = labs_orig.duplicated(keep=False) & completos
    primer_id = df.groupby(LAB_COLS, dropna=False)[ID_COL].transform('min')
    out['group_id'] = np.where(es_dup, primer_id, df[ID_COL]).astype(int)
    flags['duplicado_parcial_lab'] = es_dup

    # Criterios de EXCLUSIÓN (se cuentan aunque resulten 0, para dejar evidencia)
    frac_lab_nan = out[LAB_COLS].isna().mean(axis=1)
    excl = pd.DataFrame({
        'E1_objetivo_ausente_o_no_reconocido': out['target'].isna(),
        'E2_edad_ausente_o_fuera_de_rango': out['Age'].isna(),
        'E3_mas_de_50pct_analitos_faltantes': frac_lab_nan > MAX_FRAC_LAB_FALTANTE,
        'E4_duplicado_exacto_de_predictores_y_objetivo':
            out.duplicated(subset=FEATURES_ENTRADA + ['target'], keep='first'),
    })
    informe = {'registros_entrada': int(len(df))}
    informe.update({k: int(v.sum()) for k, v in excl.items()})
    informe['correcciones_alb_mayor_que_prot'] = int(flags['alb_mayor_que_prot'].sum())
    informe['analitos_no_positivos'] = int(flags['analito_no_positivo'].sum())
    informe['texto_en_numericas'] = int(flags['texto_en_numerica'].sum())
    informe['sex_no_reconocido'] = int(flags['sex_no_reconocido'].sum())
    informe['registros_en_duplicados_parciales'] = int(es_dup.sum())

    keep = ~excl.any(axis=1)
    out, flags = out.loc[keep].copy(), flags.loc[keep].copy()
    out['target'] = out['target'].astype(int)
    informe['registros_salida'] = int(len(out))
    return out, flags, informe


# ---------------- 5. Reporte de calidad reutilizable (antes/después) ----------------
def reporte_calidad(df, nombre):
    """Indicadores de calidad comparables entre el dato crudo y el limpio."""
    labs = [c for c in LAB_COLS if c in df]
    feats = [c for c in FEATURES_ENTRADA if c in df]
    objetivo = 'target' if 'target' in df else TARGET_RAW
    no_id = [c for c in df.columns if c not in (ID_RAW, ID_COL, 'group_id', 'target_label', 'target_bin')]
    dec = {c: float((df[c].dropna() != np.floor(df[c].dropna())).mean() * 100) for c in COLS_PRECISION_ENTERA}
    r = {
        'Registros': len(df),
        'Celdas faltantes en predictores': int(df[feats].isna().sum().sum()),
        'Registros con >=1 faltante': int(df[feats].isna().any(axis=1).sum()),
        'Duplicados exactos (sin ID)': int(df.duplicated(subset=no_id).sum()),
        'Duplicados parciales (10 analitos)': int(df.dropna(subset=labs).duplicated(subset=labs).sum()),
        'Analitos <= 0': int((df[labs] <= 0).sum().sum()),
        'Violaciones ALB > PROT': int((df['ALB'] > df['PROT']).sum()),
        'Valores de Sex fuera de {m, f}': int((~df['Sex'].isin(['m', 'f'])).sum()),
        'Numéricas con dtype texto': int(sum(not pd.api.types.is_numeric_dtype(df[c]) for c in NUM_COLS)),
        'Clases distintas del objetivo': int(df[objetivo].nunique()),
        '% valores con decimales ALB': round(dec['ALB'], 1),
        '% valores con decimales BIL': round(dec['BIL'], 1),
        '% valores con decimales CREA': round(dec['CREA'], 1),
        "Columna ID heredada ('Unnamed: 0')": ID_RAW in df.columns,
    }
    return pd.Series(r, name=nombre)


# ==========================================================================================
# PARTE 2 · Transformadores scikit-learn e ingeniería de características
# ==========================================================================================
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import PowerTransformer, OneHotEncoder
from sklearn.experimental import enable_iterative_imputer  # noqa: F401 (habilita IterativeImputer)
from sklearn.impute import SimpleImputer, IterativeImputer, KNNImputer
from sklearn.linear_model import BayesianRidge

# Variables derivadas CANDIDATAS (deben superar la selección automática por VIF)
DERIVADAS = ['AST_ALT', 'ALB_GLOB']


def _validar_df(X, columnas):
    if not isinstance(X, pd.DataFrame):
        raise TypeError('Se esperaba un pandas.DataFrame con nombres de columnas.')
    faltan = [c for c in columnas if c not in X.columns]
    if faltan:
        raise ValueError(f'Faltan columnas de entrada: {faltan}')
    return X


class ClinicalCleaner(BaseEstimator, TransformerMixin):
    """Paso 1 del pipeline: aplica las MISMAS reglas fila a fila del Paso 1 (texto, tipos,
    dominio, ALB<=PROT, armonización de precisión). No aprende nada en fit() => sin fuga.
    Su presencia en el pipeline garantiza que un dato nuevo se limpie igual que el de train."""
    def __init__(self, armonizar_precision=True):
        self.armonizar_precision = armonizar_precision

    def fit(self, X, y=None):
        X = _validar_df(X, FEATURES_ENTRADA)
        self.feature_names_in_ = np.array(FEATURES_ENTRADA, dtype=object)
        self.n_features_in_ = len(FEATURES_ENTRADA)
        return self

    def transform(self, X):
        check_is_fitted(self, 'feature_names_in_')
        X = _validar_df(X, FEATURES_ENTRADA)[FEATURES_ENTRADA]   # descarta cualquier otra columna (p. ej. IDs)
        X_limpio, _ = aplicar_reglas_clinicas(X, self.armonizar_precision)
        return X_limpio

    def get_feature_names_out(self, input_features=None):
        return np.array(FEATURES_ENTRADA, dtype=object)


class ClinicalFeatureBuilder(BaseEstimator, TransformerMixin):
    """Paso 2: variables derivadas con lógica clínica (sin estado => sin fuga).
       AST_ALT  = AST / ALT            (cociente de De Ritis; > 1 sugiere fibrosis/cirrosis)
       ALB_GLOB = ALB / (PROT - ALB)   (cociente albúmina/globulina; baja en hepatopatía crónica)
    Denominadores <= 0 o ausentes producen NaN (se imputan después)."""
    def fit(self, X, y=None):
        X = _validar_df(X, ['AST', 'ALT', 'ALB', 'PROT'])
        self.feature_names_in_ = np.array(X.columns, dtype=object)
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X):
        check_is_fitted(self, 'feature_names_in_')
        X = _validar_df(X, ['AST', 'ALT', 'ALB', 'PROT']).copy()
        alt = X['ALT'].where(X['ALT'] > 0)
        glob = (X['PROT'] - X['ALB']).where((X['PROT'] - X['ALB']) > 0)
        X['AST_ALT'] = X['AST'] / alt
        X['ALB_GLOB'] = X['ALB'] / glob
        return X

    def get_feature_names_out(self, input_features=None):
        return np.array(list(self.feature_names_in_) + DERIVADAS, dtype=object)


class VIFSelector(BaseEstimator, TransformerMixin):
    """Paso final: selección automática por multicolinealidad, AJUSTADA SOLO CON TRAIN.
    Elimina iterativamente la variable NO protegida con mayor VIF mientras VIF > umbral.
    Las variables clínicas originales se protegen (interpretabilidad, criterio C3 de la
    Fase 1): una derivada solo entra si aporta información no redundante.
    VIF_j = [R^-1]_jj, con R la matriz de correlación de las variables (equivale a 1/(1-R²_j))."""
    def __init__(self, umbral=10.0, protegidas=None):
        self.umbral = umbral
        self.protegidas = protegidas

    @staticmethod
    def calcular_vif(X):
        R = np.corrcoef(np.asarray(X, dtype=float), rowvar=False)
        return pd.Series(np.diag(np.linalg.pinv(R)), index=list(X.columns))

    def fit(self, X, y=None):
        X = pd.DataFrame(X)
        if X.isna().any().any():
            raise ValueError('VIFSelector requiere datos sin NaN (colóquelo después de la imputación).')
        protegidas = set(self.protegidas or [])
        cols = list(X.columns)
        self.vif_inicial_ = self.calcular_vif(X)
        self.eliminadas_ = []
        while True:
            vif = self.calcular_vif(X[cols])
            candidatas = vif[[c for c in cols if c not in protegidas]]
            candidatas = candidatas[candidatas > self.umbral]
            if candidatas.empty:
                break
            peor = candidatas.idxmax()
            self.eliminadas_.append((peor, float(vif[peor])))
            cols.remove(peor)
        self.columnas_ = cols
        self.vif_final_ = self.calcular_vif(X[cols])
        self.alerta_protegidas_ = list(self.vif_final_[self.vif_final_ > self.umbral].index)
        self.feature_names_in_ = np.array(X.columns, dtype=object)
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X):
        check_is_fitted(self, 'columnas_')
        return pd.DataFrame(X)[self.columnas_]

    def get_feature_names_out(self, input_features=None):
        check_is_fitted(self, 'columnas_')
        return np.array(self.columnas_, dtype=object)


def crear_imputador(nombre, random_state=42):
    """Imputadores comparados en el Paso 4 (solo con train). Todos operan en el espacio
    Yeo-Johnson estandarizado, donde las distancias y regresiones son razonables."""
    if nombre == 'iterative':
        return IterativeImputer(estimator=BayesianRidge(), max_iter=50, tol=1e-4,
                                initial_strategy='median', random_state=random_state)
    if nombre == 'knn':
        return KNNImputer(n_neighbors=5, weights='distance')
    if nombre == 'median':
        return SimpleImputer(strategy='median')
    raise ValueError(nombre)


def construir_preprocesador(imputador='iterative', vif_umbral=10.0, random_state=42,
                            con_seleccion=True):
    """Fábrica del pipeline de preparación (SIN AJUSTAR). Debe reconstruirse y ajustarse
    dentro de cada fold de validación cruzada en la Fase 4 para no filtrar información."""
    num_features = NUM_COLS + DERIVADAS
    num_pipe = Pipeline([
        ('yeo_johnson', PowerTransformer(method='yeo-johnson', standardize=True)),  # simetriza + z-score
        ('imputacion', crear_imputador(imputador, random_state)),                   # imputación multivariante
    ])
    cat_pipe = Pipeline([
        ('imputacion', SimpleImputer(strategy='most_frequent')),                    # robustez en inferencia
        ('one_hot', OneHotEncoder(drop='if_binary', sparse_output=False, handle_unknown='error')),
    ])
    columnas = ColumnTransformer([('num', num_pipe, num_features), ('cat', cat_pipe, CAT_COLS)],
                                 remainder='drop', verbose_feature_names_out=False)
    pasos = [('limpieza', ClinicalCleaner()),
             ('derivadas', ClinicalFeatureBuilder()),
             ('transformacion', columnas)]
    if con_seleccion:
        pasos.append(('seleccion', VIFSelector(umbral=vif_umbral, protegidas=NUM_COLS + ['Sex_m'])))
    return Pipeline(pasos).set_output(transform='pandas')
