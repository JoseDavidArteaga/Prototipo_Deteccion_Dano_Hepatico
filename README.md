# Detección temprana de daño hepático · Prototipo (CRISP-DM Fase 6)

Aplicación Streamlit que despliega el modelo del proyecto CRISP-DM sobre el dataset **HCV data** (UCI, dataset 571).
A partir de la edad, el sexo y 10 análisis de sangre de rutina, estima la probabilidad de enfermedad hepática
(hepatitis, fibrosis o cirrosis) y recomienda a quién ofrecer primero una prueba confirmatoria.

> Herramienta académica de **apoyo a la decisión**: no es un diagnóstico ni reemplaza el criterio clínico.

## Páginas

| Página | Qué hace |
|---|---|
| Inicio | Propósito del prototipo y cifras clave |
| Dashboard | Desempeño en test, comparación con la práctica actual, curva del umbral, importancia de variables y datos |
| Predicción individual | Formulario con edad, sexo y 10 analitos; devuelve P(enfermo), alerta y etapa orientativa |
| Predicción masiva | Carga de un CSV, alertas por registro, evaluación si el archivo trae `Category` y descarga de resultados |
| Monitoreo | Deriva de datos (PSI por variable), tasa de alertas y plan de mantenimiento |
| Acerca | Alcance, uso responsable y detalles técnicos |

## Modelo

- Pipeline de la Fase 3 (`utils/hepatitis_prep.py`): limpieza, cociente AST/ALT, Yeo-Johnson, imputación KNN, One-Hot y selección por VIF.
- SVM con kernel RBF (C = 0,1; gamma = 0,01; pesos de clase balanceados), elegida en la Fase 4.
- Alerta cuando P(enfermo) = P(hepatitis) + P(fibrosis) + P(cirrosis) supera el umbral: **0,14** (recomendado en la Fase 5) o 0,257 (Fase 4).
- En test (94 personas): detecta 11 de 11 enfermos; falsas alarmas 1/82 con 0,257 y 6/82 con 0,14.

El modelo se reentrena al iniciar cada sesión con `datasets/desarrollo.csv` (cacheado), para no depender de un archivo binario atado a una versión de scikit-learn.

## Ejecución local

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py
```

Para regenerar los datos de desarrollo y test y las métricas a partir del CSV original:

```powershell
python export_models.py
```

## Estructura

```
app.py                  navegación y barra lateral (umbral compartido)
config.py               rutas y umbrales
export_models.py        reproduce la partición, el modelo y las métricas
pages/                  Inicio, Dashboard, Predicción, Predicción masiva, Monitoreo, Acerca
utils/hepatitis_prep.py módulo de preparación de datos (Fase 3)
utils/modelo.py         modelo final, validación de entradas y predicción
utils/ui.py             estilos y carga cacheada
datasets/               CSV original (UCI), desarrollo, test, ejemplo y plantilla para lotes
models/                 métricas, curva del umbral e importancia de variables
```

## Datos

Hoffmann, G., Bietenbeck, A., Lichtinghagen, R. y Klawonn, F. (2018). *HCV data* [Dataset]. UCI Machine Learning Repository.
https://archive.ics.uci.edu/dataset/571/hcv+data · Los archivos derivados no contienen identificadores.

Autor: Jose David Arteaga Fernández · Curso de Inteligencia de Datos.
