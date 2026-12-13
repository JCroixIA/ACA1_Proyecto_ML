# ACA 1 – Predicción de recomendación de producto (NLP + 3 modelos de ML)

Proyecto Integrador ACA N° 1 · Aprendizaje Automático · CUN · Especialización en IA
Integrantes: [nombres]

**Problema:** predecir si una clienta recomienda un producto a partir de su reseña y metadatos (Women's E-Commerce Clothing Reviews, 23.486 reseñas).
**Modelos:** Regresión Logística · LightGBM · Red Neuronal MLP (Keras).
**Mejor modelo:** Regresión Logística (ROC-AUC 0,948; detecta 86 % de reseñas que no recomiendan).

## Contenido
- `ACA1_Proyecto_ML.ipynb`: notebook completo (EDA, limpieza, modelado, evaluación).
- `app.py`, `utils_features.py`, `requirements.txt`: app interactiva en Streamlit.
- `artefactos/`: modelos entrenados, preprocesador, métricas y gráficos.

## Ejecutar la app
pip install -r requirements.txt
streamlit run app.py
