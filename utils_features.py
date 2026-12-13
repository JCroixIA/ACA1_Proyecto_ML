"""Funciones de ingeniería de características compartidas por el Notebook y la app de Streamlit.
Se usan las MISMAS funciones en entrenamiento e inferencia para evitar desajustes (training-serving skew)."""
import re
import pandas as pd

NUM = ["Age", "Positive Feedback Count", "n_caracteres", "n_palabras", "n_exclam",
       "tiene_titulo", "n_resenas_producto", "edad_media_producto", "pfc_medio_producto"]
CAT = ["Division Name", "Department Name", "Class Name"]
TXT = "texto_limpio"


def limpiar_texto(t):
    """Minúsculas, solo letras/apóstrofes y espacios normalizados.
    No se eliminan stopwords: palabras como 'not' o 'no' son clave para el sentimiento."""
    t = str(t).lower()
    t = re.sub(r"[^a-z\s']", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def crear_features(df):
    d = df.copy()
    d["Title"] = d["Title"].fillna("").astype(str)
    d["Review Text"] = d["Review Text"].fillna("").astype(str)
    texto = (d["Title"] + ". " + d["Review Text"]).str.strip()
    d["n_caracteres"] = d["Review Text"].str.len()
    d["n_palabras"] = d["Review Text"].str.split().str.len()
    d["n_exclam"] = texto.str.count("!")
    d["tiene_titulo"] = (d["Title"].str.len() > 0).astype(int)
    d[TXT] = texto.apply(limpiar_texto)
    return d
