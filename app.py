import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

from utils_features import crear_features

ART = Path("artefactos")
st.set_page_config(page_title="Predictor de Recomendación de Producto", page_icon="🛍️", layout="wide")

EJEMPLOS = {
    "😍 Reseña positiva": ("Queda Perfecto!", "Me encanta este vestido. La tela es suave, la talla es la correcta y recibí muchísimos cumplidos. ¡Lo recomiendo totalmente!"),
    "😡 Reseña negativa": ("Decepcionada", "El material parece de mala calidad y las tallas no se ajustan en absoluto a la realidad. No se parecía en nada a las fotos y tuve que devolverlo. No vale lo que cuesta."),
    "😐 Reseña ambigua": ("Es bonito, pero...", "El color es encantador, pero viene un poco pequeño y la tela se arruga con facilidad. Quizás me lo quede, aún no estoy segura"),
}


@st.cache_resource(show_spinner="Cargando modelos entrenados...")
def cargar_artefactos():
    from tensorflow import keras
    pre = joblib.load(ART / "preprocesador.joblib")
    lr = joblib.load(ART / "modelo_lr.joblib")
    lgbm = joblib.load(ART / "modelo_lgbm.joblib")
    mlp = keras.models.load_model(ART / "modelo_mlp.keras")
    meta = json.load(open(ART / "metadatos.json", encoding="utf-8"))
    return pre, lr, lgbm, mlp, meta


pre, lr, lgbm, mlp, meta = cargar_artefactos()
UMBRAL = meta.get("umbral", 0.5)


def predecir(titulo, texto, edad, votos, division, depto, clase):
    fila = pd.DataFrame([{
        "Title": titulo, "Review Text": texto, "Age": edad, "Positive Feedback Count": votos,
        "Division Name": division, "Department Name": depto, "Class Name": clase,
        **meta["defaults_producto"],
    }])
    X = pre.transform(crear_features(fila))
    out = {}
    t = time.perf_counter(); out["Regresión Logística"] = float(lr.predict_proba(X)[0, 1]); t1 = time.perf_counter() - t
    t = time.perf_counter(); out["LightGBM"] = float(lgbm.predict_proba(X)[0, 1]); t2 = time.perf_counter() - t
    t = time.perf_counter(); out["Red Neuronal (MLP)"] = float(mlp.predict(X.toarray().astype("float32"), verbose=0).ravel()[0]); t3 = time.perf_counter() - t
    return out, {"Regresión Logística": t1, "LightGBM": t2, "Red Neuronal (MLP)": t3}


st.title("🛍️ ¿El cliente recomendará el producto?")
st.caption("Proyecto Integrador ACA 1 · Aprendizaje Automático · CUN · Especialización en Inteligencia Artificial")

tab1, tab2, tab3 = st.tabs(["🔮 Simulador", "📊 Comparativa de modelos", "ℹ️ Datos y metodología"])

with tab1:
    st.write("Escribe una reseña (en inglés, idioma del dataset) y compara qué opina cada uno de los 3 modelos.")
    cols = st.columns(3)
    for c, (nombre, (ti, tx)) in zip(cols, EJEMPLOS.items()):
        if c.button(nombre, width="stretch"):
            st.session_state["titulo"], st.session_state["texto"] = ti, tx

    izq, der = st.columns([3, 2])
    with izq:
        titulo = st.text_input("Título de la reseña", key="titulo")
        texto = st.text_area("Texto de la reseña", key="texto", height=160)
    with der:
        edad = st.slider("Edad de la clienta", 18, 90, 35)
        votos = st.number_input("Votos positivos recibidos por la reseña", 0, 150, 0)
        combos = pd.DataFrame(meta["combos"], columns=["div", "dep", "cls"])
        division = st.selectbox("División", sorted(combos["div"].unique()))
        depto = st.selectbox("Departamento", sorted(combos[combos["div"] == division]["dep"].unique()))
        clase = st.selectbox("Clase de producto", sorted(combos[(combos["div"] == division) & (combos["dep"] == depto)]["cls"].unique()))

    if st.button("Predecir", type="primary"):
        if len(texto.strip()) < 5:
            st.warning("Escribe al menos una frase en el texto de la reseña.")
        else:
            probs, tiempos = predecir(titulo, texto, edad, votos, division, depto, clase)
            st.subheader("Resultado de los 3 modelos")
            c = st.columns(3)
            for col, (m, p) in zip(c, probs.items()):
                col.metric(m, f"{p*100:.1f}% recomienda", "✅ Recomienda" if p >= UMBRAL else "⚠️ No recomienda",
                           delta_color="normal" if p >= UMBRAL else "inverse")
                col.progress(min(max(p, 0.0), 1.0))
                col.caption(f"Inferencia: {tiempos[m]*1000:.1f} ms")
            votos_pos = sum(p >= UMBRAL for p in probs.values())
            prom = np.mean(list(probs.values()))
            st.bar_chart(pd.Series(probs, name="Probabilidad de recomendar"))
            if votos_pos == 3:
                st.success(f"Consenso: los 3 modelos predicen que **recomienda** (prob. media {prom*100:.1f}%).")
            elif votos_pos == 0:
                st.error(f"Consenso: los 3 modelos predicen **no recomienda** (prob. media {prom*100:.1f}%). "
                         "Sugerencia de negocio: priorizar contacto de servicio al cliente y revisar talla/calidad del producto.")
            else:
                st.info(f"Los modelos **no coinciden** ({votos_pos} de 3 recomiendan). Reseña ambigua: conviene revisión humana.")

with tab2:
    st.subheader("Comparación en el conjunto de prueba (datos nunca vistos)")
    comp = pd.DataFrame(meta["comparativo"])
    st.dataframe(comp.style.format(precision=3).highlight_max(
        subset=[c for c in comp.columns if c not in ("Modelo", "Tiempo entrenamiento (s)")], color="#c6efce"),
        width="stretch", hide_index=True)
    st.success(f"Mejor modelo según ROC-AUC: **{meta['mejor_modelo']}**")
    for img, pie in [("comparativo.png", "Comparación de métricas"), ("roc.png", "Curvas ROC"), ("matrices.png", "Matrices de confusión")]:
        if (ART / img).exists():
            st.image(str(ART / img), caption=pie, width="stretch")

with tab3:
    st.markdown(f"""
**Problema de negocio:** anticipar si una clienta recomendará un producto a partir de su reseña y metadatos,
para detectar a tiempo productos con problemas de talla/calidad y priorizar atención al cliente.

**Dataset:** Women's E-Commerce Clothing Reviews (~23 mil reseñas), integrado con una tabla de catálogo de producto
(agregados por `Clothing ID`).  **Variable objetivo:** `Recommended IND` (1 = recomienda).

**Decisión metodológica clave:** no se usa `Rating` como predictor porque está casi determinado por la variable objetivo (fuga de información).

**Modelos:** Regresión Logística (clásico lineal) · LightGBM (ensamble de árboles) · MLP en Keras (red neuronal).

**Umbral de decisión:** {UMBRAL}.  **Filas de entrenamiento / prueba:** {meta['n_train']} / {meta['n_test']}.
""")
