import re
import joblib
import streamlit as st


def limpiar_texto(texto):
    texto = str(texto).lower()
    texto = re.sub(r"<.*?>", " ", texto)
    texto = re.sub(r"http\S+|www\S+", " ", texto)
    texto = re.sub(r"[^a-záéíóúüñ0-9\s]", " ", texto)
    texto = re.sub(r"\s+", " ", texto).strip()
    return texto


@st.cache_resource
def cargar_modelo():
    return joblib.load("modelo_sentimientos.joblib")


st.set_page_config(page_title="Analizador de Sentimientos (NLP)", page_icon="💬")
st.title("Analizador de Sentimientos")
st.write("Escribe o pega una reseña o comentario para clasificar su sentimiento.")

modelo = cargar_modelo()

resena = st.text_area("Reseña o comentario:", height=150, placeholder="Escribe aquí tu reseña...")

if st.button("Analizar Sentimiento"):
    texto_limpio = limpiar_texto(resena)
    if not texto_limpio:
        st.warning("Por favor, escribe o pega una reseña antes de analizar.")
    else:
        prediccion = modelo.predict([texto_limpio])[0]
        if hasattr(modelo, "predict_proba"):
            probabilidades = modelo.predict_proba([texto_limpio])[0]
            confianza = max(probabilidades) * 100
        else:
            confianza = None

        st.subheader(f"Sentimiento predicho: {prediccion}")
        if confianza is not None:
            st.write(f"**Confianza del modelo:** {confianza:.2f}%")