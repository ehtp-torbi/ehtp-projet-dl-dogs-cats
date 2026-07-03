import streamlit as st
import tensorflow as tf
from tensorflow.keras.preprocessing import image
import numpy as np
from PIL import Image

# Chargement du modèle avec mise en cache Streamlit pour optimiser le temps de réponse
@st.cache_resource
def load_saved_model():
    return tf.keras.models.load_model('model_cats_vs_dogs.keras')

model = load_saved_model()

# Configuration esthétique de la page
st.set_page_config(page_title="Classification Chats vs Chiens", page_icon="🐾")

st.title("🐾 Classification Chats 🐱 vs Chiens 🐶")
st.write("Téléversez une image de chat ou de chien pour obtenir la prédiction en temps réel !")

# Sélecteur de fichier
uploaded_file = st.file_uploader("Choisissez une image...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    # Charger et convertir l'image en RGB (gère le canal Alpha des PNG et le Noir & Blanc)
    img = Image.open(uploaded_file).convert('RGB')
    st.image(img, caption="Image chargée", use_container_width=True)
    
    # Prétraitement de l'image pour le modèle (150x150 pixels et normalisation [0, 1])
    img_resized = img.resize((150, 150))
    img_array = image.img_to_array(img_resized)
    img_array = img_array / 255.0
    img_array = np.expand_dims(img_array, axis=0)  # Ajout de la dimension batch (1, 150, 150, 3)
    
    # Prédiction
    with st.spinner("Analyse en cours..."):
        prediction = model.predict(img_array)[0][0]
    
    # Seuil de confiance minimal (ex: 80%) pour accepter la prédiction
    MIN_CONFIDENCE = 80.0
    
    # Interprétation de la prédiction binaire (classe 1 = Chien, classe 0 = Chat)
    if prediction > 0.5:
        confidence = prediction * 100
        if confidence >= MIN_CONFIDENCE:
            st.success(f"🐶 C'est un **Chien** ! (Confiance : {confidence:.2f}%)")
        else:
            st.warning(f"⚠️ **Prédiction incertaine**. Le modèle penche pour un **Chien** (Confiance : {confidence:.2f}%), mais l'image n'est peut-être pas un chat ou un chien.")
    else:
        confidence = (1 - prediction) * 100
        if confidence >= MIN_CONFIDENCE:
            st.success(f"🐱 C'est un **Chat** ! (Confiance : {confidence:.2f}%)")
        else:
            st.warning(f"⚠️ **Prédiction incertaine**. Le modèle penche pour un **Chat** (Confiance : {confidence:.2f}%), mais l'image n'est peut-être pas un chat ou un chien.")
