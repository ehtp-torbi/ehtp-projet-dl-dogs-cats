# 🐾 Projet Final : Classification de Chiens et Chats (CNN & Transfer Learning)

Ce projet a été réalisé dans le cadre du module de **Deep Learning**. L'objectif est de développer un modèle de réseau de neurones convolutif (CNN) capable de classifier des images de chiens et de chats avec la meilleure performance possible.

## 📊 Résumé des Performances

| Modèle | Description | Exactitude (Accuracy) | Observations |
| :--- | :--- | :---: | :--- |
| **CNN From Scratch** | Architecture personnalisée avec blocs de Conv2D, MaxPooling2D et Dropout | **74.40%** | Bon comportement général, arrêt précoce à l'époque 12. |
| **CNN avec Data Augmentation** | Même modèle entraîné avec transformations d'images en temps réel | **60.00%** | Performance en baisse en raison d'un temps d'entraînement trop court pour la complexité des données augmentées. |
| **Transfer Learning (MobileNetV2)** | Modèle MobileNetV2 pré-entraîné sur ImageNet (poids gelés) | **95.90%** | **Performance optimale (+21.50%)** avec une convergence ultra-rapide en 7 époques. |

---

## 📂 Structure du Projet

*   `consignes_projet_final_classification_images.ipynb` : Le notebook principal contenant l'analyse, la construction, l'entraînement et l'évaluation des modèles.
*   `app.py` : Code source de l'application web interactive développée avec **Streamlit**.
*   `requirements.txt` : Liste des dépendances Python requises pour exécuter l'application.
*   `model_cats_vs_dogs.keras` : Le fichier de sauvegarde du modèle final entraîné avec MobileNetV2.

---

## 🚀 Exécution en Local

### 1. Installation des dépendances
Ouvrez votre terminal et installez les paquets requis :
```bash
pip install -r requirements.txt
```

### 2. Lancement de la WebApp
Exécutez la commande suivante pour démarrer l'interface Streamlit sur votre navigateur :
```bash
streamlit run app.py
```

---

## 🌐 Déploiement

L'application a été conçue pour être déployée facilement sur **Render** ou **Streamlit Community Cloud** :
1. Créez un dépôt GitHub et déposez-y les fichiers `app.py`, `requirements.txt` et votre modèle `model_cats_vs_dogs.keras`.
2. Connectez le dépôt à Render (Web Service).
3. Définissez la commande de démarrage :
   ```bash
   streamlit run app.py --server.port $PORT
   ```
