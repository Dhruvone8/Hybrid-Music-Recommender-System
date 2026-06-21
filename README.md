---
title: Hybrid Music Recommender System
emoji: 🎵
colorFrom: purple
colorTo: red
sdk: docker
app_port: 7860
pinned: false
---

# 🎵 Hybrid Music Recommender System


A premium, interactive web application built with **Streamlit** that suggests personalized music tracks based on user behavior and audio characteristics. The recommender engine leverages a hybrid machine learning system combining **Collaborative Filtering** (ALS) and **Content-Based Filtering** (Audio Embeddings).

---

## ✨ Key Features

* **🧠 Hybrid ML Recommender Engine**: Combines Alternating Least Squares (ALS) Collaborative Filtering with deep audio feature embeddings (danceability, energy, acousticness, valence, etc.) for high-fidelity recommendation accuracy.
* **🎭 Listener Taste Personas**: Explore pre-configured user profiles (ranging from pop enthusiasts to indie and metal heads) to discover tailored music vibes.
* **🔍 Multi-source Seed Selection**: Choose seeds directly from a persona's history, search the entire dataset of 16,000+ tracks, or enter custom songs manually.
* **📱 Premium Responsive Design**: Clean dark-mode UI styled with custom glassmorphism components and interactive radar charts showing audio matches.

---

## 🛠️ Tech Stack

* **Frontend & Presentation**: [Streamlit](https://streamlit.io/) (enhanced with custom vanilla CSS)
* **Recommender Core**: [Implicit (ALS)](https://github.com/benfred/implicit), [Scikit-Learn (NearestNeighbors)](https://scikit-learn.org/)
* **Spotify API Clients**: [Spotipy](https://spotipy.readthedocs.io/)
* **Visualization**: [Plotly](https://plotly.com/)
* **Data Processing**: Pandas, NumPy, SciPy

---

## 🚀 Local Setup & Installation

### 1. Clone the repository
```bash
git clone https://github.com/Dhruvone8/Hybrid-Music-Recommendation-System.git
cd Hybrid-Music-Recommendation-System
```

### 2. Set up virtual environment
```bash
python -m venv venv
# On Windows (PowerShell):
.\venv\Scripts\Activate.ps1
# On Linux/macOS:
source venv/bin/activate
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Setup Git Large File Storage (LFS)
Since the dataset and pre-trained models are large, ensure you have Git LFS configured:
```bash
git lfs install
git lfs pull
```

### 5. Run the application
```bash
streamlit run app.py
```

---

## 🌐 Deployment Details

This application is designed to be easily deployable to **Streamlit Community Cloud** or other Docker/Linux container clouds. 

### Streamlit Community Cloud Instructions
1. Upload your code to GitHub (ensure large models/CSV files are tracked using **Git LFS**).
2. Create an account on [Streamlit Cloud](https://share.streamlit.io/).
3. Connect your GitHub repository and point the main file path to `app.py`.
4. Deploy!
