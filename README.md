# ✈️ Tourism Experience Analytics

A machine learning–powered Streamlit web app that predicts attraction ratings, visit modes, and generates personalized tourism recommendations.

---

## 🚀 Features

| Tab | Description |
|-----|-------------|
| **Predict Rating** | Predicts expected attraction rating (1–5) using a regression model |
| **Predict Visit Mode** | Classifies visit type: Business, Couples, Family, Friends, or Solo |
| **Get Recommendations** | Collaborative-filtering recommendations based on similar users |

---

## 🛠️ Tech Stack

- **Python 3.10+**
- **Streamlit** — interactive web UI
- **scikit-learn / XGBoost** — ML models
- **pandas / numpy** — data processing
- **matplotlib / seaborn** — EDA visualizations

---

## 📁 Project Structure

```
tourism_project/
├── app.py                  # Main Streamlit application
├── requirements.txt        # Python dependencies
├── data/                   # Raw Excel datasets
│   ├── Transaction.xlsx
│   ├── User.xlsx
│   ├── City.xlsx
│   └── ...
├── models/                 # Trained ML model artifacts
│   ├── reg_model.pkl       # XGBoost regression model
│   ├── clf_model.pkl       # Classification model
│   ├── user_item_matrix.pkl
│   ├── user_sim_df.pkl     # User similarity matrix (generated locally)
│   ├── attr_name.pkl
│   └── feature_cols.pkl
├── notebooks/
│   └── analysis.ipynb      # EDA & model training notebook
└── eda_plots/              # Generated EDA visualizations
```

> **Note:** `models/user_sim_df.pkl` (~8.4 GB) and `models/reg_model.pkl` (~190 MB) are excluded from this repository due to size limits. Generate them locally by running `notebooks/analysis.ipynb`.

---

## ⚙️ Setup & Run Locally

### 1. Clone the repo
```bash
git clone https://github.com/Shravan157/tourism_project.git
cd tourism_project
```

### 2. Create a virtual environment
```bash
python -m venv venv
venv\Scripts\activate      # Windows
# source venv/bin/activate  # macOS/Linux
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Generate model files
Open and run `notebooks/analysis.ipynb` to train models and generate all `.pkl` files in the `models/` folder.

### 5. Run the app
```bash
streamlit run app.py
```

---

## 🌐 Deploy on Streamlit Community Cloud

1. Push this repo to GitHub
2. Go to [share.streamlit.io](https://share.streamlit.io)
3. Connect your GitHub account → select this repo → set `app.py` as the entry point
4. Click **Deploy**

> ⚠️ Upload large model files (`user_sim_df.pkl`, `reg_model.pkl`) separately via cloud storage if deploying online.

---

## 📊 Dataset

Based on the [TripAdvisor Tourism Dataset](https://www.kaggle.com/) with the following tables:
- **Transaction** — user–attraction visit logs with ratings
- **User** — user demographics
- **City / Country / Region / Continent** — location hierarchy
- **Item / Type / Mode** — attraction metadata

---

Made with ❤️ by [Shravan](https://github.com/Shravan157)
