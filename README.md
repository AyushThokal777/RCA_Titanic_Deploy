# 🚢 Titanic Survival Prediction App

[![Streamlit App](https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://<your-app-subdomain>.streamlit.app/)
[![GitHub Repo](https://img.shields.io/badge/GitHub-Repository-181717?style=for-the-badge&logo=github&logoColor=white)](https://github.com/<your-github-username>/<your-repo-name>)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg?style=for-the-badge)](LICENSE)

---

## 🚀 Live App

- **Streamlit Community Cloud:** `https://<your-app-subdomain>.streamlit.app/` *(update this link once you deploy your GitHub repo on Streamlit Community Cloud)*

---

## 📌 Overview

An end-to-end **Industry Algorithm Selection & Local Deployment** project built with **scikit-learn**, **pandas**, and **Streamlit**.  
It benchmarks multiple classification models on the Titanic passenger dataset (`titanic_train.csv`, 891 labeled records), pairs with the provided Kaggle baseline submission (`gender_submission.csv`, 418 test passenger IDs), persists the winning preprocessing + model pipeline (`model.pkl`), and serves real-time survival predictions with class probabilities in a clean Streamlit web UI.

### 📊 Model Benchmark (`80/20` Stratified Split)

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Gradient Boosting (Tuned)** *(Selected)* | **81.56%** | 0.8214 | 0.6667 | **0.7360** | 0.8204 |
| Random Forest (Tuned) | 81.01% | 0.8723 | 0.5942 | 0.7069 | 0.8411 |
| Logistic Regression | 80.45% | 0.7931 | 0.6667 | 0.7244 | 0.8437 |

- **Input Features (7):** `Pclass`, `Sex`, `Age`, `SibSp`, `Parch`, `Fare`, `Embarked`
- **Target Variable:** `Survived` (`0` = Did Not Survive, `1` = Survived)
- **Fallback Resilience:** If `model.pkl` is missing or incompatible across `scikit-learn` versions in the cloud environment, `app.py` automatically retrains the pipeline in-memory via `@st.cache_resource`.

---

## 📂 Project Structure

```text
Activity_no_6/
├── .streamlit/
│   └── config.toml                                       # Streamlit server & theme configuration
├── .gitignore                                            # Python, Jupyter, and OS ignore rules
├── GITHUB_PROFILE_README_TEMPLATE.md                     # Ready-to-use GitHub profile README template
├── Industry Algorithm Selection & Local Deployment.ipynb # EDA, model comparison, and serialization notebook
├── LICENSE                                               # Apache-2.0 License
├── README.md                                             # Project documentation & deployment guide
├── app.py                                                # Streamlit web application
├── gender_submission.csv                                 # Provided Kaggle Titanic baseline submission (418 rows)
├── model.pkl                                             # Serialized winning scikit-learn Pipeline
├── model_metrics.json                                    # Benchmark metrics across candidate algorithms
├── requirements.txt                                      # Python dependencies for local & Streamlit Cloud
├── titanic_train.csv                                     # Labeled Titanic training dataset (891 rows)
└── train_model.py                                        # Training, evaluation, and model export script
```

---

## 🛠️ Run Locally

1. **Clone the repository**
   ```bash
   git clone https://github.com/<your-github-username>/<your-repo-name>.git
   cd <your-repo-name>
   ```

2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Train and evaluate models** *(optional — `model.pkl` is already included)*
   ```bash
   python train_model.py
   ```

4. **Launch the Streamlit app**
   ```bash
   streamlit run app.py
   ```

---

## ☁️ Deploy on Streamlit Community Cloud

1. Push this project folder to a **public GitHub repository**:
   ```bash
   git add .
   git commit -m "feat: add Titanic survival prediction Streamlit app"
   git branch -M main
   git remote add origin https://github.com/<your-github-username>/<your-repo-name>.git
   git push -u origin main
   ```
2. Open [share.streamlit.io](https://share.streamlit.io/) and sign in with GitHub.
3. Click **Create app** → **Yup, I have an app**.
4. Select:
   - **Repository:** `<your-github-username>/<your-repo-name>`
   - **Branch:** `main`
   - **Main file path:** `app.py`
5. Click **Deploy!** — Streamlit Community Cloud automatically installs `requirements.txt`, applies `.streamlit/config.toml`, and launches your app.
6. Copy your live `https://<your-app-subdomain>.streamlit.app/` URL back into the badge at the top of `README.md` (and `GITHUB_PROFILE_README_TEMPLATE.md`).

---

## 📄 License

Licensed under the [Apache License 2.0](LICENSE).
