# 💵 NoteGuard AI — Banknote Authentication

A machine learning project that classifies banknotes as genuine or potentially counterfeit using **K-Nearest Neighbors (KNN)**. The project explores KNN from scratch and with Scikit-learn, and provides an interactive Streamlit frontend for predictions.

## ✨ Features

- Manual KNN implementation using Euclidean distance and majority voting.
- Scikit-learn KNN classifier and comparison of different K values.
- Interactive Streamlit dashboard with four numerical feature inputs.
- Authentication results, class probabilities and feature visualizations.
- Reuses the trained `model.pkl` without an additional scaler file.

## 📊 Dataset

The dataset contains **1,372 records** and five columns, including the target. The four input features are extracted from wavelet-transformed banknote images.

| Feature | Description |
| --- | --- |
| Variance | Variance of the transformed image |
| Skewness | Asymmetry of the feature distribution |
| Curtosis (Kurtosis) | Tail characteristics of the distribution |
| Entropy | Entropy feature of the image |
| Class | Binary classification target (0 or 1) |

The notebook contains 762 records of class 0 and 610 records of class 1. The frontend assumes 0 = genuine and 1 = counterfeit; verify this mapping against the dataset documentation.

## 🧠 Machine Learning Workflow

1. Load and explore the dataset using Pandas.
2. Inspect missing values, descriptive statistics and class distribution.
3. Split the data into 80% training and 20% testing using `random_state=42` and stratification.
4. Standardize features using `StandardScaler`, fitted only on training data.
5. Implement KNN from scratch and train the Scikit-learn classifier.
6. Compare K values of 1, 3, 5, 7, 9 and 11.
7. Evaluate using accuracy, confusion matrix and classification report.
8. Save the trained model using Joblib and integrate it with Streamlit.

## 📈 Model Performance

| Model | Recorded test accuracy |
| --- | ---: |
| KNN from scratch (K=5) | 100% |
| Scikit-learn KNN (K=11, saved model) | 100% |

All six tested K values achieved 100% accuracy in the notebook's recorded test split. These results do not guarantee equivalent performance on unseen real-world banknotes.

## 🛠️ Tech Stack

Python · Pandas · NumPy · Matplotlib · Seaborn · Scikit-learn · Joblib · Streamlit

## 📁 Project Structure

```text
Banknote-Authentication/
├── data/
│   └── data.txt
├── banknote.ipynb
├── model.pkl
├── app.py
├── requirements.txt
└── README.md
```

## 🚀 Run Locally

Download or clone this repository, open a terminal in the project directory and run:

```bash
pip install -r requirements.txt
streamlit run app.py
```

Open `http://localhost:8501` in your browser.

Enter the four numerical features and click **Authenticate Banknote** to view the predicted class and neighbour-based class probabilities.

The app recreates the fitted scaler from the original dataset using the notebook's training split. Keep `data/data.txt` unchanged and use the same Scikit-learn version as the training environment.

## ☁️ Deployment

The application can be deployed on [Streamlit Community Cloud](https://share.streamlit.io/) by connecting this GitHub repository, selecting the `main` branch and setting `app.py` as the main file path.

## 🎯 Key Learnings

- Understanding Euclidean distance, nearest neighbours and majority voting.
- Implementing a classification algorithm from scratch.
- Applying feature scaling without leaking test data into training.
- Comparing model performance for different hyperparameters.
- Integrating a trained machine learning model into a web application.

## ⚠️ Disclaimer

This project is intended for educational purposes. Model predictions and neighbour-based confidence scores are not proof of currency authenticity. The application requires numerical features, not a raw banknote photograph.
