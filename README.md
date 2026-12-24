# Spam-Message-Classifier
# 🛡️ Spam Message Classifier
---

## 🚀 Overview

**Spam Message Classifier** is an intelligent machine learning application designed to detect spam, fraudulent messages, and potentially malicious content using Natural Language Processing (NLP) and Machine Learning algorithms.

Unlike traditional spam filters that simply classify messages as spam or legitimate, this project aims to provide deeper insights into suspicious messages by identifying risky keywords, analyzing suspicious URLs, generating risk scores, and explaining model predictions.

The goal is to build a smart, explainable, and user-friendly spam detection platform that makes digital communication safer.

## ✨ Key Features

| Feature | Description |
|---|---|
| 🧠 Intelligent Classification | Classifies messages as Spam or Ham using ML models. |
| 📊 Model Comparison | Compares Naive Bayes, Logistic Regression, SVM, and Random Forest. |
| 🔍 Explainable AI | Highlights suspicious words that influence predictions. |
| ⚠️ Spam Risk Score | Generates a risk score from 0–100. |
| 🔗 Phishing URL Detection | Identifies suspicious links and URL patterns. |
| 🌐 Multilingual Detection | Planned support for Hindi, English, and Hinglish. |
| 📈 Analytics Dashboard | Visualizes spam statistics and model performance. |
| 📝 Prediction History | Maintains a history of previously analyzed messages. |
| 👥 User Feedback | Allows users to report incorrect predictions. |

## 🖥️ Application Preview

<img width="1225" height="615" alt="{E6C0F9A3-05AD-4CCD-A75D-EA9AE5CFBA79}" src="https://github.com/user-attachments/assets/72e7e519-ef95-4662-9cf2-6868c901373b" />
<img width="910" height="812" alt="{E99FAE4D-3FF9-422F-931C-CF7BED419734}" src="https://github.com/user-attachments/assets/0c318e6c-2711-4cbc-a05b-4d180bb68f60" />
<img width="915" height="761" alt="{7CE5E78E-8E0D-4629-90CF-EF64FE374370}" src="https://github.com/user-attachments/assets/b17d2215-bef0-427e-927c-3a0bccbeab63" />

><img width="813" height="845" alt="{A889D716-3947-4F7A-91F4-62001619925B}" src="https://github.com/user-attachments/assets/62429ab4-ca70-47c6-9bc3-e92991c02891" />

## ⚙️ How It Works

The application follows a machine learning pipeline:

1. **Input:** User enters a message.
2. **Preprocessing:** Text is cleaned, tokenized, and normalized.
3. **Feature Extraction:** TF-IDF converts text into numerical features.
4. **Classification:** Trained ML models analyze the message.
5. **Risk Analysis:** Suspicious words and URL indicators are evaluated.
6. **Explanation:** The application displays the prediction and its contributing features.
7. **Output:** Spam/Ham prediction, confidence, and risk assessment are displayed.

## 🧠 Machine Learning Algorithms

The project explores multiple machine learning algorithms:

| Algorithm | Purpose |
|---|---|
| Multinomial Naive Bayes | Probabilistic text classification |
| Logistic Regression | Linear classification |
| Support Vector Machine | High-dimensional text classification |
| Random Forest | Ensemble-based classification |
| DistilBERT (Advanced) | Context-aware NLP classification |

### Model Evaluation

Models are evaluated using:

- Accuracy
- Precision
- Recall
- F1-Score
- Confusion Matrix
- ROC-AUC

The final model will be selected based on its performance on unseen test data, with particular attention to precision and recall.

## 🛠️ Tech Stack

### Machine Learning & NLP
- Python
- Scikit-learn
- Pandas
- NumPy
- NLTK
- TF-IDF Vectorization

### Backend
- Flask / FastAPI
- REST APIs

### Frontend
- React.js
- Tailwind CSS
- JavaScript
- Chart.js / Recharts

### Database & Deployment
- SQLite / PostgreSQL
- Git & GitHub
- Render / Hugging Face Spaces

## 📂 Project Structure

```text
Spam-Message-Classifier/
│
├── backend/
│   ├── app.py
│   ├── routes/
│   └── requirements.txt
│
├── frontend/
│   ├── src/
│   ├── public/
│   └── package.json
│
├── ml/
│   ├── preprocessing.py
│   ├── train.py
│   ├── evaluate.py
│   └── predict.py
│
├── datasets/
│   └── README.md
│
├── models/
│   ├── spam_model.pkl
│   └── vectorizer.pkl
│
├── notebooks/
│   └── spam_detection_eda.ipynb
│
├── tests/
│
├── screenshots/
│
├── .gitignore
├── requirements.txt
└── README.md
```

*The structure may evolve as the project develops.*

## 📚 Dataset

The primary dataset used for this project:

**UCI SMS Spam Collection Dataset**

- Contains 5,574 SMS messages.
- Includes spam and legitimate (ham) messages.
- Suitable for text classification and NLP experimentation.

🔗 [Download Dataset – UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/228/sms+spam+collection)

Additional datasets may be integrated for multilingual and email spam detection experiments.

## 🚀 Installation & Setup

### 1. Clone the repository

```bash
git clone https://github.com/YOUR-USERNAME/Spam-Message-Classifier.git

cd Spam-Message-Classifier
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

Activate it:

**Windows:**
```bash
venv\Scripts\activate
```

**Linux / macOS:**
```bash
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Prepare the dataset

Download the UCI SMS Spam Collection dataset and place it in the `datasets/` directory.

### 5. Train the ML model

```bash
python ml/train.py
```

### 6. Start the backend

```bash
python backend/app.py
```

### 7. Start the frontend

```bash
cd frontend
npm install
npm run dev
```


## 🔮 Future Enhancements

- [ ] Multilingual spam detection (Hindi, English, Hinglish).
- [ ] Advanced contextual classification using Transformers.
- [ ] Explainable AI with SHAP or LIME.
- [ ] Advanced phishing URL analysis.
- [ ] Adversarial spam detection.
- [ ] Human-in-the-loop model improvement.
- [ ] Email spam classification.
- [ ] Real-time browser extension.
- [ ] Cloud deployment and API integration.

## 🎯 Project Goals

This project focuses on exploring practical applications of:

- Natural Language Processing.
- Supervised Machine Learning.
- Text Feature Engineering.
- Explainable Artificial Intelligence.
- Full-stack ML application development.
- Cybersecurity and phishing detection.

