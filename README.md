# Spam-Message-Classifier
# 🛡️ Spam Message Classifier
### AI-Powered Intelligent Spam & Phishing Detection System

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10+-blue?logo=python&logoColor=white" />
  <img src="https://img.shields.io/badge/Machine%20Learning-NLP-orange" />
  <img src="https://img.shields.io/badge/Scikit--Learn-ML-yellow?logo=scikitlearn" />
  <img src="https://img.shields.io/badge/Status-In%20Development-blue" />
  <img src="https://img.shields.io/badge/License-MIT-green" />
</p>

<p align="center">
  <b>Think Before You Click. Detect Before You Trust.</b>
</p>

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

> Add your actual application screenshots here after building the frontend.

| Dashboard | Message Analysis |
|---|---|
| ![Dashboard](screenshots/dashboard.png) | ![Classifier](screenshots/classifier.png) |

| Model Performance | Explainable AI |
|---|---|
| ![Performance](screenshots/performance.png) | ![Explainability](screenshots/explainability.png) |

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

*Commands may need adjustment to match the final implemented folder structure.*

## 🧪 Example Prediction

**Input Message:**

```text
Congratulations! You have won a free
gift voucher. Click here to claim now!
```

**Expected Output (illustrative):**

```text
Classification: SPAM

Risk Level: HIGH
Risk Score: 92/100

Suspicious Indicators:
- Congratulations
- Free gift voucher
- Claim now
- Suspicious URL

Recommendation:
Avoid clicking unknown links.
```

*This is an illustrative example, not a measured model prediction.*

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

## 🤝 Contributing

Contributions, suggestions, and improvements are welcome!

1. Fork the repository.
2. Create a feature branch.
3. Commit your changes.
4. Submit a Pull Request.

## 👩‍💻 Author

**Aashaka Pundir**

B.Tech Computer Science & Engineering

Interested in Machine Learning, Artificial Intelligence, and Software Development.

<p align="center">
  ⭐ If you find this project interesting, consider giving it a star!
</p>

---

<p align="center">
  <b>Making digital communication smarter and safer with AI. 🛡️</b>
</p>
