# 🛡️ SpamGuard AI

An end-to-end machine learning web app that detects spam in emails and SMS messages **and explains which words led to its decision**.

**Live demo:** _add your Streamlit Cloud link here_

## Features
- Spam detector with confidence score and word-level explanation (red = pushes towards spam, green = towards safe)
- Adjustable spam threshold
- Batch check: classify a whole CSV and download the results
- Dashboard: accuracy, precision, recall, F1, ROC-AUC, ROC curve, confusion matrix, model comparison
- Prediction history with CSV download
- Automated tests (pytest) and CI (GitHub Actions)

## How it works
Message → TF-IDF (words + word pairs) → Classifier → Spam probability → threshold → SPAM / NOT SPAM

Logistic Regression, Naive Bayes and a calibrated Linear SVM are compared on the same split; the best F1 model is used.

## Results (held-out test set of 1,034 messages)
| Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| **Naive Bayes (selected)** | 98.55% | 99.15% | 89.31% | 93.98% |
| Linear SVM | 98.36% | 95.24% | 91.60% | 93.39% |
| Logistic Regression | 98.16% | 95.16% | 90.08% | 92.55% |

Dataset: [SMS Spam Collection](https://archive.ics.uci.edu/dataset/228/sms+spam+collection) (5,572 messages; 403 duplicates removed).

## Run locally
```bash
git clone https://github.com/anshikabhardwaj86/spamguard-ai.git
cd spamguard-ai
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
python train_model.py
streamlit run app.py
```

## Tests
```bash
pip install -r requirements-dev.txt
pytest -q
```

## Limitations
Trained on short English SMS messages, so it works best on SMS-style text. About 11% of spam can still slip through.

## Author
Anshika Bhardwaj: [LinkedIn](https://linkedin.com/in/anshika-bhardwaj17893a351) · [GitHub](https://github.com/anshikabhardwaj86) · [LeetCode](https://leetcode.com/u/anshikabhardwaj86/)