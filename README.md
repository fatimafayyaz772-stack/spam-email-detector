# Spam Email Detector

AI Lab Project - Spam Email Detection using Naive Bayes and Logistic Regression

## Team Members
- Fatima - Data loading and text cleaning
- Hiba - Model training and comparison
- Momina - Rule-based checking and app

## How It Works
The program cleans email text, converts words into numbers using CountVectorizer, and trains two models: Naive Bayes and Logistic Regression. It also checks spam keywords like free, win, prize, urgent and click.

Final decision is one of:
- SPAM (Move to Spam)
- SUSPICIOUS (Review Needed)
- SAFE (Move to Inbox)

## Results
- Naive Bayes Accuracy: 0.88
- Logistic Regression Accuracy: 0.75

Naive Bayes performed better on our dataset.

## How to Run
pip install pandas scikit-learn matplotlib

python "Email Spam Detection.py"
