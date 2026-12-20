import os
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB


# ============================================================
# MODULE 1: data_loader.py  |  MEMBER: Fatima
# ============================================================
def create_sample_csv(path="emails.csv"):
    data = [
        ("Win a free iPhone now! Click here to claim prize", 1),
        ("Congratulations! You won cash lottery money today", 1),
        ("Urgent account alert! Verify password via link", 1),
        ("Free gift card and cheap offer available now", 1),
        ("Earn money from home fast with zero work", 1),
        ("Limited crypto profit offer, click link today", 1),
        ("Your bank account is suspended, verify now", 1),
        ("Free vacation ticket waiting for winner", 1),
        ("Hot deal buy one get one free offer", 1),
        ("Guaranteed cash reward, act fast now", 1),
        ("Claim your bonus prize before it expires today", 1),
        ("Click this link to reset your hacked password", 1),
        ("Act now and get 1000 dollars free cash", 1),
        ("Exclusive lottery winner notification, reply fast", 1),
        ("Cheap loans approved in 5 minutes, no credit check", 1),
        ("Hi Fatima, are we meeting for AI lab today?", 0),
        ("Please check the lab slides for tomorrow", 0),
        ("Can you review my GitHub commit tonight?", 0),
        ("Lab report submission is on Sunday", 0),
        ("Let us have tea after class in canteen", 0),
        ("Thanks for helping with the assignment", 0),
        ("Team meeting in lab at 2 PM tomorrow", 0),
        ("Did you push code to GitHub repository?", 0),
        ("Here is the file we talked about in class", 0),
        ("See you in class tomorrow morning", 0),
        ("Momina shared the updated report draft on WhatsApp", 0),
        ("Hiba will bring the laptop for live demo", 0),
        ("Please bring your student card for the quiz", 0),
        ("Our project presentation is scheduled for tomorrow", 0),
        ("Good morning, attaching the timetable for this week", 0),
    ]
    df = pd.DataFrame(data, columns=["text", "label"])
    df.to_csv(path, index=False)


def clean_text(text):
    text = str(text).lower()
    for ch in ["!", ".", ",", "?", "@", "#", "$", "%", ":", ";", "-", "(", ")"]:
        text = text.replace(ch, " ")
    return " ".join(text.split())


def load_data(path="emails.csv"):
    if not os.path.exists(path):
        create_sample_csv(path)
    df = pd.read_csv(path)
    df["clean_text"] = df["text"].apply(clean_text)
    return df


# ============================================================
# MODULE 2: models.py  |  MEMBER: Hiba
# ============================================================
def train_models(df):
    X = df["clean_text"]
    y = df["label"]

    X_train_text, X_test_text, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )

    vectorizer = CountVectorizer()
    X_train = vectorizer.fit_transform(X_train_text)
    X_test = vectorizer.transform(X_test_text)

    nb = MultinomialNB()
    nb.fit(X_train, y_train)
    nb_pred = nb.predict(X_test)

    lr = LogisticRegression()
    lr.fit(X_train, y_train)
    lr_pred = lr.predict(X_test)

    nb_acc = accuracy_score(y_test, nb_pred)
    lr_acc = accuracy_score(y_test, lr_pred)
    nb_cm = confusion_matrix(y_test, nb_pred)
    lr_cm = confusion_matrix(y_test, lr_pred)

    print("\n--- Model Comparison ---")
    print("Naive Bayes Accuracy:", round(nb_acc, 2))
    print("Naive Bayes Confusion Matrix:")
    print(nb_cm)

    print("\nLogistic Regression Accuracy:", round(lr_acc, 2))
    print("Logistic Regression Confusion Matrix:")
    print(lr_cm)

    return vectorizer, lr, nb_acc, lr_acc


def save_chart(nb_acc, lr_acc):
    names = ["Naive Bayes", "Logistic Regression"]
    scores = [nb_acc, lr_acc]

    plt.bar(names, scores)
    plt.ylim(0, 1.1)
    plt.ylabel("Accuracy")
    plt.title("Spam Model Accuracy Comparison")
    plt.savefig("accuracy_chart.png")
    plt.close()
    print("\nChart saved as accuracy_chart.png")


# ============================================================
# MODULE 3: rules_and_app.py  |  MEMBER: Momina
# ============================================================
def check_rules(email_text, prob_spam):
    raw = str(email_text).strip().lower()
    text = clean_text(raw)

    spam_words = [
        "free", "win", "winner", "prize",
        "urgent", "click", "password", "lottery", "cash", "verify", "offer"
    ]

    found_words = []
    for word in spam_words:
        if word in text.split():
            found_words.append(word)

    # Agar user ne sirf email address diya hai (jaise abc@gmail.com)
    if "@" in raw and len(raw.split()) == 1:
        parts = raw.split("@")
        username = parts[0]
        domain = parts[1] if len(parts) > 1 else ""

        suspicious_addr_words = [
            "promo", "deal", "winner", "lottery", "reward", "claim", "support", "alert", "free"
        ]
        addr_hits = [w for w in suspicious_addr_words if w in username]
        digit_count = sum(ch.isdigit() for ch in username)
        bad_domain = domain.endswith((".ru", ".tk", ".xyz", ".top", ".click", ".gq"))

        if bad_domain or len(addr_hits) >= 2:
            return "SPAM (Move to Spam)", found_words + addr_hits
        if len(addr_hits) == 1 or digit_count >= 5:
            return "SUSPICIOUS (Review Needed)", found_words + addr_hits
        return "SAFE (Move to Inbox)", found_words

    # Agar full email / sentence diya hai
    if len(found_words) >= 2 or prob_spam >= 0.72:
        return "SPAM (Move to Spam)", found_words
    if len(found_words) == 1 or prob_spam >= 0.58:
        return "SUSPICIOUS (Review Needed)", found_words
    return "SAFE (Move to Inbox)", found_words


def start_app():
    df = load_data()
    vectorizer, model, nb_acc, lr_acc = train_models(df)
    save_chart(nb_acc, lr_acc)

    print("\nType an email or email address to test (or type 'quit' to stop):")
    while True:
        user_email = input("\nEmail: ").strip()
        if user_email.lower() == "quit":
            print("Program closed.")
            break
        if not user_email:
            continue

        cleaned = clean_text(user_email)
        vec = vectorizer.transform([cleaned])
        prob_spam = model.predict_proba(vec)[0][1]

        decision, words = check_rules(user_email, prob_spam)

        print("Spam Probability:", round(prob_spam, 2))
        print("Matched Keywords:", words)
        print("Final Decision:", decision)


if __name__ == "__main__":
    start_app()