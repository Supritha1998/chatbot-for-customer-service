# 💬 Chatbot for Customer Service

A customer-service chatbot that combines **rule-based logic**, **basic NLP (TF-IDF + cosine similarity)** and a **real SQLite backend**. It answers common queries and can safely handle order actions such as checking status, cancelling, refunding and exchanging, with identity verification, confirmation and an audit log.

Includes a command-line interface and a **Streamlit** web demo.

\---

## ✨ Features

* **Intent recognition** using text preprocessing, TF-IDF (unigrams + bigrams) and cosine similarity
* **13 intents:** greeting, goodbye, order status, refund, cancellation, exchange, billing, shipping, account issue, coupon, store info, change address, human agent
* **Rule-based layer** (regex) for greetings, goodbyes, human-agent requests, order IDs and emails
* **Dialogue state machine** that asks follow-up questions (order ID, email, yes/no confirmation)
* **Safe order actions:** eligibility check (e.g. 30-day return window) → email verification → explicit "yes" confirmation
* **SQLite database** with persistent order updates and an **audit log** (`events` table) of every action
* **Human hand-off** when the match confidence is low
* **Evaluation script** that reports accuracy and generates a confusion matrix
* **Streamlit UI** with an option to display the NLP pipeline steps

\---

## 🧠 How It Works

For every message, the bot follows this flow:

```
User message
   │
   ▼
1. Dialogue state machine  (waiting for order ID / email / yes-no?)
   │
   ▼
2. Regex rules             (human agent, greeting, goodbye, order ID, email)
   │
   ▼
3. NLP intent matching     (lowercase → tokenize → stopwords → stemming → TF-IDF → cosine similarity)
   │
   ▼
4. Low similarity (< 0.40) → hand off to a human agent
```

**Module 1: Intent recognition** (`preprocess.py`, `chatbot.py`)
**Module 2: Order handling** (`db.py`, `chatbot.py`)

\---

## 📁 Project Structure

```
support\\\\\\\_chatbot/
├── app.py              # Streamlit web demo
├── cli.py              # Command-line chat
├── chatbot.py          # Core bot logic (rules + NLP + dialogue state)
├── preprocess.py       # Tokenize, remove stopwords, stem
├── db.py               # SQLite database + audit log
├── evaluate.py         # Accuracy report + confusion matrix
├── intents.json        # Intents and example phrases
├── orders.csv          # Demo order data (loaded into the database)
├── confusion\\\\\\\_matrix.png
└── requirements.txt
```

\---

## 🛠️ Tech Stack

Python · scikit-learn · NLTK · SQLite · Streamlit · Matplotlib

\---

## 🚀 Setup \& Installation

**1. Clone the repository**

```bash
git clone https://github.com/Supritha1998/chatbot-for-customer-service

cd support-chatbot
```

**2. Create and activate a virtual environment**

```bash
python -m venv venv

# Windows
venv\\\\\\\\Scripts\\\\\\\\activate

# macOS / Linux
source venv/bin/activate
```

**3. Install dependencies**

```bash
pip install -r requirements.txt
```

\---

## ▶️ Running the Project

**Web demo (Streamlit)**

```bash
streamlit run app.py
```

\---

## 💡 Example Conversation

```
You: Where is my order 10001?
Bot: Order #10001 (Smart Watch) is Shipped and should arrive in about 2 days.

You: I want to cancel order 10003
Bot: To protect your account, please confirm the email address on this order.

You: meera.nair@example.com
Bot: Thanks, you're verified. Do you want me to cancel order #10003? (yes/no)

You: yes
Bot: Done! Your order has been cancelled.
```

*(Exact replies may differ slightly. Run the app to see the real responses.)*

Demo orders are in `orders.csv`. Use an order's email when the bot asks for verification.

\---

## 📊 Evaluation

`evaluate.py` splits the example phrases 75/25, trains the matcher on the training split and tests it on unseen phrases. It prints accuracy and a classification report and saves a confusion matrix:

!\[Confusion Matrix](confusion\_matrix.png)

\---

## 🔮 Future Improvements

* Replace similarity matching with a trained classifier (Logistic Regression / SVM) or a transformer model
* Add multi-language support
* Connect to a real e-commerce database or API
* Deploy the Streamlit app online (Streamlit Community Cloud)
* Add unit tests

\---

## 👤 Author

SUPRITHA RAJ T
GitHub:\[@Supritha1998](https://github.com/Supritha1998)

\---

## 📄 License

This project is for educational purposes. You may add an open-source license such as MIT if you wish to share it.

