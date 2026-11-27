"""
Customer-service chatbot = RULES + simple NLP + a real (SQLite) backend.

Flow for every message
  1. Dialogue state machine  (awaiting order id / email verification / yes-no confirmation)
  2. Regex rules             (human agent, greeting, goodbye, order id, email)
  3. NLP intent matching     (stopwords, stemming, TF-IDF, cosine similarity)
  4. Low similarity          -> hand off to a human
Destructive actions (cancel / refund / exchange) need: eligibility check -> identity check (order email)
-> explicit 'yes' confirmation. Every change is written to the database and an audit log.
"""
import json
import re
import random
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from preprocess import preprocess
from db import init_db, get_order, set_status, churn_risk

SIM_THRESHOLD = 0.40
RETURN_WINDOW_DAYS = 30
NEEDS_ORDER = {"order_status", "refund", "cancellation", "exchange"}

ORDER_RE = re.compile(r"(?:#|\bord[-_]?)(\d{4,8})\b|\b(\d{5,8})\b", re.I)
EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+")
YES = re.compile(r"\b(yes|yeah|yep|sure|confirm|confirmed|ok|okay|go ahead|proceed)\b", re.I)
NO = re.compile(r"\b(no|nope|nah|don'?t|never ?mind|keep it)\b", re.I)
RULES = [
    (re.compile(r"\b(human|real person|agent|representative|manager|complaint)\b", re.I), "human_agent"),
    (re.compile(r"^\s*(hi|hello|hey|good (morning|evening|afternoon))\b[\s!.,]*$", re.I), "greeting"),
    (re.compile(r"\b(bye|goodbye|see you)\b", re.I), "goodbye"),
]


def extract_order_id(text):
    m = ORDER_RE.search(text)
    return (m.group(1) or m.group(2)) if m else None


class IntentMatcher:
    """TF-IDF + cosine similarity against example phrases."""

    def __init__(self, intents):
        self.labels, docs = [], []
        for intent, data in intents.items():
            for p in data["patterns"]:
                self.labels.append(intent)
                docs.append(preprocess(p))
        self.vec = TfidfVectorizer(ngram_range=(1, 2))
        self.matrix = self.vec.fit_transform(docs)

    def match(self, text):
        sims = cosine_similarity(self.vec.transform([preprocess(text)]), self.matrix)[0]
        i = sims.argmax()
        return self.labels[i], float(sims[i])


class Chatbot:
    def __init__(self, intents_path="intents.json"):
        init_db()
        with open(intents_path) as f:
            self.intents = json.load(f)
        self.matcher = IntentMatcher(self.intents)
        self.state = None          # {"type": "order"|"email"|"confirm", "intent":..., "oid":...}
        self.order_id = None       # last order mentioned in this conversation
        self.verified = set()      # orders whose owner has been verified this session

    # ---------- public ----------
    def respond(self, text):
        steps = preprocess(text, return_steps=True)
        reply, intent, conf, method = self._respond(text, steps)
        return reply, {"intent": intent, "confidence": round(conf, 2), "method": method,
                       "order_id": self.order_id, "nlp": steps}

    # ---------- core logic ----------
    def _respond(self, text, steps):
        oid = extract_order_id(text)
        if oid:
            self.order_id = oid
        st = self.state

        # 1) waiting for yes/no
        if st and st["type"] == "confirm":
            if YES.search(text) and not NO.search(text):
                self.state = None
                return self.execute(st["intent"], st["oid"]), st["intent"], 1.0, "confirmed"
            if NO.search(text):
                self.state = None
                return "No problem, nothing was changed. Is there anything else I can help with?", st["intent"], 1.0, "declined"
            return "Please reply 'yes' to confirm or 'no' to leave the order as it is.", st["intent"], 1.0, "dialogue-state"

        # 2) waiting for the email on the order
        if st and st["type"] == "email":
            m = EMAIL_RE.search(text)
            if m:
                order = get_order(st["oid"])
                if order and m.group(0).lower() == order["email"].lower():
                    self.verified.add(st["oid"])
                    return self.ask_confirm(st["intent"], st["oid"]), st["intent"], 1.0, "verified"
                self.state = None
                return ("That email doesn't match our records for this order, so I can't change it. "
                        "I can connect you to a human agent if you like."), st["intent"], 1.0, "verification-failed"
            self.state = None   # no email given: treat as a new question

        # 3) waiting for an order id
        if st and st["type"] == "order" and oid:
            self.state = None
            return self.dispatch(st["intent"], oid), st["intent"], 1.0, "dialogue-state"

        # 4) rules, then NLP
        self.state = None
        if oid and not steps["after_stemming"]:
            return (f"Thanks, I've noted order #{oid}. Would you like to check its status, "
                    "request a refund, exchange it, or cancel it?"), "order_id_provided", 1.0, "rule"
        intent = next((i for rx, i in RULES if rx.search(text)), None)
        conf, method = 1.0, "rule"
        if intent is None:
            intent, conf = self.matcher.match(text)
            method = "nlp-similarity"
            if conf < SIM_THRESHOLD:
                return ("Sorry, I didn't understand that. Let me connect you to a human agent.",
                        "fallback", conf, method)

        if intent in NEEDS_ORDER:
            if not self.order_id:
                self.state = {"type": "order", "intent": intent}
                return "Sure, could you share your order number (e.g. #10001)?", intent, conf, method
            return self.dispatch(intent, self.order_id), intent, conf, method
        return random.choice(self.intents[intent]["responses"]), intent, conf, method

    # ---------- order actions ----------
    def dispatch(self, intent, oid):
        order = get_order(oid)
        if not order:
            return f"I couldn't find order #{oid}. Please check the number, or ask for a human agent."
        status, item = order["status"], order["item"]

        if intent == "order_status":
            if status == "Delivered":
                return f"Order #{oid} ({item}) has been delivered."
            if status in ("Cancelled", "Refund Requested", "Exchange Requested"):
                return f"Order #{oid} ({item}) is marked '{status}'."
            return f"Order #{oid} ({item}) is {status.lower()} and should arrive in about {order['eta_days']} day(s)."

        # eligibility rules
        if intent == "cancellation":
            if status == "Shipped":
                return f"Order #{oid} has already shipped, so it can't be cancelled. You can refuse delivery or request a return once it arrives."
            if status == "Delivered":
                return f"Order #{oid} is already delivered. I can help with a refund or exchange instead."
            if status != "Processing":
                return f"Order #{oid} is already '{status}', so there's nothing to cancel."
        else:  # refund / exchange
            if status in ("Processing", "Shipped"):
                return (f"Order #{oid} hasn't been delivered yet, so {'a refund' if intent == 'refund' else 'an exchange'} isn't possible. "
                        + ("You can cancel it instead." if status == "Processing" else "Please contact us again after delivery."))
            if status != "Delivered":
                return f"Order #{oid} is already '{status}', so no further {'refund' if intent == 'refund' else 'exchange'} can be started."
            if self.days_since(order) > RETURN_WINDOW_DAYS:
                return (f"Order #{oid} was placed {self.days_since(order)} days ago, which is outside our "
                        f"{RETURN_WINDOW_DAYS}-day return window. I can connect you to a human agent for exceptions.")

        # identity check before any change
        if oid not in self.verified:
            self.state = {"type": "email", "intent": intent, "oid": oid}
            return f"For security, please type the email address used for order #{oid}."
        return self.ask_confirm(intent, oid)

    @staticmethod
    def days_since(order):
        from datetime import date
        return (date.today() - date.fromisoformat(order["order_date"])).days

    def ask_confirm(self, intent, oid):
        o = get_order(oid)
        self.state = {"type": "confirm", "intent": intent, "oid": oid}
        verb = {"cancellation": "cancel", "refund": f"request a refund of ₹{o['price']} for", "exchange": "request an exchange for"}[intent]
        return f"Thanks, you're verified. You're about to {verb} order #{oid} ({o['item']}, ₹{o['price']}). Reply 'yes' to confirm or 'no' to keep it."

    def execute(self, intent, oid):
        o = get_order(oid)
        if intent == "cancellation":
            set_status(oid, "Cancelled", "cancelled")
            risk = churn_risk(o["email"])
            code, pct = ("STAY20", 20) if risk >= 0.6 else ("STAY10", 10)
            return (f"Order #{oid} ({o['item']}) has been cancelled and ₹{o['price']} will be refunded to your original "
                    f"payment method in 5-7 days. Before you go: use code {code} for {pct}% off your next order.")
        if intent == "refund":
            set_status(oid, "Refund Requested", "refund")
            return f"Refund of ₹{o['price']} requested for order #{oid}. Pickup will be arranged within 2 days and the money is credited 5-7 days after pickup."
        set_status(oid, "Exchange Requested", "exchange")
        return f"Exchange requested for order #{oid} ({o['item']}). A replacement will be dispatched after we collect the original item."
