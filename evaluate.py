"""Evaluate the similarity matcher on held-out phrases and save a confusion matrix."""
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, ConfusionMatrixDisplay, accuracy_score
from chatbot import IntentMatcher

with open("intents.json") as f:
    intents = json.load(f)

X = [p for d in intents.values() for p in d["patterns"]]
y = [i for i, d in intents.items() for _ in d["patterns"]]
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, stratify=y, random_state=42)

train_intents = {i: {"patterns": [p for p, l in zip(Xtr, ytr) if l == i]} for i in intents}
matcher = IntentMatcher(train_intents)
pred = [matcher.match(t)[0] for t in Xte]

print(f"Accuracy on {len(Xte)} unseen phrases: {accuracy_score(yte, pred):.2f}\n")
print(classification_report(yte, pred, zero_division=0))
fig, ax = plt.subplots(figsize=(9, 8))
ConfusionMatrixDisplay.from_predictions(yte, pred, ax=ax, xticks_rotation=45, colorbar=False)
plt.tight_layout(); plt.savefig("confusion_matrix.png", dpi=150)
print("Saved confusion_matrix.png")
