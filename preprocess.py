"""Basic NLP pipeline: lowercase -> tokenize -> stopword removal -> stemming."""
import re

try:                                   # NLTK's Porter stemmer if installed
    from nltk.stem import PorterStemmer
    _stem = PorterStemmer().stem
except ImportError:                    # tiny fallback so the project runs anywhere
    def _stem(w):
        for suf in ("ing", "ed", "es", "ly", "s"):
            if w.endswith(suf) and len(w) - len(suf) >= 3:
                return w[: -len(suf)]
        return w

# Filler words only. Question words (where/when/how) and negations (not/no) are kept on purpose.
STOPWORDS = {
    "i", "me", "my", "we", "you", "your", "a", "an", "the", "is", "am", "are", "was", "to", "of",
    "it", "its", "this", "that", "do", "does", "can", "could", "would", "please", "pls", "and",
    "for", "on", "in", "at", "with", "so", "just", "need", "want", "like", "some", "have", "has",
    "what", "will", "s", "there", "if", "be", "get", "any",
}


def tokenize(text):
    text = re.sub(r"(#|ord[-_]?)\d+", " ", text.lower())   # order ids are entities, not intent words
    return re.findall(r"[a-z]+", text.replace("'", ""))


def preprocess(text, return_steps=False):
    tokens = tokenize(text)
    no_stop = [t for t in tokens if t not in STOPWORDS]
    stemmed = [_stem(t) for t in no_stop]
    if return_steps:
        return {"tokens": tokens, "after_stopwords": no_stop, "after_stemming": stemmed}
    return " ".join(stemmed)
