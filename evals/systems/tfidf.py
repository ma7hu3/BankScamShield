"""Classic baseline: TF-IDF + logistic regression on the SMS train split, threshold picked on validation."""

from evals.data import load_public
from evals.store import Prediction


class TfidfSystem:
    name, paid = "tfidf_logreg", False

    def __init__(self):
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.linear_model import LogisticRegression
        from sklearn.metrics import precision_recall_curve

        train, val = load_public("train"), load_public("val")
        self.vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
        self.clf = LogisticRegression(max_iter=1000, class_weight="balanced")
        self.clf.fit(self.vec.fit_transform([m.text for m in train]), [m.is_scam for m in train])
        precision, recall, thresholds = precision_recall_curve([m.is_scam for m in val], self._scores(val))
        f1 = [2 * p * r / (p + r) if p + r else 0.0 for p, r in zip(precision[:-1], recall[:-1], strict=True)]
        self.threshold = float(thresholds[f1.index(max(f1))])

    def _scores(self, msgs):
        return self.clf.predict_proba(self.vec.transform([m.text for m in msgs]))[:, 1]

    def predict(self, text: str, sender: str) -> Prediction:
        score = float(self.clf.predict_proba(self.vec.transform([text]))[0, 1])
        return Prediction(is_scam=score >= self.threshold, score=score)
