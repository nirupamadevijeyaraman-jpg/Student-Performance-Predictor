import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

FEATURES = ["study_hours", "attendance", "sleep_hours",
            "assignment_completion", "previous_score"]

def make_demo_data(n=600, seed=42):
    """Create reproducible illustrative data; no real student records are used."""
    rng = np.random.default_rng(seed)
    study = rng.uniform(0, 10, n)
    attendance = rng.uniform(40, 100, n)
    sleep = rng.uniform(4, 10, n)
    assignments = rng.uniform(20, 100, n)
    previous = rng.uniform(25, 100, n)
    score = (study * 4 + attendance * 0.20 + sleep * 1.2
             + assignments * 0.18 + previous * 0.25
             + rng.normal(0, 7, n))
    category = np.where(score >= 75, "High",
               np.where(score >= 55, " متوسط".strip(), "Needs Support"))
    return pd.DataFrame({
        "study_hours": study, "attendance": attendance, "sleep_hours": sleep,
        "assignment_completion": assignments, "previous_score": previous,
        "performance": category
    })

def train_model():
    data = make_demo_data()
    X, y = data[FEATURES], data["performance"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    model = RandomForestClassifier(n_estimators=150, random_state=42)
    model.fit(X_train, y_train)
    return model, accuracy_score(y_test, model.predict(X_test))
