import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, classification_report
from data_loader import load_data, get_feature_columns, map_to_fatigue

def train_model():
    df = load_data()
    features = get_feature_columns(df)
    X = df[features].apply(pd.to_numeric, errors='coerce').fillna(0)
    y = df['label'].str.strip()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    model = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)

    print(f"Model Accuracy: {acc * 100:.2f}%")
    print(f"\nClassification Report:\n{classification_report(y_test, y_pred)}")

    return model, X_test, y_test, acc

def predict_single(model, row):
    pred = model.predict([row])[0]
    proba = model.predict_proba([row])[0]
    confidence = round(max(proba) * 100, 2)
    fatigue = map_to_fatigue(pred)

    color_map = {
        'Alert':        '#4CAF50',
        'Mild Fatigue': '#FFA500',
        'High Fatigue': '#FF4C4C'
    }
    rec_map = {
        'Alert':        'You are alert and focused. Keep it up!',
        'Mild Fatigue': 'Take a short break. Hydrate and stretch.',
        'High Fatigue': 'Stop activity immediately. Rest is needed.'
    }

    return {
        'raw_label':    pred,
        'fatigue_state': fatigue,
        'confidence':   confidence,
        'color':        color_map[fatigue],
        'recommendation': rec_map[fatigue]
    }

if __name__ == "__main__":
    print("Training Random Forest on EEG Brainwave Dataset...")
    train_model()
