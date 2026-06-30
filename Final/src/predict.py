import os
import joblib
import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
MODEL_PATH = os.path.join(ROOT, 'models', 'best_model.joblib')

def load_model(path=None):
    p = path or MODEL_PATH
    return joblib.load(p)

def predict_single(model, input_dict):
    X = pd.DataFrame([input_dict])
    proba = float(model.predict_proba(X)[:, 1][0])
    pred = int(model.predict(X)[0])
    return {'prediction': pred, 'probability': proba}
