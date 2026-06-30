import os
import pandas as pd
import joblib
import gradio as gr

ROOT = os.path.abspath(os.path.dirname(__file__))
DATA_FILE = os.path.join(ROOT, 'water_potability.csv')
MODEL_FILE = os.path.join(ROOT, 'models', 'best_model.joblib')

if not os.path.exists(MODEL_FILE):
    raise FileNotFoundError('Model not found. Run src/train.py first to create the model.')

df = pd.read_csv(DATA_FILE)
if 'Potability' not in df.columns:
    raise ValueError('Expected Potability column in dataset')
features = df.drop('Potability', axis=1).columns.tolist()

model = joblib.load(MODEL_FILE)

def predict_interface(*vals):
    x = dict(zip(features, vals))
    X = pd.DataFrame([x])
    prob = float(model.predict_proba(X)[:, 1][0])
    pred = int(model.predict(X)[0])
    label = 'Potable' if pred == 1 else 'Not Potable'
    return f'{label} (probability={prob:.3f})'

inputs = [gr.Number(label=f) for f in features]
demo = gr.Interface(fn=predict_interface, inputs=inputs, outputs='text', title='Water Potability Predictor')

if __name__ == '__main__':
    demo.launch()
