# Water Potability ML Project

This project implements a complete ML pipeline for the provided `water_potability.csv` dataset: data loading, preprocessing, model training with cross-validation and hyperparameter search, evaluation, and a Gradio web app for predictions.

Quick start

1. Create a Python environment and install requirements:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

2. Train the model:

```bash
python src/train.py
```

3. Run the Gradio app locally:

```bash
python app.py
```

4. Deploy to Hugging Face Spaces:
- Create a new Space (Gradio) and push this repository. Ensure `requirements.txt` is present and the entry point is `app.py`.

Project structure

- `src/train.py` — training, CV, hyperparameter search, and model saving
- `src/predict.py` — helper to load model and predict on a single sample
- `app.py` — Gradio interface
- `requirements.txt` — Python package requirements

Preprocessing steps performed

- Removed exact duplicate rows
- Outlier removal using IQR rule (multiplier=3.0)
- Missing-value imputation using median per column
- Power transform (`yeo-johnson`) to reduce skew
- Standard scaling (`StandardScaler`) to standardize features
- Class balancing on training folds using `SMOTE`

Model selection and results

- **Primary model**: `RandomForestClassifier` chosen for robustness to feature scaling, ability to handle non-linear interactions, and strong baseline performance on tabular data.
- **Hyperparameter tuning**: Grid search over `n_estimators`, `max_depth`, and `min_samples_split` with 5-fold stratified CV (scoring=`roc_auc`).
- **Best params found**: `{'clf__max_depth': None, 'clf__min_samples_split': 5, 'clf__n_estimators': 200}`
- **Test performance** (example run): Accuracy 0.663, ROC AUC 0.682. See `src/train.py` output for full classification report and confusion matrix.

Deployment to Hugging Face Spaces

- This repository contains a Gradio app (`app.py`) that loads the saved model from `models/best_model.joblib` and exposes a web UI.
- To deploy: create a new Gradio Space on Hugging Face, push this repository, and ensure `requirements.txt` is present and the entry point is `app.py`.

