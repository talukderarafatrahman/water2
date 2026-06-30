import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, PowerTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, roc_auc_score, accuracy_score, confusion_matrix
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import SMOTE
import joblib

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
DATA_PATH = os.path.join(ROOT, 'water_potability.csv')
MODEL_OUT = os.path.join(ROOT, 'models', 'best_model.joblib')


def load_data(path=None):
    p = path or DATA_PATH
    df = pd.read_csv(p)
    return df

def remove_outliers_iqr(df, cols, multiplier=3.0):
    clean = df.copy()
    for c in cols:
        if c not in clean.columns:
            continue
        q1 = clean[c].quantile(0.25)
        q3 = clean[c].quantile(0.75)
        iqr = q3 - q1
        low = q1 - multiplier * iqr
        high = q3 + multiplier * iqr
        clean = clean[(clean[c].isna()) | ((clean[c] >= low) & (clean[c] <= high))]
    return clean


def build_pipeline(numeric_features):
    numeric_transformer = Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('power', PowerTransformer(method='yeo-johnson')),
        ('scaler', StandardScaler())
    ])

    preproc = ColumnTransformer([('num', numeric_transformer, numeric_features)])
    pipeline = ImbPipeline([
        ('preproc', preproc),
      
        ('smote', SMOTE(random_state=42)),
        ('clf', RandomForestClassifier(random_state=42))
    ])
    return pipeline


def main():
    df = load_data()
    print('Initial dataset shape:', df.shape)
    print('Missing per column:\n', df.isnull().sum())

    before = df.shape[0]
    df = df.drop_duplicates()
    print(f'Removed {before - df.shape[0]} duplicate rows')

    if 'Potability' not in df.columns:
        raise ValueError('Dataset must contain a Potability column')

    X = df.drop('Potability', axis=1)
    y = df['Potability']
    numeric_features = X.select_dtypes(include=[np.number]).columns.tolist()
    print('Numeric features detected:', numeric_features)

    df_clean = pd.concat([X, y], axis=1)
    df_clean = remove_outliers_iqr(df_clean, numeric_features, multiplier=3.0)
    print('Shape after outlier removal:', df_clean.shape)

    X = df_clean.drop('Potability', axis=1)
    y = df_clean['Potability']

    X_train, X_test, y_train, y_test = train_test_split(
        X[numeric_features], y, test_size=0.2, random_state=42, stratify=y
    )

    pipeline = build_pipeline(numeric_features)

    param_grid = {
        'clf__n_estimators': [100, 200],
        'clf__max_depth': [None, 10],
        'clf__min_samples_split': [2, 5]
    }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    grid = GridSearchCV(pipeline, param_grid, cv=cv, scoring='roc_auc', n_jobs=-1, verbose=1)
    print('Starting model search (this may take several minutes)...')
    grid.fit(X_train, y_train)

    print('Best params:', grid.best_params_)
    best = grid.best_estimator_

    preds = best.predict(X_test)
    probs = best.predict_proba(X_test)[:, 1]
    print('Test accuracy:', accuracy_score(y_test, preds))
    print('Test ROC AUC:', roc_auc_score(y_test, probs))
    print('Confusion matrix:\n', confusion_matrix(y_test, preds))
    print(classification_report(y_test, preds))

    outdir = os.path.join(ROOT, 'models')
    os.makedirs(outdir, exist_ok=True)
    joblib.dump(grid.best_estimator_, os.path.join(outdir, 'best_model.joblib'))
    print('Saved model to', os.path.join(outdir, 'best_model.joblib'))

if __name__ == '__main__':
    main()
