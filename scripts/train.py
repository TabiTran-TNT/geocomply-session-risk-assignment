"""Evaluate the selected L2 model, refit on labelled data, and save its artifact."""

from pathlib import Path
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.exceptions import ConvergenceWarning
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    auc, average_precision_score, precision_recall_curve, precision_score, recall_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from scripts.features import (
    CATEGORICAL_COLUMNS, NUMERIC_COLUMNS, PERMISSIONS, SENSORS, extract_features,
)
from scripts.plot_results import plot_evaluation


THRESHOLD = 0.5


def build_pipeline():
    numeric = NUMERIC_COLUMNS + ['permission_count'] + [
        f'{sensor}_{stat}' for sensor in SENSORS for stat in ['mean', 'var', 'n']
    ] + ['sensor_count']
    categorical = CATEGORICAL_COLUMNS + ['event_weekday']
    unchanged = [f'permission_{permission}' for permission in PERMISSIONS] + [
        'sensor_consistency_missing', 'battery_level_missing',
        'event_hour_sin', 'event_hour_cos',
    ] + [f'{sensor}_present' for sensor in SENSORS]
    preprocessing = ColumnTransformer([
        ('numeric', Pipeline([
            ('imputer', SimpleImputer(strategy='median')),
            ('scaler', StandardScaler()),
        ]), numeric),
        ('categorical', OneHotEncoder(handle_unknown='ignore'), categorical),
        ('unchanged', 'passthrough', unchanged),
    ])
    return Pipeline([
        ('features', FunctionTransformer(extract_features)),
        ('preprocessing', preprocessing),
        ('model', LogisticRegression(C=1.0, l1_ratio=0.0, solver='lbfgs', max_iter=1000)),
    ])


def evaluate(sessions, fold_ids):
    """Fit a fresh pipeline per fold; return metrics and out-of-fold risk scores."""
    results = []
    oof_scores = pd.Series(np.nan, index=sessions.index, dtype=float)
    for fold in sorted(fold_ids.unique()):
        val_mask = fold_ids.eq(fold)
        train, validation = sessions.loc[~val_mask], sessions.loc[val_mask]
        if set(train['account_id']) & set(validation['account_id']):
            raise ValueError('An account appears in both train and validation.')
        pipeline = build_pipeline()
        pipeline.fit(train, train['label'])
        scores = pipeline.predict_proba(validation)[:, 1]
        predicted = (scores >= THRESHOLD).astype(int)
        curve_precision, curve_recall, _ = precision_recall_curve(validation['label'], scores)
        oof_scores.loc[val_mask] = scores
        result = {
            'fold': int(fold), 'train_sessions': len(train), 'validation_sessions': len(validation),
            'ap': average_precision_score(validation['label'], scores),
            'pr_auc': auc(curve_recall, curve_precision),
            'precision': precision_score(validation['label'], predicted, zero_division=0),
            'recall': recall_score(validation['label'], predicted, zero_division=0),
        }
        results.append(result)
        print(
            f"Fold {fold}: AP={result['ap']:.4f}, PR-AUC={result['pr_auc']:.4f}, "
            f"precision={result['precision']:.4f}, recall={result['recall']:.4f}", flush=True,
        )
    if oof_scores.isna().any():
        raise ValueError('Some sessions have no validation prediction.')
    return pd.DataFrame(results), oof_scores


def load_data():
    root = Path(__file__).resolve().parents[1]
    sessions = pd.read_csv(root / 'sessions_train.csv')
    assignments = pd.read_csv(root / 'data/splits/account_folds.csv').set_index('account_id')['validation_fold']
    if not assignments.index.is_unique or set(assignments.index) != set(sessions['account_id']):
        raise ValueError('The fold mapping must contain each dataset account exactly once.')
    fold_ids = sessions['account_id'].map(assignments)
    if set(fold_ids) != set(range(5)):
        raise ValueError('Expected five saved folds numbered 0 through 4.')
    return sessions, fold_ids


def main():
    warnings.filterwarnings('error', category=ConvergenceWarning)
    root = Path(__file__).resolve().parents[1]
    reports, outputs, models = root / 'reports', root / 'outputs', root / 'models'
    for directory in [reports, outputs, models]:
        directory.mkdir(exist_ok=True)
    sessions, fold_ids = load_data()
    metrics, scores = evaluate(sessions, fold_ids)
    predictions = sessions[['session_id', 'account_id', 'label']].assign(
        validation_fold=fold_ids, risk_score=scores,
    )
    metrics.to_csv(reports / 'cv_metrics.csv', index=False)
    predictions.to_csv(outputs / 'cv_predictions.csv', index=False)
    plot_evaluation(metrics, predictions, reports / 'evaluation.png', THRESHOLD)
    print('\nFive-fold metrics (mean and sample standard deviation):')
    print(metrics[['ap', 'pr_auc', 'precision', 'recall']].agg(['mean', 'std']).round(4).to_string())

    # Validation results above are separate from this final fit on all labelled sessions.
    final_pipeline = build_pipeline()
    final_pipeline.fit(sessions, sessions['label'])
    joblib.dump({'pipeline': final_pipeline, 'threshold': THRESHOLD}, models / 'model.joblib', compress=3)
    print('\nSaved reports/cv_metrics.csv, reports/evaluation.png and models/model.joblib')


if __name__ == '__main__':
    main()
