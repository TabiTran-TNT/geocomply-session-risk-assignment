"""Plot the selected model's saved cross-validation results without retraining."""

from pathlib import Path

import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve, precision_score, recall_score


def plot_evaluation(metrics, predictions, output_path, threshold=0.5):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5), constrained_layout=True)
    for fold, group in predictions.groupby('validation_fold'):
        precision, recall, _ = precision_recall_curve(group['label'], group['risk_score'])
        ap = average_precision_score(group['label'], group['risk_score'])
        line, = axes[0].plot(recall, precision, label=f'Fold {fold} (AP={ap:.3f})', linewidth=1.4)
        predicted = group['risk_score'].ge(threshold)
        axes[0].scatter(
            recall_score(group['label'], predicted),
            precision_score(group['label'], predicted, zero_division=0),
            color=line.get_color(), s=35, zorder=3,
        )
    axes[0].set(
        title=f'Precision-recall by held-out account fold\nCircles: threshold {threshold:g}',
        xlabel='Recall', ylabel='Precision', xlim=(0, 1), ylim=(0, 1.03),
    )
    axes[0].legend(loc='lower left', fontsize=9)

    columns = ['ap', 'pr_auc', 'precision', 'recall']
    means, deviations = metrics[columns].mean(), metrics[columns].std()
    positions = np.arange(len(columns))
    axes[1].bar(positions, means, yerr=deviations, capsize=4, color='tab:blue', alpha=0.85)
    for position, mean, deviation in zip(positions, means, deviations):
        axes[1].text(position, mean + deviation + 0.02, f'{mean:.3f}', ha='center', fontsize=10)
    axes[1].set(
        title='Selected model: mean over five folds\nError bars: fold standard deviation, not confidence intervals',
        ylabel='Metric value', ylim=(0, 1.08), xticks=positions,
        xticklabels=['AP', 'PR-AUC\n(trapezoidal)', f'Precision\n@{threshold:g}', f'Recall\n@{threshold:g}'],
    )
    for axis in axes:
        axis.grid(axis='y', alpha=0.2)
        axis.set_axisbelow(True)
    fig.suptitle('SignalWatch | Logistic Regression L2 | no version or reported hour', fontsize=14)
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def main():
    root = Path(__file__).resolve().parents[1]
    metrics = pd.read_csv(root / 'reports/cv_metrics.csv')
    predictions = pd.read_csv(root / 'outputs/cv_predictions.csv')
    artifact = joblib.load(root / 'models/model.joblib')
    plot_evaluation(metrics, predictions, root / 'reports/evaluation.png', artifact['threshold'])
    print('Saved reports/evaluation.png')


if __name__ == '__main__':
    main()
