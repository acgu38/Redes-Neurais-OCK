from typing import List, Tuple

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_curve, roc_auc_score, confusion_matrix


def fit_logistic_model(df: pd.DataFrame, x_cols: List[str], y_col: str) -> Tuple[object, pd.DataFrame]:
    X = df[x_cols].values
    y = df[y_col].values

    clf = LogisticRegression(max_iter=1000)
    clf.fit(X, y)
    probs = clf.predict_proba(X)[:, 1]
    preds = (probs > 0.5).astype(int)

    result_df = df.copy()
    result_df['_prob'] = probs
    result_df['_pred'] = preds

    return clf, result_df


def plot_roc(result_df: pd.DataFrame, y_col: str):
    fpr, tpr, _ = roc_curve(result_df[y_col], result_df['_prob'])
    auc = roc_auc_score(result_df[y_col], result_df['_prob'])
    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, label=f'ROC (AUC = {auc:.3f})')
    plt.plot([0, 1], [0, 1], '--', color='gray')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC Curve')
    plt.legend()
    plt.tight_layout()


def plot_probabilities(result_df: pd.DataFrame, y_col: str):
    plt.figure(figsize=(8, 6))
    sns.histplot(result_df['_prob'], bins=20, kde=True)
    plt.title('Predicted probabilities')
    plt.tight_layout()


def plot_confusion_matrix(result_df: pd.DataFrame, y_col: str):
    cm = confusion_matrix(result_df[y_col], result_df['_pred'])
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.title('Confusion Matrix')
    plt.tight_layout()


def feature_importance(clf: LogisticRegression, x_cols: List[str]):
    # Importance by absolute coefficient value
    coefs = clf.coef_[0]
    importance = pd.DataFrame({'feature': x_cols, 'coef': coefs, 'abs_coef': abs(coefs)})
    importance = importance.sort_values('abs_coef', ascending=False)
    return importance
