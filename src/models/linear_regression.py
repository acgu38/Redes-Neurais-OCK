from typing import List, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.linear_model import LinearRegression
import statsmodels.api as sm


def fit_linear_model(df: pd.DataFrame, x_cols: List[str], y_col: str) -> Tuple[object, pd.DataFrame]:
    """Fit linear regression and return model and a results DataFrame with predictions."""
    X = df[x_cols].values
    y = df[y_col].values

    lr = LinearRegression()
    lr.fit(X, y)
    preds = lr.predict(X)

    # statsmodels for coefficients and CI
    X_sm = sm.add_constant(df[x_cols])
    ols = sm.OLS(df[y_col], X_sm).fit()

    coef_df = pd.DataFrame({'variable': ['const'] + x_cols,
                            'coef': ols.params.values,
                            'pvalue': ols.pvalues.values})

    result_df = df.copy()
    result_df['_predicted'] = preds
    result_df['_residual'] = result_df[y_col] - result_df['_predicted']

    return {'sklearn_model': lr, 'statsmodels_ols': ols, 'coef_df': coef_df}, result_df


def plot_scatter_with_regression(result_df: pd.DataFrame, x_col: str, y_col: str, model):
    plt.figure(figsize=(8, 6))
    sns.regplot(x=x_col, y=y_col, data=result_df, ci=95, line_kws={'color': 'red'})
    plt.title(f'Scatter with regression line: {y_col} ~ {x_col}')
    plt.tight_layout()


def plot_pred_vs_real(result_df: pd.DataFrame, y_col: str):
    plt.figure(figsize=(8, 6))
    plt.plot(result_df[y_col].values, label='Real')
    plt.plot(result_df['_predicted'].values, label='Predicted')
    plt.legend()
    plt.title('Predicted vs Real')
    plt.tight_layout()


def plot_trend_with_ci(ols_model, df: pd.DataFrame, x_col: str, y_col: str):
    # Use statsmodels get_prediction for CI
    X_new = sm.add_constant(df[[x_col]])
    pred = ols_model.get_prediction(X_new)
    pred_summary = pred.summary_frame(alpha=0.05)

    plt.figure(figsize=(10, 6))
    plt.plot(df[x_col], df[y_col], 'o', label='data')
    plt.plot(df[x_col], pred_summary['mean'], 'r-', label='fitted')
    plt.fill_between(df[x_col], pred_summary['mean_ci_lower'], pred_summary['mean_ci_upper'], color='r', alpha=0.2)
    plt.legend()
    plt.title('Trend with 95% CI')
    plt.tight_layout()


def confusion_matrix_for_regression(result_df: pd.DataFrame, y_col: str, threshold: float = None):
    """Create a confusion-matrix-like table by thresholding the numeric outcome.
    This is nonstandard but implemented per requirements: threshold defaults to median if not provided.
    """
    from sklearn.metrics import confusion_matrix

    if threshold is None:
        threshold = result_df[y_col].median()

    y_true = (result_df[y_col] >= threshold).astype(int)
    y_pred = (result_df['_predicted'] >= threshold).astype(int)

    cm = confusion_matrix(y_true, y_pred)
    return cm
