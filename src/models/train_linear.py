from pathlib import Path
from typing import List, Tuple

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.linear_model import LinearRegression
import statsmodels.api as sm
from sklearn.metrics import mean_squared_error


def train_linear_model(df: pd.DataFrame, x_cols: List[str], y_col: str, output_dir: Path, new_X: pd.DataFrame = None) -> Tuple[dict, pd.DataFrame]:
    """Train linear regression (sklearn) and statsmodels OLS for statistics.
    Saves coefficients CSV and plots to output_dir.
    If `new_X` is provided (DataFrame with same feature columns), predictions for new_X are saved.
    Returns a dict with models and a result dataframe (with predictions).
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    plots_dir = output_dir / 'plots'
    plots_dir.mkdir(parents=True, exist_ok=True)

    # ensure columns exist
    missing = [c for c in x_cols + [y_col] if c not in df.columns]
    if missing:
        raise ValueError(f'Missing columns for training: {missing}')

    X = df[x_cols].astype(float).fillna(0)
    y = pd.to_numeric(df[y_col], errors='coerce')
    mask = ~y.isna()
    X = X.loc[mask]
    y = y.loc[mask]

    # sklearn model
    lr = LinearRegression()
    lr.fit(X, y)
    preds = lr.predict(X)

    result_df = df.copy()
    result_df.loc[mask, '_predicted'] = preds
    result_df.loc[mask, '_residual'] = result_df.loc[mask, y_col] - result_df.loc[mask, '_predicted']

    # statsmodels for coefficients, p-values and CI
    X_sm = sm.add_constant(X)
    ols = sm.OLS(y, X_sm).fit()

    # Build a clean coefficients table with standardized effect sizes
    params = ols.params
    bse = ols.bse
    tvals = ols.tvalues
    pvals = ols.pvalues
    ci = ols.conf_int()
    coef_rows = []
    y_std = y.std(ddof=0) if y.std(ddof=0) != 0 else 1.0
    for var in params.index:
        coef = params[var]
        sd_coef = np.nan
        impact = coef
        if var != 'const' and var in X.columns:
            xstd = X[var].std(ddof=0) if X[var].std(ddof=0) != 0 else 1.0
            sd_coef = coef * (xstd / y_std)
        coef_rows.append({
            'variable': var,
            'coef': float(coef),
            'std_err': float(bse.get(var, np.nan)),
            't': float(tvals.get(var, np.nan)),
            'p_value': float(pvals.get(var, np.nan)),
            'ci_lower': float(ci.loc[var, 0]) if var in ci.index else np.nan,
            'ci_upper': float(ci.loc[var, 1]) if var in ci.index else np.nan,
            'impact_per_unit': float(impact),
            'std_coef': float(sd_coef) if not np.isnan(sd_coef) else np.nan,
        })

    coef_table = pd.DataFrame(coef_rows)

    # Save coefficients table
    coef_file = output_dir / f'linear_coefs_{pd.Timestamp.now().strftime("%Y%m%d_%H%M%S")}.csv'
    coef_table.to_csv(coef_file, index=False)

    # Basic metrics
    mse = mean_squared_error(y, preds)

    # Plot: Predicted vs Real
    plt.figure(figsize=(8, 6))
    plt.plot(y.values, label='Real')
    plt.plot(preds, label='Predicted')
    plt.legend()
    plt.title('Predicted vs Real')
    plt.tight_layout()
    pv_file = plots_dir / 'predicted_vs_real.png'
    plt.savefig(pv_file)
    plt.close()

    # Plot: residuals histogram
    plt.figure(figsize=(8, 6))
    sns.histplot(result_df.loc[mask, '_residual'].astype(float).dropna(), kde=True)
    plt.title('Residuals distribution')
    plt.tight_layout()
    plt.savefig(plots_dir / 'residuals_hist.png')
    plt.close()

    # Confusion-matrix-like: threshold by median of y
    thresh = y.median()
    y_true = (y >= thresh).astype(int)
    y_pred_bin = (preds >= thresh).astype(int)
    from sklearn.metrics import confusion_matrix
    cm = confusion_matrix(y_true, y_pred_bin)
    plt.figure(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.title(f'Confusion-like matrix (thresh={thresh})')
    plt.tight_layout()
    plt.savefig(plots_dir / 'confusion_like.png')
    plt.close()

    # Scatter plots with regression line for each X vs Y (simple 2D reg)
    for x in x_cols:
        try:
            plt.figure(figsize=(7, 5))
            sns.regplot(x=x, y=y_col, data=result_df.loc[mask], ci=95, scatter_kws={'s': 30})
            plt.title(f'{y_col} ~ {x}')
            plt.tight_layout()
            plt.savefig(plots_dir / f'scatter_{x}_vs_{y_col}.png')
            plt.close()
        except Exception:
            continue

    # Trend with CI for first predictor if available (using statsmodels predict)
    if len(x_cols) >= 1:
        try:
            x0 = x_cols[0]
            grid = pd.DataFrame({x0: np.linspace(X[x0].min(), X[x0].max(), 100)})
            # other predictors set to mean
            for xi in x_cols[1:]:
                grid[xi] = X[xi].mean()
            # ensure columns ordering matches the model
            grid = grid[X.columns]
            grid_sm = sm.add_constant(grid)
            pred = ols.get_prediction(grid_sm)
            pred_df = pred.summary_frame(alpha=0.05)

            plt.figure(figsize=(10, 6))
            plt.plot(X[x0], y, 'o', alpha=0.5, label='data')
            plt.plot(grid[x0], pred_df['mean'], 'r-', label='fitted')
            plt.fill_between(grid[x0], pred_df['mean_ci_lower'], pred_df['mean_ci_upper'], color='r', alpha=0.2)
            plt.xlabel(x0)
            plt.ylabel(y_col)
            plt.title('Trend with 95% CI')
            plt.legend()
            plt.tight_layout()
            plt.savefig(plots_dir / 'trend_ci.png')
            plt.close()
        except Exception:
            # if predictive design doesn't line up with model exog, skip trend CI
            pass

    # If new_X is provided, produce predictions and save them
    new_preds_df = None
    pred_file = None
    if new_X is not None:
        # Validate columns
        missing_new = [c for c in x_cols if c not in new_X.columns]
        if missing_new:
            raise ValueError('New X is missing columns: ' + str(missing_new))
        X_new = new_X[x_cols].astype(float).fillna(0)
        new_preds = lr.predict(X_new)
        new_preds_df = new_X.copy()
        new_preds_df['_predicted'] = new_preds
        pred_file = output_dir / f'predictions_{pd.Timestamp.now().strftime("%Y%m%d_%H%M%S")}.csv'
        new_preds_df.to_csv(pred_file, index=False)

    return {'sklearn_model': lr, 'statsmodels_ols': ols, 'coef_table': coef_table, 'mse': mse, 'predictions_file': str(pred_file) if pred_file is not None else None}, result_df


def load_latest_processed(processed_dir: Path = None) -> Path:
    if processed_dir is None:
        # project root is two levels above this file: src/models -> src -> project
        processed_dir = Path(__file__).resolve().parents[2] / 'data' / 'processed'
    files = sorted(processed_dir.glob('*.csv'))
    if not files:
        raise FileNotFoundError('No processed CSV found in ' + str(processed_dir))
    return files[-1]
