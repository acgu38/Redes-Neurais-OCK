import json
from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import cross_val_score

# Import helper to find latest processed file
from pathlib import Path

# locate latest processed CSV in data/processed relative to project root
processed_dir = Path(__file__).resolve().parents[1] / 'data' / 'processed'
files = sorted(processed_dir.glob('*.csv'))
if not files:
    raise FileNotFoundError('No processed CSV found in ' + str(processed_dir))
processed = files[-1]
df = pd.read_csv(processed)

# consider numeric columns
numeric_cols = [c for c,d in df.dtypes.items() if d.kind in 'biufc']
# candidate targets to analyze
candidates = ['PTS', 'AST', 'REB', 'FG_PCT', 'FG3_PCT']
# filter to available
targets = [c for c in candidates if c in numeric_cols]

results = {}
for y in targets:
    y_series = pd.to_numeric(df[y], errors='coerce')
    mask = ~y_series.isna()
    X_df = df.loc[mask, numeric_cols].copy()
    y_valid = y_series.loc[mask]
    # drop target from predictors
    if y in X_df.columns:
        X_df = X_df.drop(columns=[y])
    # compute pearson correlations
    corrs = X_df.corrwith(y_valid).abs().sort_values(ascending=False)
    top_features = list(corrs.index[:10])

    # evaluate models using top k features (1..5)
    perf = []
    for k in range(1, min(6, len(top_features)+1)):
        cols = top_features[:k]
        Xk = X_df[cols].astype(float).fillna(0)
        model = LinearRegression()
        # use R^2 (CV mean)
        try:
            scores = cross_val_score(model, Xk, y_valid, cv=5, scoring='r2')
            r2_mean = float(np.nanmean(scores))
        except Exception:
            r2_mean = None
        perf.append({'k': k, 'features': cols, 'cv_r2': r2_mean})

    # choose best k by max r2
    best = max([p for p in perf if p['cv_r2'] is not None], key=lambda x: x['cv_r2']) if any(p['cv_r2'] is not None for p in perf) else None

    results[y] = {
        'top_corr_features': top_features[:10],
        'performance': perf,
        'best': best
    }

print(json.dumps({'processed_file': str(processed), 'results': results}, indent=2))
