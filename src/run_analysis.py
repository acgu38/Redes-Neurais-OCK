import argparse
import logging
from typing import List

import pandas as pd

from src.data.collect_nba import fetch_team_games
from src.models.linear_regression import fit_linear_model, plot_scatter_with_regression, plot_pred_vs_real, plot_trend_with_ci, confusion_matrix_for_regression
from src.models.logistic_regression import fit_logistic_model, plot_roc, plot_probabilities, plot_confusion_matrix, feature_importance


logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def parse_list(s: str) -> List[str]:
    return [x.strip() for x in s.split(',') if x.strip()]


def main():
    parser = argparse.ArgumentParser(description='NBA OKC predictive models (Regression and Logistic)')
    parser.add_argument('--season', default='2024-25')
    parser.add_argument('--team', default='OKC')
    parser.add_argument('--model', choices=['linear', 'logistic'], required=True)
    parser.add_argument('--x', required=True, help='Comma-separated list of predictor column names')
    parser.add_argument('--y', required=True, help='Target column name')
    parser.add_argument('--delay', type=float, default=2.0, help='Delay between API calls (seconds)')

    args = parser.parse_args()

    df = fetch_team_games(team_abbrev=args.team, season=args.season, delay_seconds=args.delay)

    x_cols = parse_list(args.x)
    y_col = args.y

    # Basic validation
    missing = [c for c in x_cols + [y_col] if c not in df.columns]
    if missing:
        logger.error('Missing columns in fetched data: %s', missing)
        logger.info('Available columns: %s', df.columns.tolist())
        return

    if args.model == 'linear':
        model_objs, result_df = fit_linear_model(df, x_cols, y_col)
        print('Coefficients (statsmodels):')
        print(model_objs['coef_df'].to_string(index=False))
        # plots
        for x in x_cols:
            plot_scatter_with_regression(result_df, x, y_col, model_objs['sklearn_model'])
        plot_pred_vs_real(result_df, y_col)
        cm = confusion_matrix_for_regression(result_df, y_col)
        print('Confusion matrix (threshold=median):')
        print(cm)

    else:  # logistic
        clf, result_df = fit_logistic_model(df, x_cols, y_col)
        print('Feature importance (by abs coef):')
        print(feature_importance(clf, x_cols).to_string(index=False))
        plot_roc(result_df, y_col)
        plot_probabilities(result_df, y_col)
        plot_confusion_matrix(result_df, y_col)


if __name__ == '__main__':
    main()
