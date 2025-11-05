import sys
from pathlib import Path
import logging

# ensure project root is on sys.path
proj_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(proj_root))

from src.models.train_linear import train_linear_model, load_latest_processed
import argparse

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def main(argv=None):
    parser = argparse.ArgumentParser(description='Run linear regression on processed NBA features')
    parser.add_argument('--x', nargs='+', help='Independent variable columns (space separated). Example: --x PTS_avg_sofar AST_avg_sofar')
    parser.add_argument('--y', default='PTS', help='Dependent variable column name (default: PTS)')
    parser.add_argument('--predict-csv', help='Path to CSV with new X values to predict (must contain same X columns)')
    parser.add_argument('--interactive', action='store_true', help='Interactive prompt to select X and Y from available columns')
    args = parser.parse_args(argv)

    processed = load_latest_processed()
    logger.info('Using processed file: %s', processed)
    import pandas as pd

    df = pd.read_csv(processed)

    # If interactive, show numeric columns and prompt
    numeric_cols = [c for c,d in df.dtypes.items() if d.kind in 'biufc']
    if args.interactive and (args.x is None):
        print('\nAvailable numeric columns:')
        for i,c in enumerate(numeric_cols):
            print(f'  {i+1}. {c}')
        sel = input('\nEnter comma-separated indices for X (e.g. 1,3,5): ').strip()
        try:
            idxs = [int(x.strip())-1 for x in sel.split(',') if x.strip()]
            x_cols = [numeric_cols[i] for i in idxs]
        except Exception:
            x_cols = None
        y_col = args.y
        if args.interactive:
            y_sel = input(f"Enter index for Y (default '{y_col}'): ").strip()
            if y_sel:
                try:
                    y_idx = int(y_sel)-1
                    y_col = numeric_cols[y_idx]
                except Exception:
                    pass
    else:
        x_cols = args.x
        y_col = args.y

    # choose default features if none provided
    if x_cols is None:
        candidates = ['PTS_avg_sofar', 'AST_avg_sofar', 'REB_avg_sofar', 'FG_PCT', 'FG3_PCT']
        x_cols = [c for c in candidates if c in df.columns]

    out_dir = Path(__file__).resolve().parents[1] / 'outputs' / 'linear'
    out_dir.mkdir(parents=True, exist_ok=True)

    logger.info('Training linear model with X=%s, Y=%s', x_cols, y_col)

    # optional predictions input
    new_X = None
    if args.predict_csv:
        new_X = pd.read_csv(args.predict_csv)

    model_info, result_df = train_linear_model(df, x_cols, y_col, out_dir, new_X=new_X)

    logger.info('Training complete. MSE: %s', model_info['mse'])
    logger.info('Coefficients saved under %s', out_dir)
    if model_info.get('predictions_file'):
        logger.info('Predictions saved to %s', model_info['predictions_file'])


if __name__ == '__main__':
    main()
