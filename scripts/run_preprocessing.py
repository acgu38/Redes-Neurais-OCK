import logging
from pathlib import Path
from datetime import datetime
import sys

# ensure project root on path
proj_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(proj_root))

from src.prep.preprocessing import basic_feature_pipeline

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def main(team='okc', season='2024-25'):
    df = basic_feature_pipeline(team=team, season=season)
    # feature engineering: shooting metrics, possessions
    from src.prep.preprocessing import compute_shooting_metrics, estimate_possessions, scale_features

    df = compute_shooting_metrics(df)
    df = estimate_possessions(df)

    # choose some common features to scale
    feature_cols = ['PTS_avg_sofar', 'AST_avg_sofar', 'REB_avg_sofar', 'FG_PCT', 'FG3_PCT', 'FG2_PCT']
    df = scale_features(df, feature_cols)
    out_dir = Path(__file__).resolve().parents[1] / 'data' / 'processed'
    out_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime('%Y%m%d_%H%M%S')
    out_file = out_dir / f'okc_{season.replace("/","-")}_features_{ts}.csv'
    df.to_csv(out_file, index=False)
    logger.info('Saved processed features to %s (rows=%d)', out_file, len(df))


if __name__ == '__main__':
    main()
