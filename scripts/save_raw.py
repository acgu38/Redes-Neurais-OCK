import logging
from datetime import datetime
from pathlib import Path
import sys

# ensure project root is on sys.path so `src` package imports work when running scripts
proj_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(proj_root))

from src.data.collect_nba import fetch_team_games

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def main(team='OKC', season='2024-25', delay=2.0):
    df = fetch_team_games(team_abbrev=team, season=season, delay_seconds=delay)
    out_dir = Path(__file__).resolve().parents[1] / 'data' / 'raw'
    out_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime('%Y%m%d_%H%M%S')
    out_file = out_dir / f'okc_{season.replace("/", "-")}_{ts}.csv'
    df.to_csv(out_file, index=False)
    logger.info('Saved %d rows to %s', len(df), out_file)


if __name__ == '__main__':
    main()
