import time
import logging
from typing import Optional

import pandas as pd

from nba_api.stats.static import teams
from nba_api.stats.endpoints import LeagueGameFinder

logger = logging.getLogger(__name__)


def _apply_custom_headers():
    """Try to set custom headers used by nba_api internals to mimic a browser.
    This is best-effort: if internal shape changes, we'll silently continue.
    """
    try:
        import nba_api.stats.library.http as nba_http  # type: ignore

        nba_http._HEADERS = {
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) '
                          'AppleWebKit/537.36 (KHTML, like Gecko) '
                          'Chrome/120.0.0.0 Safari/537.36',
            'Referer': 'https://www.nba.com/',
            'Origin': 'https://www.nba.com'
        }
        logger.debug('Applied custom headers to nba_api')
    except Exception:
        # If the internal module is not present/changed, continue without failing.
        logger.debug('Could not apply custom headers to nba_api; continuing')


def find_team_id_by_abbrev(abbrev: str) -> Optional[int]:
    t = teams.find_team_by_abbreviation(abbrev)
    if t:
        return t.get('id')
    return None


def fetch_team_games(team_abbrev: str = 'OKC', season: str = '2024-25',
                     delay_seconds: float = 2.0, max_retries: int = 3) -> pd.DataFrame:
    """
    Fetch team game logs for a season using nba_api LeagueGameFinder.

    - Applies custom headers (best-effort) to mimic a browser.
    - Enforces delay between calls to reduce rate-limit errors.
    - Retries with exponential backoff on failure.

    Returns a pandas DataFrame with the raw endpoint data frames[0].
    """
    _apply_custom_headers()

    team_id = find_team_id_by_abbrev(team_abbrev)
    if not team_id:
        raise ValueError(f'Could not find team id for abbreviation {team_abbrev}')

    attempt = 0
    while attempt < max_retries:
        try:
            logger.info('Requesting LeagueGameFinder for team_id=%s season=%s', team_id, season)
            finder = LeagueGameFinder(team_id_nullable=team_id, season_nullable=season)
            # LeagueGameFinder returns a list of DataFrames; usually the first contains games
            df = finder.get_data_frames()[0]
            # convert column names to friendly names (pandas default)
            df = pd.DataFrame(df)
            # Respectful delay
            time.sleep(delay_seconds)
            return df
        except Exception as e:
            wait = 2 ** attempt
            logger.warning('Attempt %d failed: %s — retrying in %ds', attempt + 1, e, wait)
            time.sleep(wait)
            attempt += 1

    raise RuntimeError('Failed to fetch team games after retries')


if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO)
    df = fetch_team_games('OKC', '2024-25', delay_seconds=2.0)
    print(df.head().to_string())
