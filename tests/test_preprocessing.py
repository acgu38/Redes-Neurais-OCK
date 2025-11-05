import pandas as pd
import numpy as np

from src.prep.preprocessing import compute_shooting_metrics, estimate_possessions, scale_features, compute_expanding_means


def make_sample_df():
    data = {
        'GAME_DATE': ['2025-10-01', '2025-10-03', '2025-10-05'],
        'TEAM_ID': [1, 1, 1],
        'MATCHUP': ['OKC vs LAL', 'OKC @ BOS', 'OKC vs NYK'],
        'FGM': [30, 28, 32],
        'FGA': [70, 68, 72],
        'FG3M': [10, 8, 12],
        'FG3A': [30, 25, 35],
        'FTA': [18, 20, 15],
        'OREB': [10, 8, 9],
        'TO': [12, 14, 11],
        'PTS': [80, 76, 90],
        'AST': [20, 18, 22],
        'REB': [40, 38, 45]
    }
    df = pd.DataFrame(data)
    df['GAME_DATE'] = pd.to_datetime(df['GAME_DATE'])
    return df


def test_shooting_and_possessions_and_scaling():
    df = make_sample_df()
    df2 = compute_shooting_metrics(df)
    assert '2P_M' in df2.columns and '2P_A' in df2.columns
    assert 'FG3_PCT' in df2.columns and 'FG2_PCT' in df2.columns and 'FG_PCT' in df2.columns

    df3 = estimate_possessions(df2)
    assert 'POSS' in df3.columns
    # non-negative possessions
    assert all(pd.to_numeric(df3['POSS'], errors='coerce').fillna(0) >= 0)

    scaled = scale_features(df3, ['PTS', 'AST', 'REB'])
    for c in ['PTS_scaled', 'AST_scaled', 'REB_scaled']:
        assert c in scaled.columns


def test_expanding_means():
    df = make_sample_df()
    df_sorted = compute_expanding_means(df, group_col='TEAM_ID', cols=['PTS', 'AST'])
    # expanding means shifted by 1: first row should equal fill value (filled with overall mean), but columns must exist
    assert 'PTS_avg_sofar' in df_sorted.columns and 'AST_avg_sofar' in df_sorted.columns
    # ensure type numeric
    assert np.issubdtype(df_sorted['PTS_avg_sofar'].dtype, np.number)
