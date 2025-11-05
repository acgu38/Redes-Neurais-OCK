from pathlib import Path
from typing import List

import pandas as pd


def find_latest_raw(team='okc', season='2024-25') -> Path:
    raw_dir = Path(__file__).resolve().parents[2] / 'data' / 'raw'
    pattern = f"{team}_{season.replace('/','-')}*".lower()
    files = sorted([p for p in raw_dir.glob('*.csv') if p.name.lower().startswith(f'{team}_{season.replace("/","-")}')])
    if not files:
        raise FileNotFoundError('No raw CSV found for pattern ' + pattern)
    return files[-1]


def load_raw(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    # normalize column names to upper-case for consistency
    df.columns = [c.upper() for c in df.columns]
    return df


def compute_shooting_metrics(df: pd.DataFrame) -> pd.DataFrame:
    """Compute 2P and 3P attempts/made and percentages when possible."""
    df = df.copy()
    # 3P made/attempt columns from NBA: FG3M, FG3A; overall FGM/FGA
    if 'FGM' in df.columns and 'FG3M' in df.columns:
        df['2P_M'] = pd.to_numeric(df['FGM'], errors='coerce').fillna(0) - pd.to_numeric(df['FG3M'], errors='coerce').fillna(0)
    else:
        df['2P_M'] = 0.0

    if 'FGA' in df.columns and 'FG3A' in df.columns:
        df['2P_A'] = pd.to_numeric(df['FGA'], errors='coerce').fillna(0) - pd.to_numeric(df['FG3A'], errors='coerce').fillna(0)
    else:
        df['2P_A'] = 0.0

    # vectorized percentages (safe)
    fg3a = pd.to_numeric(df.get('FG3A', pd.Series([0] * len(df))), errors='coerce').fillna(0)
    fg3m = pd.to_numeric(df.get('FG3M', pd.Series([0] * len(df))), errors='coerce').fillna(0)
    df['FG3_PCT'] = (fg3m / fg3a).replace([pd.NA, pd.NaT, float('inf')], 0).fillna(0)

    two_pa = pd.to_numeric(df['2P_A'], errors='coerce').fillna(0)
    two_pm = pd.to_numeric(df['2P_M'], errors='coerce').fillna(0)
    df['FG2_PCT'] = (two_pm / two_pa).replace([pd.NA, pd.NaT, float('inf')], 0).fillna(0)

    fga = pd.to_numeric(df.get('FGA', pd.Series([0] * len(df))), errors='coerce').fillna(0)
    fgm = pd.to_numeric(df.get('FGM', pd.Series([0] * len(df))), errors='coerce').fillna(0)
    df['FG_PCT'] = (fgm / fga).replace([pd.NA, pd.NaT, float('inf')], 0).fillna(0)

    return df


def estimate_possessions(df: pd.DataFrame) -> pd.DataFrame:
    """Estimate possessions per game using a common formula when required columns exist.
    possessions = FGA + 0.4*FTA - OREB + TO
    We'll only compute if the necessary columns exist; otherwise create NaNs.
    """
    df = df.copy()
    if all(c in df.columns for c in ['FGA', 'FTA', 'OREB', 'TO']):
        df['POSS'] = pd.to_numeric(df['FGA'], errors='coerce').fillna(0) + 0.4 * pd.to_numeric(df['FTA'], errors='coerce').fillna(0) - pd.to_numeric(df['OREB'], errors='coerce').fillna(0) + pd.to_numeric(df['TO'], errors='coerce').fillna(0)
    else:
        df['POSS'] = pd.NA
    return df


def scale_features(df: pd.DataFrame, feature_cols: List[str]) -> pd.DataFrame:
    """Standard scale selected feature columns and append with suffix _scaled."""
    from sklearn.preprocessing import StandardScaler

    scaler = StandardScaler()
    available = [c for c in feature_cols if c in df.columns]
    if not available:
        return df

    vals = df[available].astype(float).fillna(0).values
    scaled = scaler.fit_transform(vals)
    df = df.copy()
    for i, c in enumerate(available):
        df[f'{c}_scaled'] = scaled[:, i]
    return df


def add_game_date(df: pd.DataFrame) -> pd.DataFrame:
    # operate on a copy to avoid SettingWithCopy warnings
    df = df.copy()
    if 'GAME_DATE' in df.columns:
        df['GAME_DATE'] = pd.to_datetime(df['GAME_DATE'])
    elif 'GAME_DATE_EST' in df.columns:
        df['GAME_DATE'] = pd.to_datetime(df['GAME_DATE_EST'])
    else:
        # if no date, create index-based ordering
        df['GAME_DATE'] = pd.NaT
    return df


def add_home_flag(df: pd.DataFrame, team_abbrev: str = 'OKC') -> pd.DataFrame:
    # Heuristic: if MATCHUP contains '@' then away, else home
    df = df.copy()
    if 'MATCHUP' in df.columns:
        df['HOME'] = (~df['MATCHUP'].astype(str).str.contains('@')).astype(int)
    else:
        # fallback: if HOME/AWAY column present
        if 'HOME' not in df.columns:
            df['HOME'] = 1
    return df


def compute_expanding_means(df: pd.DataFrame, group_col: str = 'TEAM_ID', cols: List[str] = None) -> pd.DataFrame:
    if cols is None:
        cols = ['PTS', 'AST', 'REB', 'FGM', 'FGA', 'FG3M', 'FG3A']

    # ensure date
    df = add_game_date(df)
    df = df.sort_values('GAME_DATE', na_position='last').reset_index(drop=True).copy()

    for col in cols:
        avg_col = f'{col}_avg_sofar'
        if col in df.columns:
            # compute expanding mean per team and shift by 1 to avoid leakage
            df[avg_col] = df.groupby(group_col)[col].transform(lambda g: g.expanding().mean().shift(1))
            # ensure numeric
            df[avg_col] = pd.to_numeric(df[avg_col], errors='coerce')
            # fill NaNs with overall mean (vectorized assignment)
            mean_val = df[avg_col].mean(skipna=True)
            if pd.isna(mean_val):
                mean_val = 0.0
            df[avg_col] = df[avg_col].fillna(mean_val)
        else:
            df[avg_col] = 0.0

    return df


def basic_feature_pipeline(raw_path: Path = None, team='okc', season='2024-25') -> pd.DataFrame:
    if raw_path is None:
        raw_path = find_latest_raw(team, season)
    df = load_raw(raw_path)
    df = add_game_date(df)
    df = add_home_flag(df, team_abbrev=team.upper())
    # determine group col
    group_col = 'TEAM_ID' if 'TEAM_ID' in df.columns else 'TEAM_ID_home' if 'TEAM_ID_home' in df.columns else 'TEAM_ID'
    df = compute_expanding_means(df, group_col=group_col)
    return df
