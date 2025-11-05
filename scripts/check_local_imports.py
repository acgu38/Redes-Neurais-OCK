import sys
from pathlib import Path

# Ensure project root is on sys.path
proj_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(proj_root))

try:
    import src.data.collect_nba as c
    import src.models.linear_regression as lr
    import src.models.logistic_regression as logr
    import src.run_analysis as ra
    print('local imports OK')
except Exception as e:
    print('local import failed:', e)
