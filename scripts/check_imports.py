import importlib
mods = ['pandas','numpy','nba_api','statsmodels','sklearn']
missing = []
for m in mods:
    try:
        mod = importlib.import_module(m)
        print(m, 'version->', getattr(mod, '__version__', 'unknown'))
    except Exception as e:
        print(m, 'import failed:', e)
        missing.append(m)
print('missing->', missing)
