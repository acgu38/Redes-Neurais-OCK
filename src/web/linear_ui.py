from pathlib import Path
import json
from flask import Flask, request, redirect, url_for, send_from_directory
from flask import render_template_string
import pandas as pd
import logging

# ensure imports can find src
app = Flask(__name__)
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

from src.models.train_linear import train_linear_model, load_latest_processed

HTML_INDEX = '''
<!doctype html>
<title>Linear Regression UI</title>
<h2>Linear Regression - choose X and Y</h2>
<form method=post action="/train">
  <div>
    <label for="y_col">Select Y (dependent):</label>
    <select name="y_col">
      {% for c in cols %}
      <option value="{{c}}">{{c}}</option>
      {% endfor %}
    </select>
  </div>
  <div>
    <label>Choose X (independent) - ctrl/cmd+click to select multiple:</label><br>
    <select name="x_cols" multiple size=10>
      {% for c in cols %}
      <option value="{{c}}">{{c}}</option>
      {% endfor %}
    </select>
  </div>
  <div>
    <label for="predict_csv">Optional CSV file path (server-side) with new X rows to predict:</label><br>
    <input type="text" name="predict_csv" size=80 placeholder="data/new_inputs.csv">
  </div>
  <p><button type=submit>Train</button></p>
</form>
'''

HTML_RESULT = '''
<!doctype html>
<title>Linear Regression Results</title>
<h2>Training complete</h2>
<p>MSE: {{mse}}</p>
<p>Coefficients: <a href="/outputs/{{coef_rel}}">Download CSV</a></p>
<ul>
{% for f in plots %}
  <li><a href="/plots/{{f}}">{{f}}</a></li>
{% endfor %}
</ul>
{% if preds %}
<p>Predictions saved: <a href="/outputs/{{pred_rel}}">Download</a></p>
{% endif %}
'''


@app.route('/')
def index():
    processed = load_latest_processed()
    df = pd.read_csv(processed)
    cols = [c for c,d in df.dtypes.items() if d.kind in 'biufc']
    return render_template_string(HTML_INDEX, cols=cols)


@app.route('/train', methods=['POST'])
def train():
    processed = load_latest_processed()
    df = pd.read_csv(processed)
    cols = [c for c,d in df.dtypes.items() if d.kind in 'biufc']

    x_cols = request.form.getlist('x_cols')
    y_col = request.form.get('y_col') or 'PTS'
    predict_csv = request.form.get('predict_csv') or None

    if not x_cols:
        # choose defaults
        candidates = ['PTS_avg_sofar', 'AST_avg_sofar', 'REB_avg_sofar', 'FG_PCT', 'FG3_PCT']
        x_cols = [c for c in candidates if c in df.columns]

    new_X = None
    pred_rel = None
    try:
        new_X = pd.read_csv(predict_csv) if predict_csv else None
    except Exception:
        new_X = None

    out_dir = Path(__file__).resolve().parents[2] / 'outputs' / 'linear'
    model_info, result_df = train_linear_model(df, x_cols, y_col, out_dir, new_X=new_X)

    # list plots
    plots_dir = out_dir / 'plots'
    plot_files = [p.name for p in sorted(plots_dir.glob('*.png'))]

    coef_file = sorted(out_dir.glob('linear_coefs_*.csv'))[-1].name if list(out_dir.glob('linear_coefs_*.csv')) else None
    pred_file = model_info.get('predictions_file')
    pred_rel = Path(pred_file).name if pred_file else None

    return render_template_string(HTML_RESULT, mse=model_info['mse'], coef_rel=coef_file, plots=plot_files, preds=pred_file, pred_rel=pred_rel)


@app.route('/plots/<path:filename>')
def plots(filename):
    out_dir = Path(__file__).resolve().parents[2] / 'outputs' / 'linear' / 'plots'
    return send_from_directory(out_dir, filename)


@app.route('/outputs/<path:filename>')
def outputs(filename):
    out_dir = Path(__file__).resolve().parents[2] / 'outputs' / 'linear'
    return send_from_directory(out_dir, filename)


if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5001, debug=True)
