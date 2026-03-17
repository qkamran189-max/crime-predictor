
from flask import Flask, render_template, request, redirect, url_for, flash
import os
import pandas as pd
from pathlib import Path
from joblib import dump, load
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report
from sklearn.ensemble import RandomForestClassifier

BASE_DIR = Path(__file__).parent
DATA_PATH = BASE_DIR / 'data' / 'chicago_crimes_sample.csv'
MODEL_DIR = BASE_DIR / 'models'
MODEL_DIR.mkdir(exist_ok=True)

app = Flask(__name__)
app.secret_key = os.environ.get('SECRET_KEY', 'dev-secret')

TARGET_TO_FILENAME = {
    'Crime Type': MODEL_DIR / 'model_crime_type.joblib',
    'Area': MODEL_DIR / 'model_area.joblib',
    'Arrest Status': MODEL_DIR / 'model_arrest.joblib',
}

FEATURES = ['Date & Time', 'Location', 'Area']


def _ensure_data():
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found at {DATA_PATH}. Upload one on the home page.")


def load_data():
    _ensure_data()
    df = pd.read_csv(DATA_PATH)
    df = df.dropna(subset=['Crime Type', 'Date & Time', 'Area'])
    df.columns = [c.strip() for c in df.columns]
    return df


def build_pipeline(target_col: str):
    def add_time_features(df: pd.DataFrame):
        out = df.copy()
        dt = pd.to_datetime(out['Date & Time'], errors='coerce')
        out['hour'] = dt.dt.hour
        out['dow'] = dt.dt.dayofweek
        out['month'] = dt.dt.month
        out = out.drop(columns=['Date & Time'])
        return out

    class TimeFeaturesTransformer:
        def fit(self, X, y=None):
            return self
        def transform(self, X):
            return add_time_features(X)

    preprocessor = ColumnTransformer([
        ('cat', OneHotEncoder(handle_unknown='ignore'), ['Location', 'Area']),
        ('passthrough', 'passthrough', ['hour', 'dow', 'month'])
    ])

    model = RandomForestClassifier(n_estimators=200, random_state=42)

    pipeline = Pipeline(steps=[('time', TimeFeaturesTransformer()), ('prep', preprocessor), ('clf', model)])
    return pipeline


def train_model(target_col: str):
    df = load_data()
    y = df[target_col].astype(str)
    X = df[FEATURES].copy()
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    pipe = build_pipeline(target_col)
    pipe.fit(X_train, y_train)
    y_pred = pipe.predict(X_test)
    report = classification_report(y_test, y_pred)
    dump(pipe, TARGET_TO_FILENAME[target_col])
    return report


def predict_target(target_col: str, dt: str, area: str, location: str=''):
    model_path = TARGET_TO_FILENAME[target_col]
    if not model_path.exists():
        raise FileNotFoundError(f"Model for {target_col} not found. Train it first.")
    pipe = load(model_path)
    df = pd.DataFrame([{
        'Date & Time': dt,
        'Area': area,
        'Location': location or 'Unknown'
    }])
    pred = pipe.predict(df)[0]
    proba = None
    if hasattr(pipe.named_steps['clf'], 'predict_proba'):
        proba_vals = pipe.predict_proba(df)[0]
        classes = list(pipe.named_steps['clf'].classes_)
        proba = {cls: round(float(p), 4) for cls, p in sorted(zip(classes, proba_vals), key=lambda x: -x[1])[:5]}
    return pred, proba


@app.route('/')
def index():
    return render_template('index.html')

@app.route('/data')
def view_data():
    try:
        df = load_data()
        rows = df.head(50).to_dict(orient='records')
        return render_template('view_data.html', columns=list(df.columns), rows=rows)
    except Exception as e:
        flash(str(e))
        return redirect(url_for('index'))

@app.route('/upload', methods=['POST'])
def upload_data():
    f = request.files.get('file')
    if not f:
        flash('No file received')
        return redirect(url_for('index'))
    dest = DATA_PATH
    dest.parent.mkdir(exist_ok=True)
    f.save(dest)
    flash('Dataset uploaded successfully. You can now train models.')
    return redirect(url_for('index'))

@app.route('/train', methods=['GET', 'POST'])
def train():
    report = None
    if request.method == 'POST':
        target = request.form.get('target', 'Crime Type')
        try:
            report = train_model(target)
            flash(f'Model trained for target: {target}')
        except Exception as e:
            report = str(e)
            flash('Training failed')
    return render_template('train.html', report=report)

@app.route('/predict', methods=['GET', 'POST'])
def predict():
    result = None
    if request.method == 'POST':
        target = request.form.get('target', 'Crime Type')
        dt = request.form.get('dt')
        area = request.form.get('area')
        location = request.form.get('location', '')
        try:
            pred, proba = predict_target(target, dt, area, location)
            result = {'prediction': pred, 'proba': proba}
        except Exception as e:
            flash(str(e))
    return render_template('predict.html', result=result)

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)
