<<<<<<< HEAD
from __future__ import annotations

import io
import math
from pathlib import Path
=======
import io
import math
from pathlib import Path
import numpy as np
>>>>>>> c0a1cd8469ec55253118c2ed17d3901bcbef0cc0
import pandas as pd
from pandas.errors import EmptyDataError, ParserError
from flask import Flask, jsonify, render_template, request, send_file

<<<<<<< HEAD
from data_gen import ensure_csv, make_mini_sample, make_sample_data
=======
>>>>>>> c0a1cd8469ec55253118c2ed17d3901bcbef0cc0
from model import train_and_score_pytorch

BASE_DIR = Path(__file__).resolve().parent
SAMPLE_CSV = BASE_DIR / "sample_data.csv"
MINI_SAMPLE_CSV = BASE_DIR / "mini_sample.csv"
MAX_UPLOAD_BYTES = 25 * 1024 * 1024

app = Flask(__name__, template_folder="templates", static_folder="static")
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_BYTES


def _ensure_mini_sample() -> Path:
<<<<<<< HEAD
    return ensure_csv(MINI_SAMPLE_CSV, make_mini_sample)


def _ensure_sample_data() -> Path:
    return ensure_csv(SAMPLE_CSV, make_sample_data)
=======
    if not MINI_SAMPLE_CSV.exists() or MINI_SAMPLE_CSV.stat().st_size == 0:
        rng = np.random.default_rng(101)
        n_mini = 48
        t_m = np.arange(n_mini, dtype=float)
        drv = np.sin(2 * np.pi * t_m / 12.0)
        df = pd.DataFrame({
            "cpu_pct": np.round(45.0 + 12.0 * drv + rng.normal(0, 0.8, n_mini), 2),
            "mem_pct": np.round(58.0 + 10.0 * drv + rng.normal(0, 0.8, n_mini), 2),
            "net_mbps": np.round(100.0 + 28.0 * drv + rng.normal(0, 1.5, n_mini), 2),
            "disk_ms": np.round(10.0 + 2.2 * drv + rng.normal(0, 0.2, n_mini), 2),
            "temp_c": np.round(54.0 + 4.0 * drv + rng.normal(0, 0.3, n_mini), 2),
        })
        lbl = np.zeros(n_mini, dtype=int)
        df.loc[28:35, "net_mbps"] = np.round(100.0 - 28.0 * drv[28:36] + rng.normal(0, 1.5, 8), 2)
        df.loc[28:35, "disk_ms"] = np.round(10.0 - 2.2 * drv[28:36] + rng.normal(0, 0.2, 8), 2)
        lbl[28:36] = 1
        df["label"] = lbl
        df.to_csv(MINI_SAMPLE_CSV, index=False)
    return MINI_SAMPLE_CSV


def _ensure_sample_data() -> Path:
    if not SAMPLE_CSV.exists() or SAMPLE_CSV.stat().st_size == 0:
        rng = np.random.default_rng(42)
        n_rows = 320
        t = np.arange(n_rows, dtype=float)
        driver = np.sin(2 * np.pi * t / 24.0) + 0.35 * np.cos(2 * np.pi * t / 60.0)
        df = pd.DataFrame({
            "cpu_pct": np.round(45.0 + 14.0 * driver + rng.normal(0, 0.9, n_rows), 2),
            "mem_pct": np.round(58.0 + 11.0 * driver + rng.normal(0, 0.9, n_rows), 2),
            "net_mbps": np.round(110.0 + 32.0 * driver + rng.normal(0, 1.8, n_rows), 2),
            "disk_ms": np.round(9.5 + 2.4 * driver + rng.normal(0, 0.25, n_rows), 2),
            "temp_c": np.round(55.0 + 4.5 * driver + rng.normal(0, 0.35, n_rows), 2),
        })
        labels = np.zeros(n_rows, dtype=int)
        df.loc[150:165, "net_mbps"] = np.round(110.0 - 32.0 * driver[150:166] + rng.normal(0, 1.8, 16), 2)
        df.loc[150:165, "disk_ms"] = np.round(9.5 - 2.4 * driver[150:166] + rng.normal(0, 0.25, 16), 2)
        labels[150:166] = 1

        df.loc[250:265, "cpu_pct"] = np.round(45.0 - 14.0 * driver[250:266] + rng.normal(0, 0.9, 16), 2)
        df.loc[250:265, "mem_pct"] = np.round(58.0 - 11.0 * driver[250:266] + rng.normal(0, 0.9, 16), 2)
        labels[250:266] = 1
        df["label"] = labels
        df.to_csv(SAMPLE_CSV, index=False)
    return SAMPLE_CSV
>>>>>>> c0a1cd8469ec55253118c2ed17d3901bcbef0cc0


def _read_csv_safely(csv_path: Path) -> pd.DataFrame:
    if not csv_path.exists() or csv_path.stat().st_size == 0:
        raise ValueError(f"CSV file '{csv_path.name}' is missing or empty.")
    try:
        df = pd.read_csv(csv_path)
    except EmptyDataError as exc:
        raise ValueError(f"No columns to parse from '{csv_path.name}'.") from exc
    except ParserError as exc:
        raise ValueError(f"Could not parse '{csv_path.name}'.") from exc
    if df.empty or len(df.columns) == 0:
        raise ValueError(f"'{csv_path.name}' has no rows or columns.")
    return df


def _resolve_preset_csv(preset: str | None) -> Path:
    p = (preset or "").strip().lower()
    if p == "mini":
        return _ensure_mini_sample()
    return _ensure_sample_data()


def _parse_int_param(raw_val, default: int, min_val: int, max_val: int, name: str) -> int:
    if raw_val is None or str(raw_val).strip() == "":
        return default
    try:
        val = int(float(raw_val))
    except (ValueError, TypeError) as exc:
        raise ValueError(f"Invalid integer for '{name}'.") from exc
    return max(min_val, min(max_val, val))


def _parse_float_param(raw_val, default: float, min_val: float, max_val: float, name: str) -> float:
    if raw_val is None or str(raw_val).strip() == "":
        return default
    try:
        val = float(raw_val)
    except (ValueError, TypeError) as exc:
        raise ValueError(f"Invalid number for '{name}'.") from exc
    if not math.isfinite(val):
        raise ValueError(f"Parameter '{name}' must be a finite number.")
    return max(min_val, min(max_val, val))


def _load_dataframe_from_upload(uploaded_file) -> pd.DataFrame:
    filename = (uploaded_file.filename or "").strip()
    if filename and not filename.lower().endswith(".csv"):
        raise ValueError("Please upload a valid .csv file.")
    raw_bytes = uploaded_file.read()
    if not raw_bytes:
        raise ValueError("Uploaded CSV file is empty.")
    try:
        return pd.read_csv(io.BytesIO(raw_bytes))
    except EmptyDataError as exc:
        raise ValueError("Uploaded CSV has no columns or rows.") from exc
    except ParserError as exc:
        raise ValueError("Could not parse CSV file. Check delimiter and formatting.") from exc


@app.get("/")
def overview_page():
    return render_template("overview.html")


@app.get("/train")
def train_page():
    return render_template("train.html")


@app.get("/data")
def data_page():
    error_msg = None
    columns = []
    rows = []
    try:
        csv_path = _ensure_mini_sample()
        df = _read_csv_safely(csv_path)
        columns = list(df.columns)
        rows = df.to_dict(orient="records")
    except Exception as exc:
        error_msg = str(exc)
    return render_template(
        "data.html",
        columns=columns,
        rows=rows,
        error_msg=error_msg,
    )


@app.get("/data/mini-sample.csv")
def download_mini_sample():
    csv_path = _ensure_mini_sample()
    return send_file(csv_path, as_attachment=True, download_name="mini_sample.csv")


@app.get("/health")
def health():
    return jsonify({
        "status": "ok",
        "sample_available": SAMPLE_CSV.exists() and SAMPLE_CSV.stat().st_size > 0,
        "mini_sample_available": MINI_SAMPLE_CSV.exists() and MINI_SAMPLE_CSV.stat().st_size > 0,
    })


@app.get("/api/sample")
def sample():
    try:
        csv_path = _resolve_preset_csv(request.args.get("preset"))
        df = _read_csv_safely(csv_path)
        return jsonify(train_and_score_pytorch(df))
    except Exception as exc:
        return jsonify({"error": str(exc)}), 400


@app.post("/api/train-score")
def train_score():
    try:
        window_size = _parse_int_param(request.form.get("window_size"), 6, 3, 64, "window_size")
        stride = _parse_int_param(request.form.get("stride"), 1, 1, 32, "stride")
        epochs = _parse_int_param(request.form.get("epochs"), 18, 3, 100, "epochs")
        healthy_frac = _parse_float_param(request.form.get("healthy_frac"), 0.55, 0.2, 0.9, "healthy_frac")
        alpha_structure = _parse_float_param(request.form.get("alpha_structure"), 0.75, 0.0, 1.0, "alpha_structure")
        preset = request.form.get("preset", "mini")

        if "file" in request.files and request.files["file"].filename:
            df = _load_dataframe_from_upload(request.files["file"])
        else:
            csv_path = _resolve_preset_csv(preset)
            df = _read_csv_safely(csv_path)

        result = train_and_score_pytorch(
            df=df,
            window_size=window_size,
            stride=stride,
            healthy_frac=healthy_frac,
            alpha_structure=alpha_structure,
            epochs=epochs,
        )
        return jsonify(result)
    except Exception as exc:
        return jsonify({"error": str(exc)}), 400


if __name__ == "__main__":
<<<<<<< HEAD
    # debug=True is for local use only. Never expose this server publicly.
=======
>>>>>>> c0a1cd8469ec55253118c2ed17d3901bcbef0cc0
    app.run(host="127.0.0.1", port=5000, debug=True)