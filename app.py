from __future__ import annotations

import io
import math
from pathlib import Path
import pandas as pd
from pandas.errors import EmptyDataError, ParserError
from flask import Flask, jsonify, render_template, request, send_file

from data_gen import ensure_csv, make_mini_sample, make_sample_data
from model import train_and_score_pytorch

BASE_DIR = Path(__file__).resolve().parent
SAMPLE_CSV = BASE_DIR / "sample_data.csv"
MINI_SAMPLE_CSV = BASE_DIR / "mini_sample.csv"
MAX_UPLOAD_BYTES = 25 * 1024 * 1024

app = Flask(__name__, template_folder="templates", static_folder="static")
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_BYTES


def _ensure_mini_sample() -> Path:
    return ensure_csv(MINI_SAMPLE_CSV, make_mini_sample)


def _ensure_sample_data() -> Path:
    return ensure_csv(SAMPLE_CSV, make_sample_data)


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
    # debug=True is for local use only. Never expose this server publicly.
    app.run(host="127.0.0.1", port=5000, debug=True)