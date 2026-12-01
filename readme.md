# Mini-MADGA (PyTorch Neural)

A small, local web app that catches **hidden sensor anomalies**: moments when
individual sensor values look normal, but the sensors stop moving *together*.

> **What this is (and isn't).** Mini-MADGA is a simplified demo *inspired by*
> the paper **"Interdependency Matters: Graph Alignment for Multivariate Time
> Series Anomaly Detection" (MADGA, IEEE ICDM 2024)**. It keeps the paper's core
> idea (anomalies show up as shifts in the channel-interdependency graph) but
> **does not implement the paper's optimal-transport graph alignment**.
> See [Relation to the MADGA paper](#relation-to-the-madga-paper).

## Why use it?

Normal alarms check each sensor alone (*"Is CPU > 90%?"*). They miss problems like:

- **Normal:** network traffic goes **up** -> disk activity goes **up**.
- **Anomaly:** network traffic goes **up** -> disk activity goes **down**.

Mini-MADGA learns how sensors cooperate during healthy periods and flags windows
where those relationships break.

## How it works

```
 [ Sensor CSV ]
       |  normalize (mean/std of the healthy part) + cut into sliding windows
       v
 [ Windows ]
       |  CompactGraphSyncNet (PyTorch)
       |   1. Conv1d + linear: one embedding per sensor
       |   2. Sensor graph A_t (N x N) = sigmoid(scale * cosine similarity)
       |   3. One message-passing step, then decode / reconstruct the window
       v
 Value shift  = reconstruction error
 Graph shift  = RMS of |A_t - A_base|   (A_base = mean graph of healthy windows)
       |
       v  score = (1 - alpha) * minmax(value) + alpha * minmax(graph)
 [ score >= Q3 + 1.5 * IQR ?]  -> anomaly / normal
```

Training is tiny (about 18 full-batch steps on the first ~55% of windows) and
runs on CPU in well under a second.

## Requirements

- **Python 3.9+** (3.10+ recommended)
- Packages in `requirements.txt` (Flask, NumPy, pandas, PyTorch). scikit-learn is **not** needed.

## Quick start

```bash
git clone https://github.com/dyson-025/mini_madga.git
cd mini_madga
python -m venv .venv
# Windows:      .venv\Scripts\Activate.ps1
# macOS/Linux:  source .venv/bin/activate
pip install -r requirements.txt
python app.py
```

Open **http://127.0.0.1:5000**.

## Project files

```
mini_madga/
├── app.py             # Flask server and API routes (start here)
├── model.py           # PyTorch model, windowing, scoring, IQR threshold, AUC
├── data_gen.py        # Generates the synthetic sample CSVs (no PyTorch needed)
├── mini_sample.csv    # 48 rows, 1 anomaly (rows 32-39)
├── sample_data.csv    # 320 rows, 2 anomalies (rows 210-225 and 270-285)
├── requirements.txt
├── static/style.css
└── templates/
    ├── base.html      # Top bar and 3-tab navigation
    ├── overview.html  # Tab 1: pipeline summary
    ├── train.html     # Tab 2: controls, score timeline, graph inspector
    └── data.html      # Tab 3: sample table and timeline preview
```

If a sample CSV is missing or empty, `app.py` regenerates it with `data_gen.py`.

## The 3 tabs

1. **Project Overview (`/`)**: short visual summary.
2. **Train & Score (`/train`)**: pick a dataset, tune sliders, view the score
   timeline, and click a point to inspect its sensor graph `A_t` and shift matrix `|A_t - A_base|`.
3. **Mini Sample Data (`/data`)**: browse the 48-row table, download the CSV, run a quick preview.

## Using your own CSV

- At least **2 numeric sensor columns** (text/timestamp columns are ignored).
- Keep the **first ~55% of rows healthy** (or change the *Healthy Baseline Split* slider).
  The model learns "normal" from that part, so anomalies there corrupt the baseline.
- Optional `label` column (`0` normal, `1` anomaly): shows ground truth and **AUC-ROC**.
  A window counts as anomalous if any row in it is labelled anomalous.
- AUC-ROC is shown as a **percentage** (50 = random guessing, 100 = perfect), like the paper's Table II.

## Relation to the MADGA paper

| Part | MADGA paper | Mini-MADGA |
|---|---|---|
| Graph per window | Self-attention (learned W_Q, W_K, softmax) | Cosine similarity of Conv1d embeddings + sigmoid |
| Temporal encoder | LSTM + graph convolution | Conv1d + linear + one message-passing step |
| Node alignment | Wasserstein distance (Sinkhorn) | **Not implemented** |
| Edge alignment | Gromov-Wasserstein distance | **Not implemented** (replaced by `|A_t - A_base|`) |
| Density model | Normalizing flow (log-likelihood) | **Not implemented** (reconstruction error instead) |
| Compared against | Other graphs in the same batch | One fixed average healthy graph |
| Score | `D_GA - mean log-likelihood` | Min-max blend of value shift and graph shift |
| Threshold | `Q3 + 1.5*IQR` of training scores | `Q3 + 1.5*IQR` of all window scores |
| Data | Real datasets (SWaT, WADI, PSM, MSL, SMD), 60/40 split | Synthetic demo CSVs |

Because sensor *i* is always sensor *i*, there is no node matching to optimise
here, so "graph shift" is a simple proxy for graph alignment, not graph alignment itself.
Results are **not comparable** to the paper's numbers.

## Known limitations

- Scores are min-max scaled per run, so the top-scoring window always reaches 1.0
  and the IQR rule usually flags a few windows even on perfectly healthy data.
  Scores rank windows relative to each other; they are not absolute.
- The threshold and AUC use all windows, including the ones used for training.
- `app.py` runs with `debug=True` for local use. Do not expose it publicly.

## Reference

Y. Wang et al., "Interdependency Matters: Graph Alignment for Multivariate Time
Series Anomaly Detection," IEEE ICDM 2024. Official code: https://github.com/wyy-code/MADGA
