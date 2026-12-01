# Mini-MADGA (PyTorch Neural)

<<<<<<< HEAD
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
=======
A fast, lightweight local web app that catches **hidden sensor anomalies** using a small **PyTorch neural network**.

## Why Use Mini-MADGA?

Normal alarms check each sensor one by one (e.g., *"Is CPU > 90%?"*). They miss sneaky problems where **individual numbers look normal, but sensors stop moving together**.

* **Normal:** Network traffic goes **up** $\rightarrow$ Disk activity goes **up**.
* **Anomaly:** Network traffic goes **up** $\rightarrow$ Disk activity goes **down**.

Mini-MADGA learns how sensors cooperate during healthy periods and flags windows when those relationships break.

## How It Works (Visual Flow)

### 1. End-to-End Pipeline

```mermaid
flowchart TD
    subgraph INPUT["1. Input & Preparation"]
        A["Sensor CSV File<br/>(Rows of CPU, Mem, Net, Disk, Temp)"] --> B["Normalize & Slice<br/>(Sliding windows of 6 rows)"]
    end

    subgraph MODEL["2. PyTorch Neural Network (CompactGraphSyncNet)"]
        B --> C["Conv1d Encoder<br/>(Extracts temporal patterns)"]
        C --> D["Dynamic Graph Builder<br/>(Learns N × N sensor relationships A_t)"]
        D --> E["Message Passing & Decoder<br/>(Reconstructs expected sensor values)"]
    end

    subgraph SCORE["3. Scoring & Web Dashboard"]
        E --> F["Value Shift<br/>(Reconstruction error)"]
        D --> G["Graph Shift<br/>(|A_t − A_base| vs. healthy baseline)"]
        F & G --> H["Blended Anomaly Score<br/>(Weighted by α)"]
        H --> I{"Score > IQR Cutoff?<br/>(Q3 + 1.5 × IQR)"}
        I -- "Yes" --> J["🚨 Flag Anomaly +<br/>Inspect Heatmap"]
        I -- "No" --> K["✅ Normal Window"]
    end
```

### 2. Quick ASCII View

```text
  [ Sensor CSV ]
        │
        ▼  (Split into 6-row windows & scale)
  [ Time Windows ]
        │
        ▼  (PyTorch CompactGraphSyncNet)
  ┌─────┴──────────────────────────┐
  │  1. Reconstruct sensor values  │──► Value Shift ──┐
  │  2. Build N×N sensor graph A_t │──► Graph Shift ──┼──► [ Anomaly Score ]
  └────────────────────────────────┘                  │           │
                                                      ▼           ▼
                                             [ Healthy A_base ] [ Score > IQR Cutoff? ]
                                                                  │
                                                       ┌──────────┴──────────┐
                                                       ▼                     ▼
                                                  [ ✅ Normal ]         [ 🚨 Anomaly ]
                                                                             │
                                                                             ▼
                                                                 [ Timeline & Heatmaps ]
```

## Tech Stack

| Tool | Role |
| :--- | :--- |
| **PyTorch** | Trains the compact neural network (`CompactGraphSyncNet`) on CPU in milliseconds. |
| **Flask** | Runs the local web server and connects browser controls to Python. |
| **pandas & NumPy** | Loads `.csv` files, builds time windows, and generates sample data. |
| **scikit-learn** | Scales sensor values (`StandardScaler`) and computes `AUC-ROC`. |
| **HTML / CSS / JS** | Draws interactive `<canvas>` charts and color-coded graph heatmaps. |

## Quick Start (4 Steps)

1. **Open terminal in the project folder:**
   ```bash
   cd mini_madga_pytorch
   ```

2. **Create & activate a virtual environment:**
   ```bash
   python -m venv .venv
   # Windows:
   .venv\Scripts\Activate.ps1
   # macOS / Linux:
   source .venv/bin/activate
   ```

3. **Install dependencies:**
   ```bash
   pip install flask torch pandas numpy scikit-learn
   ```

4. **Run the app:**
   ```bash
   python app.py
   ```
   Open **`http://127.0.0.1:5000`** in your browser.

## Project Files

```text
mini_madga_pytorch/
├── app.py              # Flask server & API routes (start here)
├── model.py            # PyTorch model, windowing & IQR anomaly scorer
├── mini_sample.csv     # 48-row demo dataset (auto-generated)
├── sample_data.csv     # 320-row dataset with 2 anomalies (auto-generated)
├── static/style.css    # Dark-mode styling & heatmap colors
└── templates/
    ├── base.html       # Top bar & 3-tab navigation
    ├── overview.html   # Tab 1: Visual pipeline summary
    ├── train.html      # Tab 2: Controls, score timeline & Graph Inspector
    └── data.html       # Tab 3: Sample CSV table & Timeline Preview
```

## The 3 Tabs at a Glance

1. **Project Overview (`/`)** — Quick 3-step visual summary of the pipeline.
2. **Train & Score (`/train`)** — Pick a dataset, tune sliders, view the **Anomaly Score Timeline**, and click any point to inspect its **Sensor Graph ($A_t$)** and **Shift Matrix ($|A_t - A_{\text{base}}|$)**.
3. **Mini Sample Data (`/data`)** — Browse the 48-row sample table, download the CSV, or run a 1-click **Timeline Preview**.

## Using Your Own CSV

* Include **at least 2 numeric sensor columns** (timestamps/text columns are ignored automatically).
* Keep the **first ~55%** of rows healthy (or adjust the **Healthy Baseline Split** slider).
* *(Optional)* Add a `label` column (`0` = normal, `1` = anomaly) to display red ground-truth highlights and `AUC-ROC`.
>>>>>>> c0a1cd8469ec55253118c2ed17d3901bcbef0cc0
