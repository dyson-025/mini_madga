# Mini-MADGA (PyTorch Neural)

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