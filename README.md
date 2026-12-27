# FraudGuard — Privacy-Aware Synthetic Data Generation for Financial Analytics

A Dockerized Flask web app and PyTorch research pipeline for generating differentially private synthetic credit card fraud datasets using a **class-conditioned Tabular Latent Diffusion Model (TLDM)** trained with **DP-SGD**.

![Results Summary](results_summary.png)

## Quick Start (Docker)

```bash
docker compose up -d --build
```

Open `http://localhost:5000`.

Useful commands:
```bash
docker compose logs -f        # View logs
docker compose down           # Stop container
```

To run the standalone evaluation pipeline inside Docker (regenerates `results_summary.png`):
```bash
docker run --rm -v "$(pwd):/app" rp1-fraudguard python privacy_diffusion_fraud.py
```

## Features

- **Generate Synthetic Data** (`POST /generate`): Trains the class-conditioned TLDM with DP-SGD (`ε ≤ 3.0`, `δ = 1e-5`) and downloads a synthetic CSV matching the Kaggle Credit Card Fraud structure (`Time`, `V1`–`V28`, `Amount`, `Class`).
- **Upload & Manage Datasets** (`POST /upload`, `GET /datasets`, `DELETE /dataset/<id>`): Persists CSVs in SQLite (`fraud_data.db`, excluded from Git and bind-mounted in Docker).
- **Analyze Datasets** (`POST /analyze/<id>`): Trains a class-balanced Random Forest and visualizes Accuracy, F1, ROC-AUC, Precision, Recall, Class Distribution, Confusion Matrix, ROC Curve, and top 15 Feature Importances with Chart.js.
- **Detected Fraud Records** (`GET /fraud-records/<id>`): Searchable table of fraud rows with CSV export.

## Project Structure

- `app.py` — Flask backend API and routes
- `database.py` — SQLite schema and helpers
- `model.py` — Random Forest fraud detector and evaluation metrics
- `privacy_diffusion_fraud.py` — Standalone VAE + class-conditioned DDPM + DP-SGD + TSTR + DCR/MIA audit pipeline
- `templates/` & `static/` — Web UI (`index.html`, `app.js`, `style.css`)
- `Dockerfile`, `docker-compose.yml`, `requirements.txt`, `.dockerignore` — Container setup
- `research_paper_section.md` — Draft methodology and latest results
- `results_summary.png` — Latest 3-panel evaluation summary chart

## Latest Evaluation Results (Mock 50k Dataset, DP-SGD)

| Metric | Value |
|--------|-------|
| TRTR (Real → Real) | Acc `0.9854` · F1 `0.4470` · ROC-AUC `0.9639` |
| TSTR (Synthetic → Real) | Acc `0.9800` · F1 `0.0000` · ROC-AUC `0.4421` |
| Privacy Budget | `ε ≈ 2.4657` (`δ = 1e-5`, target `ε ≤ 3.0`) |
| Median DCR (Synthetic vs Real) | `2.8244` |
| Median DCR (Real vs Real, LOO) | `4.1968` |
| MIA Distance Ratio | `0.6730` (`MODERATE/HIGH`) |

> Note: Under the current `β=1.0` KL weight and `σ=1.1` DP noise, the VAE experiences posterior collapse (~`1.003` loss), limiting minority-class signal in synthetic samples. See [research_paper_section.md](research_paper_section.md) for details and next steps.

## Local Run (without Docker)

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
python app.py
```
