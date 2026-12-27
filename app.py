"""
app.py — Flask backend
Routes:
  GET  /                  → main UI
  POST /upload            → upload CSV, store in SQLite
  GET  /datasets          → list all saved datasets (JSON)
  POST /analyze/<id>      → run model on dataset, return metrics (JSON)
  DELETE /dataset/<id>    → delete a dataset
"""

import os
import io
import csv
import json
from flask import Flask, render_template, request, jsonify
from werkzeug.exceptions import RequestEntityTooLarge
from database import init_db, save_dataset, load_dataset, list_datasets, delete_dataset
from model import run_analysis

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 200 * 1024 * 1024  # 200 MB upload limit

# Initialise DB on startup
init_db()

# ── Error handlers — always return JSON, never HTML ──────────────────────
@app.errorhandler(RequestEntityTooLarge)
def too_large(e):
    return jsonify({"error": "File too large. Maximum allowed size is 200 MB."}), 413

@app.errorhandler(404)
def not_found(e):
    return jsonify({"error": "Endpoint not found."}), 404

@app.errorhandler(500)
def server_error(e):
    return jsonify({"error": f"Server error: {str(e)}"}), 500


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/upload", methods=["POST"])
def upload():
    """
    Accepts a CSV file upload.
    Expects a 'Class' column (0=legit, 1=fraud).
    All other columns are used as features.
    """
    if "file" not in request.files:
        return jsonify({"error": "No file provided."}), 400

    f    = request.files["file"]
    name = f.filename or "dataset"

    if not name.lower().endswith(".csv"):
        return jsonify({"error": "Only CSV files are supported."}), 400

    content = f.read().decode("utf-8", errors="ignore")
    reader  = csv.DictReader(io.StringIO(content))
    rows, labels = [], []

    for line in reader:
        if "Class" not in line:
            return jsonify({"error": "CSV must contain a 'Class' column (0=legit, 1=fraud)."}), 400
        label = int(float(line.pop("Class")))
        # Convert all remaining columns to float
        try:
            row = {k: float(v) for k, v in line.items() if v.strip() != ""}
        except ValueError:
            continue   # skip malformed rows
        rows.append(row)
        labels.append(label)

    if len(rows) == 0:
        return jsonify({"error": "No valid rows found in CSV."}), 400

    dataset_id = save_dataset(name, rows, labels)
    return jsonify({
        "success"   : True,
        "dataset_id": dataset_id,
        "name"      : name,
        "rows"      : len(rows),
        "fraud"     : sum(labels),
        "legit"     : len(labels) - sum(labels),
    })


@app.route("/datasets", methods=["GET"])
def get_datasets():
    return jsonify(list_datasets())


@app.route("/analyze/<int:dataset_id>", methods=["POST"])
def analyze(dataset_id):
    rows, labels = load_dataset(dataset_id)
    if not rows:
        return jsonify({"error": "Dataset not found or empty."}), 404
    result = run_analysis(rows, labels)
    return jsonify(result)


@app.route("/fraud-records/<int:dataset_id>", methods=["GET"])
def fraud_records(dataset_id):
    """Return all fraud rows (label=1) from a dataset for display."""
    import json
    conn = __import__('database').get_connection()
    cur  = conn.cursor()
    cur.execute(
        "SELECT row_data FROM records WHERE dataset_id=? AND label=1 ORDER BY id",
        (dataset_id,)
    )
    rows = [json.loads(r["row_data"]) for r in cur.fetchall()]
    conn.close()
    return jsonify({"fraud_rows": rows, "count": len(rows)})


@app.route("/dataset/<int:dataset_id>", methods=["DELETE"])
def remove_dataset(dataset_id):
    delete_dataset(dataset_id)
    return jsonify({"success": True})


@app.route("/generate", methods=["POST"])
def generate_synthetic():
    """
    Runs the diffusion model and returns a synthetic CSV file for download.
    Accepts JSON body: { "n_samples": 5000, "fraud_ratio": 0.02 }
    """
    import sys, os
    sys.path.insert(0, os.path.dirname(__file__))

    body        = request.get_json(silent=True) or {}
    n_samples   = int(body.get("n_samples",   5000))
    fraud_ratio = float(body.get("fraud_ratio", 0.02))

    # Cap to sane limits
    n_samples   = max(100, min(n_samples, 100_000))
    fraud_ratio = max(0.001, min(fraud_ratio, 0.5))

    try:
        import numpy as np
        import io as _io
        from privacy_diffusion_fraud import (
            generate_mock_fraud_dataset, preprocess,
            train, synthesise, DiffusionSchedule,
            LATENT_DIM, T_STEPS, DEVICE
        )

        # Generate a training set scaled to the requested output size
        train_size = max(10_000, n_samples)
        df_real   = generate_mock_fraud_dataset(n_samples=train_size)
        X_train, y_train, _, _, scaler = preprocess(df_real)

        encoder, decoder, denoiser, schedule, eps = train(X_train, y_train)

        df_synth = synthesise(
            encoder, decoder, denoiser, schedule, scaler,
            n=n_samples, fraud_ratio=fraud_ratio
        )

        # Stream CSV back as a downloadable file
        buf = _io.StringIO()
        df_synth.to_csv(buf, index=False)
        buf.seek(0)

        from flask import Response
        return Response(
            buf.getvalue(),
            mimetype="text/csv",
            headers={
                "Content-Disposition":
                    f"attachment; filename=synthetic_fraud_data_{n_samples}.csv"
            }
        )

    except Exception as e:
        import traceback
        return jsonify({"error": str(e), "trace": traceback.format_exc()}), 500


if __name__ == "__main__":
    app.run(debug=True, port=5000)
