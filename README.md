# EndoPredict & CrediRisk AI

**Machine Learning Internship Evaluation (CodeAlpha)**  
Supervised binary classification pipelines in Healthcare (**EndoPredict**) and Finance (**CrediRisk AI**) built with Python, scikit-learn, Pandas, Joblib, and Flask.

## Project Structure

```text
EndoPredict_CrediRisk_AI/
├── app.py                     # Flask web application & JSON prediction API
├── requirements.txt           # Python dependencies
├── data/                      # Local training inputs; intentionally not committed
│   ├── diabetes_prediction_dataset.csv   # 100,000 patient records
│   └── german_credit_data.csv            # 1,000 applicant records
├── models/
│   ├── diabetes_pipeline.joblib          # Fitted EndoPredict pipeline
│   ├── credit_pipeline.joblib            # Fitted CrediRisk AI pipeline
│   └── metrics.json                      # Held-out test metrics & feature importances
├── src/
│   └── train_models.py                   # Data prep, stratified 80:20 split, training & eval
├── templates/
│   └── index.html                        # Unified web UI for both models
└── static/
    └── style.css                         # Styling
```

## Setup & Run

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Train & evaluate both models (optional; pre-trained `.joblib` pipelines are already saved in `models/`):
   ```bash
   python src/train_models.py
   ```
   The training CSVs are intentionally excluded from GitHub; provide approved
   copies in `data/` before running the training script.
3. Start the Flask web application:
   ```bash
   python app.py
   ```
   Open `http://127.0.0.1:5000` in your browser.

## Deploy to Render

The repository includes a `render.yaml` Blueprint for deploying this Flask app.

1. Push the project to a GitHub repository. Include `app.py`, `requirements.txt`,
   `templates/`, `static/`, and all files in `models/`. The pre-trained model
   files are loaded at startup, so retraining is not needed for deployment.
2. In Render, choose **New + → Blueprint**, connect the repository, and confirm
   the service settings from `render.yaml`.
3. After the deploy completes, open the service URL. Check `/health` for the
   health-check response and `/` for the web interface.

The production service runs with Gunicorn; `python app.py` is intended only
for local development. Do not commit the local virtual environment or secrets.
