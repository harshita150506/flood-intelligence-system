FROM python:3.11-slim

WORKDIR /app

COPY backend/requirements.txt ./backend/requirements.txt
RUN pip install --no-cache-dir -r backend/requirements.txt

COPY backend ./backend
COPY frontend ./frontend
COPY models ./models
COPY data/processed/polavaram_final_ml_dataset.csv ./data/processed/polavaram_final_ml_dataset.csv
COPY data/processed/flood_scenarios.csv ./data/processed/flood_scenarios.csv
COPY data/processed/model_predictions.csv ./data/processed/model_predictions.csv

EXPOSE 8000

CMD ["uvicorn", "backend.main:app", "--host", "0.0.0.0", "--port", "8000"]
