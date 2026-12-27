
# Industrial IoT Energy Analytics and Anomaly Detection

## Project Overview
This project uses Machine Learning to monitor industrial machines, detect abnormal operating conditions, and identify energy wastage.

## Objectives
- Generate industrial IoT sensor data.
- Clean missing and invalid sensor values.
- Perform feature engineering.
- Detect anomalies using Isolation Forest.
- Estimate excess energy consumption and cost loss.
- Provide machine diagnosis through FastAPI.

## Dataset
The synthetic dataset contains 30,240 records covering 7 days of minute-wise data from three machines:
- Chiller-01
- Compressor-02
- Pump-03

## Technologies Used
- Python
- Pandas and NumPy
- Scikit-learn
- Isolation Forest
- Matplotlib and Seaborn
- FastAPI
- Pytest

## Machine Learning
Isolation Forest is used for unsupervised anomaly detection.

### Anomaly Classifications
- NORMAL: Score below 0.50
- WARNING: Score from 0.50 to below 0.75
- CRITICAL: Score 0.75 and above

## Energy Analysis
Electricity tariff: $0.12 per kWh.

The project estimates excess energy consumption and associated cost loss.

## API Endpoints
- GET `/health`
- POST `/api/v1/diagnose`
- POST `/api/v1/batch-audit`

Interactive API documentation is available at `/docs`.

## Testing
Run the automated tests:

```bash
pytest tests/test_api.py -v
