# NetSentry

NetSentry is a Streamlit web application for analyzing IoT network traffic and detecting potential network anomalies using machine learning. It was developed as a university project for the Machine Learning Deployment and AutoML course.

The project demonstrates the complete workflow of building, containerizing, testing, and deploying an ML application to the cloud.

## Try NetSentry

1. Download the [sample network traffic dataset](samples/sample_dataset.csv).
2. Open the [NetSentry application](https://ca-netsentry-suml.redsky-87c95c81.polandcentral.azurecontainerapps.io/).
3. Navigate to **Traffic Analysis** and upload `sample_dataset.csv`.
4. Explore the traffic class distribution and dataset quality statistics.
5. Select **Logistic Regression**, **Random Forest**, **Isolation Forest**, or **AutoML Selected**.
6. Click **Run Detection** to analyze the uploaded traffic.
7. Review the predictions, confusion matrix, and evaluation metrics.
8. Open **Monitoring** to inspect the analysis history for the current session.

The sample contains 25,000 records representing normal traffic and four attack classes from CICIoT2023. It includes ground-truth labels for demonstration and is not an independent evaluation dataset.

## Features

- Upload and inspect network traffic CSV files.
- Examine dataset quality, class distribution, and sample records.
- Detect anomalous traffic using trained ML models.
- Compare actual and predicted labels when ground-truth labels are available.
- Inspect confusion matrices, attack recall, and false-positive rates.
- Download detection results as CSV files.
- View model comparisons and session-level detection history.
- Access Azure infrastructure monitoring information.

## Machine Learning Models

| Model option | Approach |
| --- | --- |
| Logistic Regression | Supervised binary classification |
| Random Forest | Supervised ensemble classification |
| Isolation Forest | Anomaly detection trained on normal traffic |
| AutoML Selected | Automatically selected model from the AutoML experiment |

The AutoML pipeline searches hyperparameters for Logistic Regression, Random Forest, and Isolation Forest. Isolation Forest candidates also undergo anomaly-threshold calibration. Candidates are compared using F1-score on a validation selection split, with false-positive rate and baseline preference used to break ties.

The selected pipeline is saved as `best_model.joblib`. In the latest experiment, AutoML selected **Logistic Regression (Baseline, LR-B)**. This selection reflects performance on the validation selection split and does not guarantee the best detection of previously unseen attacks.
