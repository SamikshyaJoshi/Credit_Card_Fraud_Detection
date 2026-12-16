# 💳 Credit Card Fraud Detection

An interactive machine learning web application built with **Streamlit** and **TensorFlow/Keras** that evaluates credit card transactions in real time and predicts whether a transaction is legitimate or potentially fraudulent.

## Features
- **Real-Time Fraud Scoring:** Evaluates transaction amount, merchant category, cardholder demographics, location population, time of day, and distance from home.
- **Automated Feature Engineering:** Computes log-transformed transaction amounts (`log_amt`) and late-night transaction flags (`is_night`) automatically before inference.
- **Threshold-Based Risk Classification:** Uses a calibrated probability threshold stored in `model_config.pkl` to classify transactions into low-risk or high-risk alerts.

## Project Structure
```text
Credit_Card_Fraud_Detection/
├── app.py                        # Streamlit web application
├── fraud_detection_model.keras   # Trained Keras neural network
├── preprocessor.pkl              # Fitted Scikit-Learn ColumnTransformer pipeline
├── model_config.pkl              # Saved decision threshold and feature metadata
├── requirements.txt              # Python dependencies
└── README.md                     # Project documentation
# 💳 Credit Card Fraud Detection

**Live Demo:** [Launch Credit Card Fraud Detection App](https://creditcardfrauddetection-jrwfunocj2i8n4hckukqht.streamlit.app)