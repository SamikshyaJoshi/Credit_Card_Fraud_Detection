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
```

## Model Architecture & Pipeline
- **Preprocessing (`preprocessor.pkl`):** Median imputation and `StandardScaler` for numeric features (`amt`, `city_pop`, `hour`, `day_of_week`, `month`, `age`, `log_amt`, `is_night`, `distance`), paired with most-frequent imputation and `OneHotEncoder` for categorical features (`category`, `gender`, `state`).
- **Neural Network (`fraud_detection_model.keras`):** Sequential Keras binary classifier (`Dense(128) → BatchNorm → Dropout(0.3) → Dense(64) → BatchNorm → Dropout(0.2) → Dense(32) → Dense(1, sigmoid)`).

## Run Locally
1. Clone the repository:
   ```bash
   git clone [https://github.com/SamikshyaJoshi/Credit_Card_Fraud_Detection.git](https://github.com/SamikshyaJoshi/Credit_Card_Fraud_Detection.git)
   cd Credit_Card_Fraud_Detection
   ```
2. Create and activate a virtual environment:
   ```bash
   python -m venv venv
   # Windows
   .\venv\Scripts\activate
   # macOS/Linux
   source venv/bin/activate
   ```
3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
4. Launch the Streamlit app:
   ```bash
   streamlit run app.py
   ```

## Live Demo

https://creditcardfrauddetection-jrwfunocj2i8n4hckukqht.streamlit.app/
