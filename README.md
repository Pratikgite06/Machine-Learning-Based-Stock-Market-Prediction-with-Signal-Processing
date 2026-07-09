# 📈 Stock Price Prediction Using Digital Signal Processing and Machine Learning

## Overview

This project predicts stock closing prices by combining **Digital Signal Processing (DSP)** techniques with **Machine Learning** algorithms. Historical stock market data is collected from Yahoo Finance, preprocessed using signal filtering and denoising methods, and used to train predictive models.

The system also generates a **5-business-day stock price forecast**, evaluates model performance, and visualizes the prediction results.

---

## Features

- Download historical stock data using Yahoo Finance
- Apply Digital Signal Processing techniques
  - Butterworth Low-Pass Filter
  - Wavelet Denoising
  - Moving Average Smoothing
  - FFT-Based Spectral Analysis
- Feature Engineering
  - Moving Averages (MA7, MA21)
  - Lag Features
  - Daily Returns
  - Residual Features
- Train Machine Learning models
  - Linear Regression
  - Random Forest Regressor
- Evaluate models using multiple performance metrics
- Generate future stock price predictions
- Save trained models for reuse
- Visualize stock trends and predictions

---

## Technologies Used

- Python
- NumPy
- Pandas
- Matplotlib
- SciPy
- PyWavelets
- Scikit-learn
- yfinance
- joblib

---

## Project Structure

```
project/
│
├── dsp.py                 # Main project file
├── models/                # Saved ML models
├── plots/                 # Generated graphs
├── forecast.csv           # Future stock predictions
├── requirements.txt
└── README.md
```

---

## Machine Learning Models

- Linear Regression
- Random Forest Regressor

---

## DSP Techniques Used

- Butterworth Low-Pass Filtering
- Wavelet Denoising
- Moving Average Smoothing
- Fast Fourier Transform (FFT)

---

## Performance Metrics

The models are evaluated using:

- Mean Absolute Error (MAE)
- Root Mean Square Error (RMSE)
- Mean Absolute Percentage Error (MAPE)
- Direction Accuracy

---

## Installation

Clone the repository:

```bash
git clone https://github.com/your-username/stock-price-prediction-dsp.git
```

Move into the project folder:

```bash
cd stock-price-prediction-dsp
```

Install dependencies:

```bash
pip install -r requirements.txt
```

---

## Usage

Run the main Python file:

```bash
python dsp.py
```

The program will:

1. Download historical stock data
2. Apply DSP preprocessing
3. Generate features
4. Train ML models
5. Evaluate model performance
6. Generate stock price plots
7. Predict the next 5 business days
8. Save trained models

---

## Sample Workflow

```
Yahoo Finance Data
          │
          ▼
 Data Preprocessing
          │
          ▼
 DSP Filtering & Denoising
          │
          ▼
 Feature Engineering
          │
          ▼
 Machine Learning Models
          │
          ▼
 Performance Evaluation
          │
          ▼
 Future Stock Price Prediction
```

---

## Future Improvements

- Support multiple stock symbols
- Integrate LSTM and GRU deep learning models
- Real-time stock prediction dashboard
- Hyperparameter optimization
- Interactive web application using Streamlit
- Portfolio recommendation system

---

## Applications

- Financial Forecasting
- Stock Market Analysis
- Algorithmic Trading
- Investment Decision Support
- Time Series Prediction
- Data Analytics

---

## Author

**Pratik Gite**

Bachelor of Engineering (Artificial Intelligence & Data Science)

---

## License

This project is developed for educational and research purposes.
