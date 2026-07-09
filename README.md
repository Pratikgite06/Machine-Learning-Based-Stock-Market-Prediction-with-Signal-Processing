# Stock Price Prediction Using Digital Signal Processing and Machine Learning

## About

This project predicts stock closing prices using historical stock market data. It uses some Digital Signal Processing (DSP) techniques to clean the data before training Machine Learning models for prediction.

The project downloads stock data from Yahoo Finance, processes it, trains the models, and predicts the next 5 business days of stock prices.

## Features

- Download stock data using Yahoo Finance
- Apply Butterworth filter and Wavelet denoising
- Create moving average and lag features
- Train Linear Regression and Random Forest models
- Compare model performance
- Predict future stock prices
- Save prediction results and graphs

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- SciPy
- PyWavelets
- Scikit-learn
- yfinance
- joblib

## How to Run

1. Install the required libraries.

```bash
pip install -r requirements.txt
```

2. Run the project.

```bash
python dsp.py
```

## Output

The project will:

- Download stock market data
- Process the data using DSP techniques
- Train the Machine Learning models
- Display evaluation results
- Predict the next 5 business days
- Save graphs and trained models

## Project Files

```
dsp.py          # Main program
models/         # Saved models
plots/          # Output graphs
forecast.csv    # Future predictions
```

## Future Improvements

- Add more Machine Learning models
- Support multiple stocks
- Build a web interface
- Improve prediction accuracy

## Author

Pratik Gite- Save trained models for reuse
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
