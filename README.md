# Financial Intelligence System using Multi-Model Machine Learning, Deep Learning, and NLP

This project is an end-to-end Machine Learning and AI system that predicts stock prices, analyzes financial news sentiment, and provides Buy/Sell/Hold recommendations.

## Features
- **Data Collection**: `yfinance` for historical data and `NewsAPI` for financial news.
- **Preprocessing & Feature Engineering**: Calculates technical indicators (SMA, EMA, RSI, MACD, Volatility) and converts time-series into sliding windows.
- **Traditional ML Models**: Linear Regression, Random Forest, and XGBoost predictors.
- **Deep Learning Model**: A multi-layer LSTM model for sequence prediction built with TensorFlow.
- **NLP Sentiment Analysis**: Classifies news sentiment using NLTK's VADER.
- **Decision Engine**: Combines model trend prediction and news sentiment to generate actionable recommendations.
- **Streamlit App**: An interactive real-time dashboard.

## Setup Instructions

1. **Clone the repository** (if applicable) and navigate to the folder.
2. **Setup a virtual environment** (optional but recommended):
   ```bash
   python -m venv venv
   .\venv\Scripts\activate   # On Windows
   ```
3. **Install Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```
4. **Get a NewsAPI Key**:
   - Go to [NewsAPI](https://newsapi.org/) and register for a free API key.
5. **Run the Application**:
   ```bash
   streamlit run app.py
   ```
   Provide your NewsAPI key when prompted in the Streamlit Sidebar.
