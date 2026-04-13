import streamlit as st
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split

# Import modules
from src.data_collection import fetch_stock_data, fetch_news_data
from src.feature_engineering import add_technical_indicators
from src.preprocessing import scale_data, create_sequences
from src.models.ml_models import train_evaluate_ml_models
from src.models.dl_models import build_and_train_lstm, evaluate_lstm
from src.models.nlp_models import analyze_sentiment, get_aggregate_sentiment
from src.decision_engine import generate_recommendation
from src.visualization import plot_actual_vs_predicted, plot_technical_indicators, plot_sentiment_distribution

# Add seaborn warnings ignore if necessary
import warnings
warnings.filterwarnings('ignore')

st.set_page_config(page_title="Financial Intelligence System", layout="wide")

st.title("📈 Financial Intelligence System")
st.markdown("""
This system uses Machine Learning, Deep Learning (LSTM), and NLP to analyze stock data, 
evaluate financial news sentiment, and provide a Buy/Sell/Hold recommendation.
""")

# Sidebar inputs
st.sidebar.header("Configuration")
ticker = st.sidebar.text_input("Stock Ticker", value="AAPL").upper()
news_api_key = st.sidebar.text_input("NewsAPI Key", type="password", help="Get a free key from newsapi.org")
run_analysis = st.sidebar.button("Run Analysis")

if run_analysis:
    if not news_api_key:
        st.warning("Please provide a valid NewsAPI key in the sidebar to process News Sentiment.")
    
    with st.spinner(f"Fetching data for {ticker}..."):
        # 1. Data Collection
        stock_df = fetch_stock_data(ticker, period='2y')
        news_data = fetch_news_data(ticker, news_api_key, days_back=7)
        
    if stock_df.empty:
        st.error("Failed to fetch stock data. Please check the ticker.")
    else:
        # Display Raw Data briefly
        st.subheader("1. Data Overview & Technical Indicators")
        
        # 2. Feature Engineering
        st.write("Adding Technical Indicators (SMA, EMA, RSI, MACD, Bollinger Bands)...")
        df_featured = add_technical_indicators(stock_df)
        
        fig_ti = plot_technical_indicators(df_featured.tail(150))
        st.pyplot(fig_ti)

        st.dataframe(df_featured.tail())
        
        # 3. Preprocessing (Machine Learning preparation)
        st.subheader("2. Model Training & Evaluation")
        
        # Prepare data for ML (predicting 1 day ahead based on today's features)
        # Shift target by -1 so we use today's row to predict tomorrow's close
        df_ml = df_featured.copy()
        df_ml['Target'] = df_ml['Close'].shift(-1)
        df_ml.dropna(inplace=True)
        
        # Split Data (80-20)
        split_idx = int(len(df_ml) * 0.8)
        train_df = df_ml.iloc[:split_idx]
        test_df = df_ml.iloc[split_idx:]
        
        # Features & Target for Traditional ML
        features = ['Open', 'High', 'Low', 'Close', 'Volume', 'SMA_20', 'SMA_50', 
                    'EMA_20', 'EMA_50', 'RSI', 'MACD', 'MACD_Signal', 'BB_Middle', 
                    'BB_Upper', 'BB_Lower', 'Daily_Return']
        X_train_ml, y_train_ml = train_df[features].values, train_df['Target'].values
        X_test_ml, y_test_ml = test_df[features].values, test_df['Target'].values
        
        # Train ML Models
        with st.spinner("Training traditional ML Models (Linear Regression, Random Forest, XGBoost)..."):
            trained_ml_models, ml_results = train_evaluate_ml_models(X_train_ml, y_train_ml, X_test_ml, y_test_ml)
        
        # DL (LSTM) Preparation
        # We use purely historical sequences. Let's use the scaled data builder
        X_scaled, y_scaled, X_scaler, y_scaler, feat_cols = scale_data(df_ml[features + ['Target']], target_col='Target')
        
        SEQ_LEN = 60
        X_seq, y_seq = create_sequences(X_scaled, y_scaled, sequence_length=SEQ_LEN)
        
        # Split Sequences
        split_seq_idx = int(len(X_seq) * 0.8)
        X_train_dl, X_test_dl = X_seq[:split_seq_idx], X_seq[split_seq_idx:]
        y_train_dl, y_test_dl = y_seq[:split_seq_idx], y_seq[split_seq_idx:]
        
        with st.spinner("Training Deep Learning LSTM Model..."):
            lstm_model = build_and_train_lstm(X_train_dl, y_train_dl, epochs=10, batch_size=32)
            dl_results = evaluate_lstm(lstm_model, X_test_dl, y_test_dl, y_scaler)
        
        # Display Results
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Linear Reg. RMSE", f"{ml_results['Linear Regression']['RMSE']:.2f}")
        col2.metric("Random Forest RMSE", f"{ml_results['Random Forest']['RMSE']:.2f}")
        col3.metric("XGBoost RMSE", f"{ml_results['XGBoost']['RMSE']:.2f}")
        col4.metric("LSTM RMSE", f"{dl_results['RMSE']:.2f}")
        
        # Plot LSTM Performance
        st.write("**LSTM Performance on Test Data**")
        # Dates for the test set. Because we dropped first 60 for seq, date index needs aligning.
        test_dates = df_ml.index[SEQ_LEN:][split_seq_idx:]
        fig_dl = plot_actual_vs_predicted(test_dates, y_scaler.inverse_transform(y_test_dl), dl_results['Predictions'], model_name="LSTM")
        st.pyplot(fig_dl)
        
        # Get purely tomorrow's prediction from LSTM
        last_60_days = df_featured[features].tail(SEQ_LEN).values
        last_sequence = X_scaler.transform(last_60_days)
        last_sequence = np.expand_dims(last_sequence, axis=0)
        import torch
        lstm_model.eval()
        with torch.no_grad():
            last_seq_tensor = torch.tensor(last_sequence, dtype=torch.float32)
            lstm_tomorrow_scaled = lstm_model(last_seq_tensor).numpy()
        lstm_tomorrow_pred = y_scaler.inverse_transform(lstm_tomorrow_scaled)[0][0]
        
        last_actual_price = df_featured['Close'].iloc[-1]
        
        # 4. NLP Sentiment Analysis
        st.subheader("3. News Sentiment Analysis")
        avg_score = 0.0
        if news_api_key and news_data:
            with st.spinner("Analyzing Sentiment..."):
                df_sentiment = analyze_sentiment(news_data)
                avg_score, overall_sentiment = get_aggregate_sentiment(df_sentiment)
                
                colA, colB = st.columns([1, 2])
                with colA:
                    st.metric("Avg. Sentiment Score", f"{avg_score:.2f}", overall_sentiment)
                    fig_sent = plot_sentiment_distribution(df_sentiment)
                    st.pyplot(fig_sent)
                with colB:
                    st.write("**Recent News:**")
                    st.dataframe(df_sentiment[['Title', 'Source', 'Sentiment', 'Compound']].head(5))
        else:
            st.info("No NewsAPI data retrieved or key missing.")
            
        # 5. Recommendation Engine
        st.subheader("4. Actionable Recommendation")
        
        decision, reason = generate_recommendation(lstm_tomorrow_pred, last_actual_price, avg_score)
        
        st.markdown(f"### Current Price: ${last_actual_price:.2f}")
        st.markdown(f"### LSTM Predicted Price (Next Day): ${lstm_tomorrow_pred:.2f}")
        
        if 'BUY' in decision:
            st.success(f"**RECOMMENDATION:** {decision}")
        elif 'SELL' in decision:
            st.error(f"**RECOMMENDATION:** {decision}")
        else:
            st.warning(f"**RECOMMENDATION:** {decision}")
            
        st.info(f"**Reasoning:** {reason}")
