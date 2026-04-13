import sys
from src.data_collection import fetch_stock_data, fetch_news_data
from src.feature_engineering import add_technical_indicators
from src.preprocessing import scale_data, create_sequences
from src.models.ml_models import train_evaluate_ml_models
from src.models.dl_models import build_and_train_lstm, evaluate_lstm

def test():
    print("Fetching data...")
    stock_df = fetch_stock_data("AAPL", period='2y')
    print(f"Data rows: {len(stock_df)}")
    
    print("Feature Engineering...")
    df_featured = add_technical_indicators(stock_df)
    
    # ML Preparation
    df_ml = df_featured.copy()
    df_ml['Target'] = df_ml['Close'].shift(-1)
    df_ml.dropna(inplace=True)
    
    split_idx = int(len(df_ml) * 0.8)
    train_df = df_ml.iloc[:split_idx]
    test_df = df_ml.iloc[split_idx:]
    
    features = ['Open', 'High', 'Low', 'Close', 'Volume', 'SMA_20', 'SMA_50', 
                'EMA_20', 'EMA_50', 'RSI', 'MACD', 'MACD_Signal', 'BB_Middle', 
                'BB_Upper', 'BB_Lower', 'Daily_Return']
    X_train_ml, y_train_ml = train_df[features].values, train_df['Target'].values
    X_test_ml, y_test_ml = test_df[features].values, test_df['Target'].values
    
    print("Training ML...")
    trained_ml_models, ml_results = train_evaluate_ml_models(X_train_ml, y_train_ml, X_test_ml, y_test_ml)
    print("ML RMSE:", ml_results['Random Forest']['RMSE'])
    
    print("DL Preparation...")
    X_scaled, y_scaled, X_scaler, y_scaler, feat_cols = scale_data(df_ml[features + ['Target']], target_col='Target')
    
    SEQ_LEN = 60
    import numpy as np
    from src.preprocessing import create_sequences
    X_seq, y_seq = create_sequences(X_scaled, y_scaled, sequence_length=SEQ_LEN)
    
    split_seq_idx = int(len(X_seq) * 0.8)
    X_train_dl, X_test_dl = X_seq[:split_seq_idx], X_seq[split_seq_idx:]
    y_train_dl, y_test_dl = y_seq[:split_seq_idx], y_seq[split_seq_idx:]
    
    print("Training DL...")
    lstm_model = build_and_train_lstm(X_train_dl, y_train_dl, epochs=2, batch_size=32)
    dl_results = evaluate_lstm(lstm_model, X_test_dl, y_test_dl, y_scaler)
    print("DL RMSE:", dl_results['RMSE'])
    
    last_60_days = df_featured[features].tail(SEQ_LEN).values
    last_sequence = X_scaler.transform(last_60_days)
    last_sequence = np.expand_dims(last_sequence, axis=0)
    import torch
    lstm_model.eval()
    with torch.no_grad():
        last_seq_tensor = torch.tensor(last_sequence, dtype=torch.float32)
        lstm_tomorrow_scaled = lstm_model(last_seq_tensor).numpy()
    lstm_tomorrow_pred = y_scaler.inverse_transform(lstm_tomorrow_scaled)[0][0]
    print("Tomorrow prediction:", lstm_tomorrow_pred)

if __name__ == "__main__":
    try:
        test()
        print("SUCCESS")
    except Exception as e:
        import traceback
        traceback.print_exc()
        sys.exit(1)
