import numpy as np
from sklearn.preprocessing import MinMaxScaler, StandardScaler

def scale_data(df, target_col='Close'):
    """
    Scales the data. Uses StandardScaler for features and MinMaxScaler for the target.
    Returns the scaled features, scaled target, and the scalers.
    """
    feature_cols = [col for col in df.columns if col != target_col]
    
    X = df[feature_cols].values
    y = df[[target_col]].values

    X_scaler = StandardScaler()
    y_scaler = MinMaxScaler(feature_range=(0, 1))

    X_scaled = X_scaler.fit_transform(X)
    y_scaled = y_scaler.fit_transform(y)
    
    return X_scaled, y_scaled, X_scaler, y_scaler, feature_cols

def create_sequences(X_scaled, y_scaled, sequence_length=60):
    """
    Convert scaled data into sliding window sequences for LSTM.
    Returns X_seq (samples, sequence_length, features) and y_seq (samples, 1).
    """
    X_seq, y_seq = [], []
    for i in range(sequence_length, len(X_scaled)):
        X_seq.append(X_scaled[i-sequence_length:i])
        y_seq.append(y_scaled[i])
        
    return np.array(X_seq), np.array(y_seq)
