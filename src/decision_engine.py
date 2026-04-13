def generate_recommendation(lstm_pred, last_actual_price, avg_sentiment_score):
    """
    Combines DL model price prediction trend and NLP sentiment score.
    Returns: 'BUY', 'SELL', or 'HOLD', along with a reasoning string.
    """
    
    # Calculate predicted price percentage change
    pred_pct_change = ((lstm_pred - last_actual_price) / last_actual_price) * 100
    
    # 1. Price Signal
    if pred_pct_change > 1.5:  # Expecting more than 1.5% increase
        price_signal = 'BUY'
    elif pred_pct_change < -1.5: # Expecting more than 1.5% drop
        price_signal = 'SELL'
    else:
        price_signal = 'HOLD'
        
    # 2. Sentiment Signal
    if avg_sentiment_score >= 0.15:
        sentiment_signal = 'BUY'
    elif avg_sentiment_score <= -0.15:
        sentiment_signal = 'SELL'
    else:
        sentiment_signal = 'HOLD'
        
    # 3. Final Decision Logic
    decision = 'HOLD'
    reason = f"Predicted Change: {pred_pct_change:.2f}%, Sentiment Score: {avg_sentiment_score:.2f}."
    
    # Strong Buy (Both signals agree)
    if price_signal == 'BUY' and sentiment_signal == 'BUY':
        decision = 'STRONG BUY'
        reason += " Both model trend and news sentiment are highly positive."
    
    # Strong Sell (Both signals agree)
    elif price_signal == 'SELL' and sentiment_signal == 'SELL':
        decision = 'STRONG SELL'
        reason += " Both model trend and news sentiment are highly negative."
        
    # Moderate Buy (High predicted increase but neutral sentiment OR neutral price but high sentiment)
    elif (price_signal == 'BUY' and sentiment_signal == 'HOLD') or (price_signal == 'HOLD' and sentiment_signal == 'BUY'):
        decision = 'BUY'
        reason += " Promising indicators from either price trend or sentiment, while the other remains neutral."
        
    # Moderate Sell (High predicted decrease but neutral sentiment OR neutral price but low sentiment)
    elif (price_signal == 'SELL' and sentiment_signal == 'HOLD') or (price_signal == 'HOLD' and sentiment_signal == 'SELL'):
        decision = 'SELL'
        reason += " Concerning indicators from either price trend or sentiment, while the other remains neutral."
        
    # Conflict (Signals oppose each other)
    elif (price_signal == 'BUY' and sentiment_signal == 'SELL') or (price_signal == 'SELL' and sentiment_signal == 'BUY'):
        decision = 'HOLD (CONFLICT)'
        reason += " Price trend and News sentiment are showing conflicting signals. Wait for clearer indications."
        
    else:
        decision = 'HOLD'
        reason += " Neither models nor news indicate a strong move."

    return decision, reason
