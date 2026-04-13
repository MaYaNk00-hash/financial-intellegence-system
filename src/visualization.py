import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import streamlit as st

def plot_actual_vs_predicted(dates, actual, predicted, model_name="Model"):
    """
    Plots the actual vs predicted prices using matplotlib.
    """
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.plot(dates, actual, label='Actual Price', color='blue', linewidth=2)
    ax.plot(dates, predicted, label=f'Predicted Price ({model_name})', color='orange', linestyle='--', linewidth=2)
    ax.set_title(f'{model_name} - Actual vs Predicted Prices')
    ax.set_xlabel('Time')
    ax.set_ylabel('Price')
    ax.legend()
    ax.grid(True, alpha=0.3)
    return fig

def plot_technical_indicators(df):
    """
    Plots stock close price along with SMA, EMA, and Bollinger Bands.
    """
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.plot(df.index, df['Close'], label='Close Price', color='black', linewidth=1.5)
    ax.plot(df.index, df['SMA_20'], label='SMA 20', color='blue', alpha=0.7)
    ax.plot(df.index, df['EMA_20'], label='EMA 20', color='red', alpha=0.7)
    
    # Bollinger Bands
    ax.fill_between(df.index, df['BB_Lower'], df['BB_Upper'], color='gray', alpha=0.2, label='Bollinger Bands')
    
    ax.set_title('Technical Indicators')
    ax.set_xlabel('Date')
    ax.set_ylabel('Price')
    ax.legend(loc='upper left')
    ax.grid(True, alpha=0.3)
    return fig

def plot_sentiment_distribution(df_sentiment):
    """
    Plots a pie chart or bar chart of sentiment distributions.
    """
    if df_sentiment.empty:
        return None
        
    counts = df_sentiment['Sentiment'].value_counts()
    
    fig, ax = plt.subplots(figsize=(6, 4))
    sns.barplot(x=counts.index, y=counts.values, ax=ax, palette={'Positive': 'green', 'Neutral': 'gray', 'Negative': 'red'})
    ax.set_title('News Sentiment Distribution')
    ax.set_ylabel('Number of Articles')
    return fig
