import yfinance as yf
import pandas as pd
from newsapi import NewsApiClient
from datetime import datetime, timedelta

def fetch_stock_data(ticker, period='5y'):
    """
    Fetch historical stock data using yfinance.
    """
    try:
        stock = yf.Ticker(ticker)
        df = stock.history(period=period)
        if df.empty:
            raise ValueError(f"No data found for ticker {ticker}")
        
        # Reset index to make Date a column, if needed, or keep it as DatetimeIndex
        df.index = pd.to_datetime(df.index).tz_localize(None) # Remove timezone for simplicity
        
        return df[['Open', 'High', 'Low', 'Close', 'Volume']]
    except Exception as e:
        print(f"Error fetching stock data for {ticker}: {e}")
        return pd.DataFrame()

def fetch_news_data(query, api_key, days_back=7):
    """
    Fetch financial news related to the query using NewsAPI.
    """
    if not api_key:
        return []

    try:
        newsapi = NewsApiClient(api_key=api_key)
        
        from_date = (datetime.now() - timedelta(days=days_back)).strftime('%Y-%m-%d')
        to_date = datetime.now().strftime('%Y-%m-%d')
        
        all_articles = newsapi.get_everything(
            q=query,
            sources='bloomberg,business-insider,financial-post,fortune,the-wall-street-journal,reuters,cnbc',
            from_param=from_date,
            to=to_date,
            language='en',
            sort_by='relevancy',
            page_size=20
        )
        
        # If we got no articles from specific sources, relax the sources
        if all_articles['totalResults'] == 0:
            all_articles = newsapi.get_everything(
                q=query,
                from_param=from_date,
                to=to_date,
                language='en',
                sort_by='relevancy',
                page_size=20
            )

        articles = all_articles.get('articles', [])
        
        # Clean up data into a list of dictionaries
        news_data = []
        for article in articles:
            news_data.append({
                'title': article.get('title', ''),
                'description': article.get('description', ''),
                'source': article.get('source', {}).get('name', 'Unknown'),
                'publishedAt': article.get('publishedAt', ''),
                'url': article.get('url', '')
            })
            
        return news_data
    except Exception as e:
        print(f"Error fetching news for {query}: {e}")
        return []
