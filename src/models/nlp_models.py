import nltk
from nltk.sentiment.vader import SentimentIntensityAnalyzer
import pandas as pd

# Download VADER lexicon on first run if not present
try:
    nltk.data.find('sentiment/vader_lexicon')
except LookupError:
    nltk.download('vader_lexicon', quiet=True)

def analyze_sentiment(news_data):
    """
    Takes a list of news article dictionaries and analyzes their sentiment using NLTK VADER.
    Returns a dataframe with sentiment scores and a categorical label.
    """
    if not news_data:
        return pd.DataFrame()
        
    analyzer = SentimentIntensityAnalyzer()
    
    analyzed_articles = []
    
    for article in news_data:
        text = str(article.get('title', '')) + " . " + str(article.get('description', ''))
        # Get sentiment scores
        scores = analyzer.polarity_scores(text)
        
        # Categorize
        compound = scores['compound']
        if compound >= 0.05:
            sentiment_label = 'Positive'
        elif compound <= -0.05:
            sentiment_label = 'Negative'
        else:
            sentiment_label = 'Neutral'
            
        analyzed_articles.append({
            'Title': article.get('title'),
            'Source': article.get('source'),
            'PublishedAt': article.get('publishedAt'),
            'Compound': compound,
            'Sentiment': sentiment_label
        })
        
    df_sentiment = pd.DataFrame(analyzed_articles)
    return df_sentiment

def get_aggregate_sentiment(df_sentiment):
    """
    Returns the average compound score and the overall label.
    """
    if df_sentiment.empty:
        return 0.0, 'Neutral'
        
    avg_compound = df_sentiment['Compound'].mean()
    
    if avg_compound >= 0.05:
        overall_label = 'Positive'
    elif avg_compound <= -0.05:
        overall_label = 'Negative'
    else:
        overall_label = 'Neutral'
        
    return avg_compound, overall_label
