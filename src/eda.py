"""
Exploratory Data Analysis Module
Provides functions for data visualization and analysis

Author: Muskan Sharma
"""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud
from nltk.corpus import stopwords
import nltk

# Download stopwords if needed
try:
    nltk.download('stopwords', quiet=True)
except:
    pass


def plot_label_distribution(data, label_column='sentiment_label', save_path=None):
    """
    Plot label distribution histogram
    
    Args:
        data: DataFrame with labels
        label_column (str): Name of label column
        save_path (str): Path to save the plot
    """
    plt.figure(figsize=(8, 6))
    plt.hist(data[label_column], bins=[0, 0.5, 1], align='mid')
    plt.xlabel('Label')
    plt.ylabel('Frequency')
    plt.xticks([0, 0.5, 1], ['Negative (0)', '', 'Positive (1)'])
    plt.title('Distribution of Sentiment Labels')
    plt.grid(axis='y', alpha=0.3)
    
    if save_path:
        plt.savefig(save_path)
    else:
        plt.show()
    
    plt.close()


def plot_label_pie(data, label_column='sentiment_label', save_path=None):
    """
    Plot label distribution as pie chart
    
    Args:
        data: DataFrame with labels
        label_column (str): Name of label column
        save_path (str): Path to save the plot
    """
    label_counts = data[label_column].value_counts()
    colors = ['tab:red', 'tab:green']
    labels = ['Negative', 'Positive']
    explode = [0.05, 0]
    
    plt.figure(figsize=(8, 6))
    plt.pie(label_counts, colors=colors, labels=labels, explode=explode, 
            autopct='%1.1f%%', startangle=90)
    plt.title('Distribution of Sentiment Labels')
    plt.axis('equal')
    
    if save_path:
        plt.savefig(save_path)
    else:
        plt.show()
    
    plt.close()


def get_top_words(data, text_column='reason', n=10, remove_stopwords=True):
    """
    Get top N most frequent words
    
    Args:
        data: DataFrame with text
        text_column (str): Name of text column
        n (int): Number of top words to return
        remove_stopwords (bool): Whether to remove stopwords
        
    Returns:
        pd.Series: Series with word frequencies
    """
    # Concatenate all text
    all_words = ' '.join(data[text_column].astype(str)).split()
    
    if remove_stopwords:
        stop_words = set(stopwords.words('english'))
        all_words_clean = [word for word in all_words if word.lower() not in stop_words]
    else:
        all_words_clean = all_words
    
    # Count frequencies
    word_freq = pd.Series(all_words_clean).value_counts().sort_values(ascending=False)
    
    return word_freq.head(n)


def plot_top_words(data, text_column='reason', n=10, save_path=None):
    """
    Plot top N words as bar chart
    
    Args:
        data: DataFrame with text
        text_column (str): Name of text column
        n (int): Number of top words to plot
        save_path (str): Path to save the plot
    """
    word_freq = get_top_words(data, text_column=text_column, n=n)
    
    plt.figure(figsize=(10, 6))
    sns.barplot(x=word_freq.index, y=word_freq.values, palette='viridis')
    plt.title(f'Top {n} Most Frequent Words')
    plt.xlabel('Word')
    plt.ylabel('Frequency')
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path)
    else:
        plt.show()
    
    plt.close()


def plot_wordcloud(data, text_column='reason', save_path=None):
    """
    Generate and plot word cloud
    
    Args:
        data: DataFrame with text
        text_column (str): Name of text column
        save_path (str): Path to save the plot
    """
    word_freq = get_top_words(data, text_column=text_column, n=200)
    
    wordcloud = WordCloud(
        width=800, 
        height=400, 
        background_color='white',
        max_words=200
    ).generate_from_frequencies(word_freq)
    
    plt.figure(figsize=(12, 6))
    plt.imshow(wordcloud, interpolation='bilinear')
    plt.axis('off')
    plt.title('Word Cloud of Customer Feedback')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path)
    else:
        plt.show()
    
    plt.close()


def plot_sentiment_scores(data, score_column='sentiment_score', save_path=None):
    """
    Plot histogram of sentiment scores
    
    Args:
        data: DataFrame with sentiment scores
        score_column (str): Name of sentiment score column
        save_path (str): Path to save the plot
    """
    plt.figure(figsize=(10, 6))
    plt.hist(data[score_column], bins=20, edgecolor='black', alpha=0.7)
    plt.xlabel('Sentiment Score')
    plt.ylabel('Frequency')
    plt.title('Distribution of Sentiment Scores')
    plt.axvline(x=0, color='r', linestyle='--', label='Neutral Threshold')
    plt.legend()
    plt.grid(axis='y', alpha=0.3)
    
    if save_path:
        plt.savefig(save_path)
    else:
        plt.show()
    
    plt.close()

