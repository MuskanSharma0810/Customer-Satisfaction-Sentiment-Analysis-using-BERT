"""
Data Preprocessing Module
Handles data loading, cleaning, sentiment labeling, negation generation, and oversampling

Author: Muskan Sharma
"""

import pandas as pd
import re
import nltk
from nltk.sentiment.vader import SentimentIntensityAnalyzer
from textblob import TextBlob
from sklearn.model_selection import train_test_split

# Download required NLTK data
try:
    nltk.download('vader_lexicon', quiet=True)
    nltk.download('punkt', quiet=True)
except:
    pass


def load_data(file_path):
    """
    Load data from Excel file
    
    Args:
        file_path (str): Path to the Excel file
        
    Returns:
        pd.DataFrame: Loaded dataframe
    """
    df = pd.read_excel(file_path)
    print(f"Loaded data shape: {df.shape}")
    return df


def clean_text(text):
    """
    Clean text by removing special characters
    
    Args:
        text (str): Input text
        
    Returns:
        str: Cleaned text
    """
    clean_text = re.sub(r'[^\w\s]', '', text)
    return clean_text


def label_sentiment(data, text_column='text', threshold=0):
    """
    Label sentiment using VADER sentiment analyzer
    
    Args:
        data (pd.DataFrame): Input dataframe
        text_column (str): Name of the text column
        threshold (float): Threshold for sentiment classification
        
    Returns:
        pd.DataFrame: Dataframe with sentiment labels
    """
    sia = SentimentIntensityAnalyzer()
    
    # Calculate sentiment scores
    data['sentiment_score'] = data[text_column].apply(
        lambda x: sia.polarity_scores(x)['compound']
    )
    
    # Classify sentiment based on threshold
    data['sentiment_label'] = data['sentiment_score'].apply(
        lambda score: 1 if score >= threshold else 0
    )
    
    print(f"Sentiment distribution:\n{data['sentiment_label'].value_counts()}")
    return data


def generate_negations(positive_df, text_column='text'):
    """
    Generate negated versions of positive examples
    
    Args:
        positive_df (pd.DataFrame): Dataframe with positive examples
        text_column (str): Name of the text column
        
    Returns:
        pd.DataFrame: Dataframe with negated examples labeled as negative
    """
    neg_data = positive_df.copy()
    
    # Generate negated versions by adding "not" before each word
    neg_data[text_column] = neg_data[text_column].apply(
        lambda x: " ".join(["not " + w for w in x.split()])
    )
    
    # Label as negative (0)
    neg_data['sentiment_label'] = 0
    
    print(f"Generated {len(neg_data)} negated examples")
    return neg_data


def oversample_data(original_positives, original_negatives, negated_data):
    """
    Oversample data to balance classes
    
    Args:
        original_positives (pd.DataFrame): Original positive examples
        original_negatives (pd.DataFrame): Original negative examples
        negated_data (pd.DataFrame): Negated examples
        
    Returns:
        pd.DataFrame: Balanced dataframe
    """
    # Count negative examples (original + negated)
    num_negatives = len(original_negatives) + len(negated_data)
    
    # Oversample positive class to match negative class
    df_positive_oversampled = original_positives.sample(
        num_negatives - len(original_positives), 
        replace=True
    )
    
    # Combine oversampled positives with original positives
    df_positive_oversampled = pd.concat(
        [df_positive_oversampled, original_positives], 
        ignore_index=True
    )
    
    # Combine negated examples with original negatives
    df_negative_oversampled = pd.concat(
        [negated_data, original_negatives], 
        ignore_index=True
    )
    
    # Combine both classes
    df_balanced = pd.concat(
        [df_positive_oversampled, df_negative_oversampled], 
        ignore_index=True
    )
    
    print(f"Balanced dataset shape: {df_balanced.shape}")
    print(f"Balanced dataset label distribution:\n{df_balanced['sentiment_label'].value_counts()}")
    
    return df_balanced


def preprocess_pipeline(file_path, text_column='text', reason_column='reason', 
                        threshold=0, test_size=0.33, random_state=42):
    """
    Complete preprocessing pipeline
    
    Args:
        file_path (str): Path to the Excel file
        text_column (str): Name of the text column
        reason_column (str): Name of the reason column
        threshold (float): Sentiment classification threshold
        test_size (float): Proportion of test set
        random_state (int): Random state for reproducibility
        
    Returns:
        tuple: (X_train, X_test, y_train, y_test, df_balanced)
    """
    # Load data
    data = load_data(file_path)
    
    # Label sentiment
    data = label_sentiment(data, text_column=text_column, threshold=threshold)
    
    # Separate positive and negative examples
    original_positives = data[data['sentiment_label'] == 1].copy()
    original_negatives = data[data['sentiment_label'] == 0].copy()
    
    print(f"Original positives: {len(original_positives)}")
    print(f"Original negatives: {len(original_negatives)}")
    
    # Generate negations
    negated_data = generate_negations(original_positives, text_column=text_column)
    
    # Oversample to balance
    df_balanced = oversample_data(original_positives, original_negatives, negated_data)
    
    # Clean text
    df_balanced[text_column] = df_balanced[text_column].apply(clean_text)
    if reason_column in df_balanced.columns:
        df_balanced[reason_column] = df_balanced[reason_column].apply(clean_text)
    
    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        df_balanced[text_column],
        df_balanced['sentiment_label'],
        test_size=test_size,
        random_state=random_state,
        stratify=df_balanced['sentiment_label']
    )
    
    print(f"\nTrain set size: {len(X_train)}")
    print(f"Test set size: {len(X_test)}")
    
    return X_train, X_test, y_train, y_test, df_balanced

