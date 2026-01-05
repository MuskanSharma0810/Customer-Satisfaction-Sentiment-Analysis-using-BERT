"""
Prediction Script
Script to make predictions on new data using trained model

Author: Muskan Sharma
"""

import os
import sys
import argparse
import numpy as np
import pandas as pd
from pathlib import Path
import tensorflow as tf

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent))

from src.data_preprocessing import clean_text


def load_model(model_path):
    """Load trained model"""
    print(f"Loading model from {model_path}...")
    model = tf.keras.models.load_model(model_path)
    print("Model loaded successfully!")
    return model


def predict_sentiment(model, texts, threshold=0.5):
    """
    Predict sentiment for given texts
    
    Args:
        model: Trained model
        texts: List of texts or pandas Series
        threshold: Classification threshold
        
    Returns:
        dict: Dictionary with predictions and probabilities
    """
    # Make predictions
    probabilities = model.predict(texts, verbose=0)
    probabilities = probabilities.flatten()
    predictions = np.where(probabilities > threshold, 1, 0)
    
    # Map to labels
    labels = ['Negative' if p == 0 else 'Positive' for p in predictions]
    
    results = {
        'text': texts if isinstance(texts, list) else texts.tolist(),
        'prediction': predictions.tolist(),
        'label': labels,
        'probability': probabilities.tolist()
    }
    
    return results


def main():
    parser = argparse.ArgumentParser(description='Predict Sentiment using Trained Model')
    parser.add_argument('--model', type=str, default='models/bert_sentiment_model',
                       help='Path to trained model')
    parser.add_argument('--text', type=str, default=None,
                       help='Single text to predict')
    parser.add_argument('--file', type=str, default=None,
                       help='Path to CSV/Excel file with texts')
    parser.add_argument('--text_column', type=str, default='text',
                       help='Name of text column in file')
    parser.add_argument('--output', type=str, default='results/predictions.csv',
                       help='Path to save predictions')
    parser.add_argument('--threshold', type=float, default=0.5,
                       help='Classification threshold')
    args = parser.parse_args()
    
    # Load model
    model = load_model(args.model)
    
    # Get texts
    if args.text:
        texts = [args.text]
        single_prediction = True
    elif args.file:
        if args.file.endswith('.csv'):
            df = pd.read_csv(args.file)
        elif args.file.endswith('.xlsx'):
            df = pd.read_excel(args.file)
        else:
            raise ValueError("File must be CSV or Excel format")
        
        texts = df[args.text_column].tolist()
        single_prediction = False
    else:
        print("Error: Please provide either --text or --file argument")
        return
    
    # Clean texts
    texts_clean = [clean_text(text) for text in texts]
    
    # Make predictions
    print(f"\nMaking predictions on {len(texts)} text(s)...")
    results = predict_sentiment(model, texts_clean, threshold=args.threshold)
    
    # Display results
    print("\n" + "="*60)
    print("PREDICTION RESULTS")
    print("="*60)
    
    if single_prediction:
        print(f"\nText: {results['text'][0]}")
        print(f"Prediction: {results['label'][0]}")
        print(f"Probability: {results['probability'][0]:.4f}")
    else:
        # Create results dataframe
        results_df = pd.DataFrame(results)
        
        # Save to file
        os.makedirs(os.path.dirname(args.output), exist_ok=True)
        results_df.to_csv(args.output, index=False)
        print(f"\nPredictions saved to {args.output}")
        
        # Display summary
        print(f"\nSummary:")
        print(f"  Total texts: {len(results_df)}")
        print(f"  Positive: {sum(results_df['prediction'] == 1)}")
        print(f"  Negative: {sum(results_df['prediction'] == 0)}")
        print(f"\nFirst 5 predictions:")
        print(results_df[['text', 'label', 'probability']].head().to_string(index=False))
    
    print("="*60)


if __name__ == '__main__':
    main()

