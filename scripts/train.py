"""
Training Script
Main script to train the BERT sentiment analysis model

Author: Muskan Sharma
"""

import os
import sys
import yaml
import argparse
from pathlib import Path
import numpy as np
import tensorflow as tf

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent))

from src.data_preprocessing import preprocess_pipeline
from src.model_builder import create_model
from src.evaluation import evaluate_model, plot_confusion_matrix, print_classification_report, plot_training_history
from src.eda import plot_label_distribution, plot_label_pie, plot_sentiment_scores


def load_config(config_path='config/config.yaml'):
    """Load configuration from YAML file"""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def create_directories(config):
    """Create necessary directories"""
    dirs = [
        config['paths']['model_save_dir'],
        config['paths']['results_dir'],
        config['paths']['plots_dir']
    ]
    for dir_path in dirs:
        os.makedirs(dir_path, exist_ok=True)


def main():
    parser = argparse.ArgumentParser(description='Train BERT Sentiment Analysis Model')
    parser.add_argument('--config', type=str, default='config/config.yaml',
                       help='Path to configuration file')
    parser.add_argument('--data', type=str, default=None,
                       help='Path to training data file (overrides config)')
    args = parser.parse_args()
    
    # Load configuration
    config = load_config(args.config)
    
    # Override data path if provided
    if args.data:
        config['data']['file_path'] = args.data
    
    # Create directories
    create_directories(config)
    
    print("="*60)
    print("BERT SENTIMENT ANALYSIS - TRAINING")
    print("="*60)
    
    # Preprocess data
    print("\n[1/4] Preprocessing data...")
    X_train, X_test, y_train, y_test, df_balanced = preprocess_pipeline(
        file_path=config['data']['file_path'],
        text_column=config['data']['text_column'],
        reason_column=config['data']['reason_column'],
        threshold=config['preprocessing']['sentiment_threshold'],
        test_size=config['data']['test_size'],
        random_state=config['data']['random_state']
    )
    
    # Create EDA plots
    print("\n[2/4] Generating EDA plots...")
    plot_label_distribution(
        df_balanced, 
        save_path=f"{config['paths']['plots_dir']}/label_distribution.png"
    )
    plot_label_pie(
        df_balanced, 
        save_path=f"{config['paths']['plots_dir']}/label_pie.png"
    )
    if 'sentiment_score' in df_balanced.columns:
        plot_sentiment_scores(
            df_balanced, 
            save_path=f"{config['paths']['plots_dir']}/sentiment_scores.png"
        )
    
    # Build model
    print("\n[3/4] Building model...")
    model = create_model(
        dropout_rate=config['model']['dropout_rate'],
        learning_rate=config['model']['learning_rate']
    )
    
    print("\nModel Summary:")
    model.summary()
    
    # Train model
    print("\n[4/4] Training model...")
    print(f"Training for {config['model']['epochs']} epochs...")
    
    # Convert pandas Series to list/numpy array for TensorFlow compatibility
    # Convert text data (pandas Series) to list of strings
    if hasattr(X_train, 'tolist'):
        X_train_list = X_train.tolist()
    elif hasattr(X_train, 'values'):
        X_train_list = X_train.values.tolist()
    else:
        X_train_list = list(X_train)
    
    if hasattr(X_test, 'tolist'):
        X_test_list = X_test.tolist()
    elif hasattr(X_test, 'values'):
        X_test_list = X_test.values.tolist()
    else:
        X_test_list = list(X_test)
    
    # Convert labels to numpy array
    if hasattr(y_train, 'values'):
        y_train_array = np.array(y_train.values, dtype=np.float32)
    else:
        y_train_array = np.array(y_train, dtype=np.float32)
    
    if hasattr(y_test, 'values'):
        y_test_array = np.array(y_test.values, dtype=np.float32)
    else:
        y_test_array = np.array(y_test, dtype=np.float32)
    
    history = model.fit(
        X_train_list, 
        y_train_array,
        epochs=config['model']['epochs'],
        batch_size=config['model']['batch_size'],
        validation_split=config['model']['validation_split'],
        verbose=config['training']['verbose']
    )
    
    # Save model
    model_save_path = f"{config['paths']['model_save_dir']}/bert_sentiment_model"
    print(f"\nSaving model to {model_save_path}...")
    model.save(model_save_path)
    print("Model saved successfully!")
    
    # Save training history plot
    plot_training_history(
        history, 
        save_path=f"{config['paths']['plots_dir']}/training_history.png"
    )
    
    # Evaluate model
    print("\n" + "="*60)
    print("EVALUATION RESULTS")
    print("="*60)
    
    results = evaluate_model(
        model, 
        X_test_list, 
        y_test_array,
        threshold=config['evaluation']['classification_threshold']
    )
    
    # Print results
    print(f"\nTest Loss: {results['test_loss']:.4f}")
    print(f"Test Accuracy: {results['test_accuracy']:.4f}")
    print(f"Test Precision: {results['test_precision']:.4f}")
    print(f"Test Recall: {results['test_recall']:.4f}")
    
    print_classification_report(results['classification_report'])
    
    # Plot confusion matrix
    plot_confusion_matrix(
        results['confusion_matrix'],
        save_path=f"{config['paths']['plots_dir']}/confusion_matrix.png"
    )
    
    print(f"\nResults saved to {config['paths']['results_dir']}")
    print("Training completed successfully!")
    print("="*60)


if __name__ == '__main__':
    main()

