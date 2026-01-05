"""
Evaluation and Visualization Module
Provides functions for model evaluation and result visualization

Author: Muskan Sharma
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report
import pandas as pd


def evaluate_model(model, X_test, y_test, threshold=0.5):
    """
    Evaluate model on test set
    
    Args:
        model: Trained model
        X_test: Test features
        y_test: Test labels
        threshold (float): Classification threshold
        
    Returns:
        dict: Dictionary containing predictions and metrics
    """
    # Evaluate model
    test_results = model.evaluate(X_test, y_test, verbose=0)
    
    # Make predictions
    y_pred_proba = model.predict(X_test, verbose=0)
    y_pred_proba = y_pred_proba.flatten()
    y_pred = np.where(y_pred_proba > threshold, 1, 0)
    
    # Calculate metrics
    cm = confusion_matrix(y_test, y_pred)
    report = classification_report(y_test, y_pred, output_dict=True)
    
    results = {
        'test_loss': test_results[0],
        'test_accuracy': test_results[1],
        'test_precision': test_results[2],
        'test_recall': test_results[3],
        'y_pred': y_pred,
        'y_pred_proba': y_pred_proba,
        'confusion_matrix': cm,
        'classification_report': report
    }
    
    return results


def plot_confusion_matrix(cm, save_path=None):
    """
    Plot confusion matrix
    
    Args:
        cm: Confusion matrix
        save_path (str): Path to save the plot
    """
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.title('Confusion Matrix')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path)
    else:
        plt.show()
    
    plt.close()


def print_classification_report(report):
    """
    Print formatted classification report
    
    Args:
        report: Classification report dictionary
    """
    print("\n" + "="*60)
    print("CLASSIFICATION REPORT")
    print("="*60)
    print(f"\nAccuracy: {report['accuracy']:.4f}")
    print(f"\nClass 0 (Negative):")
    print(f"  Precision: {report['0']['precision']:.4f}")
    print(f"  Recall: {report['0']['recall']:.4f}")
    print(f"  F1-Score: {report['0']['f1-score']:.4f}")
    print(f"  Support: {report['0']['support']}")
    print(f"\nClass 1 (Positive):")
    print(f"  Precision: {report['1']['precision']:.4f}")
    print(f"  Recall: {report['1']['recall']:.4f}")
    print(f"  F1-Score: {report['1']['f1-score']:.4f}")
    print(f"  Support: {report['1']['support']}")
    print(f"\nMacro Average:")
    print(f"  Precision: {report['macro avg']['precision']:.4f}")
    print(f"  Recall: {report['macro avg']['recall']:.4f}")
    print(f"  F1-Score: {report['macro avg']['f1-score']:.4f}")
    print("="*60 + "\n")


def plot_training_history(history, save_path=None):
    """
    Plot training history
    
    Args:
        history: Training history object
        save_path (str): Path to save the plot
    """
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    
    # Loss
    axes[0, 0].plot(history.history['loss'], label='Train Loss')
    axes[0, 0].set_title('Model Loss')
    axes[0, 0].set_xlabel('Epoch')
    axes[0, 0].set_ylabel('Loss')
    axes[0, 0].legend()
    
    # Accuracy
    axes[0, 1].plot(history.history['accuracy'], label='Train Accuracy')
    axes[0, 1].set_title('Model Accuracy')
    axes[0, 1].set_xlabel('Epoch')
    axes[0, 1].set_ylabel('Accuracy')
    axes[0, 1].legend()
    
    # Precision
    axes[1, 0].plot(history.history['precision'], label='Train Precision')
    axes[1, 0].set_title('Model Precision')
    axes[1, 0].set_xlabel('Epoch')
    axes[1, 0].set_ylabel('Precision')
    axes[1, 0].legend()
    
    # Recall
    axes[1, 1].plot(history.history['recall'], label='Train Recall')
    axes[1, 1].set_title('Model Recall')
    axes[1, 1].set_xlabel('Epoch')
    axes[1, 1].set_ylabel('Recall')
    axes[1, 1].legend()
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path)
    else:
        plt.show()
    
    plt.close()

