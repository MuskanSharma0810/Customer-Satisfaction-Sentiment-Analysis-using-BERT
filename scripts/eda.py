"""
Exploratory Data Analysis Script
Generate EDA visualizations for the dataset

Author: Muskan Sharma
"""

import os
import sys
import argparse
from pathlib import Path
import pandas as pd

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent))

from src.data_preprocessing import load_data, label_sentiment
from src.eda import (
    plot_label_distribution, 
    plot_label_pie, 
    plot_top_words,
    plot_wordcloud,
    plot_sentiment_scores
)


def main():
    parser = argparse.ArgumentParser(description='Generate EDA Visualizations')
    parser.add_argument('--data', type=str, default='train.xlsx',
                       help='Path to data file')
    parser.add_argument('--text_column', type=str, default='text',
                       help='Name of text column')
    parser.add_argument('--reason_column', type=str, default='reason',
                       help='Name of reason column')
    parser.add_argument('--output_dir', type=str, default='results/plots',
                       help='Output directory for plots')
    args = parser.parse_args()
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    print("="*60)
    print("EXPLORATORY DATA ANALYSIS")
    print("="*60)
    
    # Load data
    print("\nLoading data...")
    data = load_data(args.data)
    
    # Label sentiment
    print("\nLabeling sentiment...")
    data = label_sentiment(data, text_column=args.text_column)
    
    # Generate plots
    print("\nGenerating visualizations...")
    
    print("  - Label distribution...")
    plot_label_distribution(
        data, 
        save_path=f"{args.output_dir}/label_distribution.png"
    )
    
    print("  - Label pie chart...")
    plot_label_pie(
        data, 
        save_path=f"{args.output_dir}/label_pie.png"
    )
    
    print("  - Sentiment scores...")
    plot_sentiment_scores(
        data, 
        save_path=f"{args.output_dir}/sentiment_scores.png"
    )
    
    if args.reason_column in data.columns:
        print("  - Top words...")
        plot_top_words(
            data, 
            text_column=args.reason_column,
            save_path=f"{args.output_dir}/top_words.png"
        )
        
        print("  - Word cloud...")
        plot_wordcloud(
            data, 
            text_column=args.reason_column,
            save_path=f"{args.output_dir}/wordcloud.png"
        )
    
    print(f"\nAll plots saved to {args.output_dir}")
    print("EDA completed!")
    print("="*60)


if __name__ == '__main__':
    main()

