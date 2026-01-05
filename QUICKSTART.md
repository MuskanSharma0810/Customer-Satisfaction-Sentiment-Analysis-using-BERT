# Quick Start Guide

**Author: Muskan Sharma**

Get up and running with the Customer Satisfaction Sentiment Analysis project in 5 minutes!

## Step 1: Setup Environment

```bash
# Create and activate virtual environment
python3 -m venv env
source env/bin/activate  # On Windows: env\Scripts\activate

# Install dependencies
pip install --upgrade pip setuptools wheel
pip install -r requirements.txt
```

## Step 2: Train the Model

```bash
python scripts/train.py
```

This will:
- Load data from `train.xlsx`
- Preprocess and balance the dataset
- Train a BERT model
- Save the model to `models/bert_sentiment_model/`
- Generate evaluation plots in `results/plots/`

## Step 3: Make Predictions

### Single Text Prediction

```bash
python scripts/predict.py --text "This app is amazing!"
```

### Batch Prediction from File

Create a CSV file with a `text` column:

```csv
text
"This app works great"
"The app keeps crashing"
"I love the video quality"
```

Then run:

```bash
python scripts/predict.py --file predictions.csv --output results/my_predictions.csv
```

## Step 4: Explore the Data

Generate EDA visualizations:

```bash
python scripts/eda.py
```

Plots will be saved to `results/plots/`:
- Label distribution
- Word cloud
- Top frequent words
- Sentiment score distribution

## Customization

Edit `config/config.yaml` to customize:
- Number of training epochs
- Learning rate
- Batch size
- Data file paths
- Model parameters

## Troubleshooting

**Issue**: Python 3.13 compatibility errors
**Solution**: Use Python 3.11 or 3.10

```bash
python3.11 -m venv env
source env/bin/activate
pip install -r requirements.txt
```

**Issue**: Missing NLTK data
**Solution**: Scripts auto-download, but you can manually download:

```python
import nltk
nltk.download('vader_lexicon')
nltk.download('punkt')
nltk.download('stopwords')
```

## Next Steps

- Read the full [README.md](README.md) for detailed documentation
- Explore the code in `src/` directory
- Customize the model in `config/config.yaml`
- Check out the evaluation results in `results/`

Happy analyzing! 🎉

