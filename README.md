# Customer Satisfaction: Sentiment Analysis using BERT

**Author: Muskan Sharma**

A modular, production-ready sentiment analysis project for analyzing customer feedback using BERT (Bidirectional Encoder Representations from Transformers).

## 🎯 Project Overview

This project performs sentiment analysis on customer feedback for an app designed for online classes and video conferencing. The model uses BERT to classify feedback as positive or negative sentiment, achieving **84% accuracy** on the test set.

## ✨ Key Features

- **Modular Architecture**: Clean, organized code structure for easy maintenance
- **BERT-based Model**: State-of-the-art transformer model for sentiment analysis
- **Data Balancing**: Automatic handling of class imbalance through negation generation and oversampling
- **Comprehensive EDA**: Built-in exploratory data analysis tools
- **Easy Training**: Simple command-line interface for training
- **Prediction API**: Ready-to-use prediction script for new data
- **Well Documented**: Clear documentation and code comments

## 📁 Project Structure

```
NLP-Project-main/
├── src/                    # Source code modules
│   ├── __init__.py
│   ├── data_preprocessing.py    # Data loading and preprocessing
│   ├── model_builder.py         # BERT model architecture
│   ├── evaluation.py            # Model evaluation utilities
│   └── eda.py                   # Exploratory data analysis
├── scripts/                 # Executable scripts
│   ├── train.py            # Training script
│   ├── predict.py          # Prediction script
│   └── eda.py              # EDA visualization script
├── config/                 # Configuration files
│   └── config.yaml         # Main configuration file
├── models/                  # Saved models (created after training)
├── results/                 # Results and plots (created after training)
│   └── plots/              # Visualization outputs
├── train.xlsx              # Training data
├── requirements.txt        # Python dependencies
└── README.md              # This file
```

## 🚀 Quick Start

### 1. Prerequisites

- Python 3.8-3.11 (Python 3.13 may have compatibility issues with older TensorFlow versions)
- pip package manager

### 2. Installation

```bash
# Clone or navigate to the project directory
cd Customer-Satisfaction-Sentiment-Analysis-using-BERT-main

# Create virtual environment (recommended)
python3 -m venv env

# Activate virtual environment
# On macOS/Linux:
source env/bin/activate
# On Windows:
# env\Scripts\activate

# Install dependencies
pip install --upgrade pip setuptools wheel
pip install -r requirements.txt
```

### 3. Training the Model

Train the model with default settings:

```bash
python scripts/train.py
```

Train with custom data file:

```bash
python scripts/train.py --data path/to/your/data.xlsx
```

Train with custom configuration:

```bash
python scripts/train.py --config path/to/config.yaml
```

### 4. Making Predictions

Predict sentiment for a single text:

```bash
python scripts/predict.py --model models/bert_sentiment_model --text "This app is amazing!"
```

Predict sentiment for a file:

```bash
python scripts/predict.py --model models/bert_sentiment_model --file data.csv --text_column text --output results/predictions.csv
```

### 5. Exploratory Data Analysis

Generate EDA visualizations:

```bash
python scripts/eda.py --data train.xlsx --output_dir results/plots
```

## ⚙️ Configuration

Edit `config/config.yaml` to customize:

- **Data settings**: File paths, column names, train/test split
- **Model parameters**: Dropout rate, learning rate, epochs, batch size
- **Training settings**: Validation split, early stopping
- **Paths**: Model save directory, results directory

Example configuration:

```yaml
model:
  dropout_rate: 0.1
  learning_rate: 0.001
  epochs: 10
  batch_size: 32
```

## 📊 Model Performance

The trained model achieves the following performance on the test set:

| Metric | Value |
|--------|-------|
| **Accuracy** | 84% |
| **Precision (Negative)** | 95% |
| **Recall (Negative)** | 70% |
| **Precision (Positive)** | 77% |
| **Recall (Positive)** | 97% |
| **F1-Score (Macro Avg)** | 83% |

## 🔧 Usage Examples

### Training

```bash
# Basic training
python scripts/train.py

# Training with custom epochs
# Edit config/config.yaml: model.epochs: 20
python scripts/train.py

# Training with custom data
python scripts/train.py --data my_data.xlsx
```

### Prediction

```bash
# Single prediction
python scripts/predict.py --text "I love this app!"

# Batch prediction from CSV
python scripts/predict.py \
    --file feedback.csv \
    --text_column feedback_text \
    --output predictions.csv

# Custom threshold
python scripts/predict.py \
    --text "The app is okay" \
    --threshold 0.6
```

### EDA

```bash
# Generate all EDA plots
python scripts/eda.py

# Custom output directory
python scripts/predict.py --output_dir my_plots/
```

## 📝 Data Format

The input data should be an Excel (.xlsx) or CSV file with at least one text column. Expected format:

| text | reason | (other columns...) |
|------|--------|-------------------|
| "Great app!" | "Easy to use" | ... |
| "Not working" | "App crashes" | ... |

The `text` column is used for training, and `reason` column is used for EDA visualizations.

## 🛠️ Development

### Project Structure Details

- **`src/data_preprocessing.py`**: Handles data loading, cleaning, sentiment labeling using VADER, negation generation, and oversampling
- **`src/model_builder.py`**: Builds and compiles the BERT model architecture
- **`src/evaluation.py`**: Provides evaluation metrics, confusion matrix, and classification reports
- **`src/eda.py`**: Generates exploratory data analysis visualizations

### Adding New Features

1. Add new functions to appropriate module in `src/`
2. Import and use in scripts in `scripts/`
3. Update configuration in `config/config.yaml` if needed
4. Update this README with usage examples

## 🐛 Troubleshooting

### Python 3.13 Compatibility Issues

If you encounter errors with Python 3.13, use Python 3.11 or 3.10:

```bash
# Install Python 3.11 (macOS with Homebrew)
brew install python@3.11

# Create venv with Python 3.11
python3.11 -m venv env
source env/bin/activate
pip install -r requirements.txt
```

### TensorFlow Installation Issues

If TensorFlow installation fails:

```bash
pip install --upgrade pip
pip install tensorflow
```

### NLTK Data Download

If NLTK data is missing, the scripts will automatically download it. For manual download:

```python
import nltk
nltk.download('vader_lexicon')
nltk.download('punkt')
nltk.download('stopwords')
```

## 📚 Methodology

1. **Data Loading**: Load customer feedback from Excel file
2. **Sentiment Labeling**: Use VADER sentiment analyzer to label data
3. **Negation Generation**: Create negative examples from positive ones
4. **Oversampling**: Balance the dataset by oversampling minority class
5. **BERT Training**: Fine-tune BERT model on balanced dataset
6. **Evaluation**: Evaluate model performance on test set

## 📄 License

This project is licensed under the MIT License.

## 👤 Author

**Muskan Sharma**

## 📧 Contact

For questions or feedback, please contact:
- Email: Mail[iammuskansharma8@gmail.com]
- GitHub: Git[https://github.com/MuskanSharma0810]

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## 🙏 Acknowledgments

- BERT model by Google Research
- TensorFlow and TensorFlow Hub
- NLTK and TextBlob libraries

---

**Happy Training! 🚀**

