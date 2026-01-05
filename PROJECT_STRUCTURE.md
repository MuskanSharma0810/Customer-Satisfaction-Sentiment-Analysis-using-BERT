# Project Structure Documentation

**Author: Muskan Sharma**

## Overview

This project has been refactored from a single Jupyter notebook into a modular, production-ready structure that makes it easy for new developers to train models and share results.

## Directory Structure

```
NLP-Project-main/
│
├── src/                          # Core source code modules
│   ├── __init__.py              # Package initialization
│   ├── data_preprocessing.py    # Data loading, cleaning, labeling, balancing
│   ├── model_builder.py         # BERT model architecture
│   ├── evaluation.py            # Model evaluation and metrics
│   └── eda.py                   # Exploratory data analysis functions
│
├── scripts/                      # Executable scripts
│   ├── __init__.py              # Package initialization
│   ├── train.py                 # Main training script
│   ├── predict.py               # Prediction script for new data
│   └── eda.py                   # EDA visualization script
│
├── config/                       # Configuration files
│   ├── __init__.py              # Package initialization
│   └── config.yaml              # Main configuration (hyperparameters, paths)
│
├── models/                       # Saved models (created after training)
│   └── bert_sentiment_model/    # Trained BERT model
│
├── results/                      # Results and outputs (created after training)
│   ├── plots/                   # Visualization outputs
│   │   ├── confusion_matrix.png
│   │   ├── training_history.png
│   │   ├── label_distribution.png
│   │   └── ...
│   └── predictions.csv          # Prediction outputs
│
├── train.xlsx                    # Training data
├── requirements.txt              # Python dependencies
├── README.md                     # Main documentation
├── QUICKSTART.md                 # Quick start guide
└── .gitignore                    # Git ignore rules
```

## Module Descriptions

### Source Modules (`src/`)

#### `data_preprocessing.py`
**Purpose**: Handles all data preprocessing steps

**Key Functions**:
- `load_data()`: Load data from Excel/CSV
- `clean_text()`: Remove special characters
- `label_sentiment()`: Use VADER to label sentiment
- `generate_negations()`: Create negative examples from positive ones
- `oversample_data()`: Balance dataset classes
- `preprocess_pipeline()`: Complete preprocessing pipeline

**Usage**:
```python
from src.data_preprocessing import preprocess_pipeline

X_train, X_test, y_train, y_test, df_balanced = preprocess_pipeline(
    file_path='train.xlsx',
    text_column='text',
    threshold=0
)
```

#### `model_builder.py`
**Purpose**: Builds and compiles BERT model

**Key Functions**:
- `build_bert_model()`: Create BERT architecture
- `compile_model()`: Compile with optimizer and metrics
- `create_model()`: Complete model creation

**Usage**:
```python
from src.model_builder import create_model

model = create_model(dropout_rate=0.1, learning_rate=0.001)
```

#### `evaluation.py`
**Purpose**: Model evaluation and visualization

**Key Functions**:
- `evaluate_model()`: Evaluate on test set
- `plot_confusion_matrix()`: Visualize confusion matrix
- `print_classification_report()`: Print formatted metrics
- `plot_training_history()`: Plot training curves

**Usage**:
```python
from src.evaluation import evaluate_model, plot_confusion_matrix

results = evaluate_model(model, X_test, y_test)
plot_confusion_matrix(results['confusion_matrix'])
```

#### `eda.py`
**Purpose**: Exploratory data analysis

**Key Functions**:
- `plot_label_distribution()`: Label distribution histogram
- `plot_label_pie()`: Label distribution pie chart
- `plot_top_words()`: Top N words bar chart
- `plot_wordcloud()`: Word cloud visualization
- `plot_sentiment_scores()`: Sentiment score distribution

### Scripts (`scripts/`)

#### `train.py`
**Main training script**

**Features**:
- Loads configuration from YAML
- Runs complete preprocessing pipeline
- Trains BERT model
- Saves model and results
- Generates evaluation plots

**Usage**:
```bash
python scripts/train.py
python scripts/train.py --data custom_data.xlsx
python scripts/train.py --config custom_config.yaml
```

#### `predict.py`
**Prediction script for new data**

**Features**:
- Loads trained model
- Predicts on single text or batch file
- Saves predictions to CSV

**Usage**:
```bash
# Single prediction
python scripts/predict.py --text "Great app!"

# Batch prediction
python scripts/predict.py --file data.csv --output predictions.csv
```

#### `eda.py`
**EDA visualization script**

**Features**:
- Generates all EDA plots
- Saves to specified directory

**Usage**:
```bash
python scripts/eda.py
python scripts/eda.py --data custom_data.xlsx --output_dir my_plots/
```

## Configuration

### `config/config.yaml`

Centralized configuration for:
- Data paths and column names
- Model hyperparameters (dropout, learning rate, epochs)
- Training settings (batch size, validation split)
- Paths for models and results
- Evaluation thresholds

**Example**:
```yaml
model:
  dropout_rate: 0.1
  learning_rate: 0.001
  epochs: 10
  batch_size: 32
```

## Workflow

### For Training

1. **Prepare Data**: Place data file in project root
2. **Configure**: Edit `config/config.yaml` if needed
3. **Train**: Run `python scripts/train.py`
4. **Review**: Check `results/plots/` for visualizations
5. **Model**: Find saved model in `models/bert_sentiment_model/`

### For Prediction

1. **Load Model**: Use saved model from training
2. **Predict**: Run `python scripts/predict.py --text "Your text here"`
3. **Results**: Check output CSV or console output

### For EDA

1. **Run EDA**: Execute `python scripts/eda.py`
2. **Review Plots**: Check `results/plots/` directory

## Key Improvements Over Original Notebook

1. **Modularity**: Code split into logical modules
2. **Reusability**: Functions can be imported and reused
3. **Configuration**: Centralized config file for easy changes
4. **CLI Interface**: Easy-to-use command-line scripts
5. **Documentation**: Comprehensive README and code comments
6. **Production Ready**: Proper project structure and error handling
7. **Shareable**: Easy to share and collaborate
8. **Maintainable**: Clear separation of concerns

## Adding New Features

1. **New Preprocessing**: Add function to `src/data_preprocessing.py`
2. **New Model**: Modify `src/model_builder.py`
3. **New Evaluation**: Add to `src/evaluation.py`
4. **New Script**: Create in `scripts/` directory
5. **New Config**: Add to `config/config.yaml`

## Testing the Setup

Run this to verify everything works:

```bash
# 1. Check imports
python -c "from src.data_preprocessing import load_data; print('✓ Imports work')"

# 2. Check config
python -c "import yaml; yaml.safe_load(open('config/config.yaml')); print('✓ Config valid')"

# 3. Quick EDA test
python scripts/eda.py --data train.xlsx
```

## Next Steps

1. Read [README.md](README.md) for full documentation
2. Check [QUICKSTART.md](QUICKSTART.md) for quick setup
3. Run `python scripts/train.py` to train your first model
4. Explore the code in `src/` to understand the implementation

