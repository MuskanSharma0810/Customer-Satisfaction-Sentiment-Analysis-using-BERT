"""
BERT Model Builder Module
Creates and compiles the BERT-based sentiment analysis model

Author: Muskan Sharma
"""

import tensorflow as tf
import tensorflow_hub as hub
import tensorflow_text as text


class BertSentimentModel(tf.keras.Model):
    """BERT-based sentiment analysis model"""
    
    def __init__(self, dropout_rate=0.1):
        super(BertSentimentModel, self).__init__()
        # BERT preprocessing and encoding layers
        self.bert_preprocess = hub.KerasLayer(
            "https://tfhub.dev/tensorflow/bert_en_uncased_preprocess/3",
            trainable=False
        )
        self.bert_encoder = hub.KerasLayer(
            "https://tfhub.dev/tensorflow/bert_en_uncased_L-12_H-768_A-12/4",
            trainable=True
        )
        self.dropout = tf.keras.layers.Dropout(dropout_rate, name="dropout")
        self.dense = tf.keras.layers.Dense(1, activation='sigmoid', name="output")
    
    def call(self, inputs, training=None):
        # BERT layers
        preprocessed_text = self.bert_preprocess(inputs)
        outputs = self.bert_encoder(preprocessed_text)
        
        # Neural network layers
        x = self.dropout(outputs['pooled_output'], training=training)
        return self.dense(x)


def build_bert_model(dropout_rate=0.1):
    """
    Build BERT-based sentiment analysis model
    
    Args:
        dropout_rate (float): Dropout rate for regularization
        
    Returns:
        tf.keras.Model: Compiled BERT model
    """
    # Create model using subclassing approach
    model = BertSentimentModel(dropout_rate=dropout_rate)
    
    # Build the model by calling it with a dummy input to initialize layers
    # This ensures all layers are properly initialized
    try:
        dummy_input = tf.constant(["dummy text for model initialization"])
        _ = model(dummy_input, training=False)
    except Exception:
        # If initialization fails, the model will be built during first training step
        pass
    
    return model


def compile_model(model, learning_rate=0.001):
    """
    Compile the model with optimizer and metrics
    
    Args:
        model (tf.keras.Model): Model to compile
        learning_rate (float): Learning rate for optimizer
        
    Returns:
        tf.keras.Model: Compiled model
    """
    METRICS = [
        tf.keras.metrics.BinaryAccuracy(name='accuracy'),
        tf.keras.metrics.Precision(name='precision'),
        tf.keras.metrics.Recall(name='recall')
    ]
    
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss='binary_crossentropy',
        metrics=METRICS
    )
    
    return model


def create_model(dropout_rate=0.1, learning_rate=0.001):
    """
    Create and compile a complete BERT model
    
    Args:
        dropout_rate (float): Dropout rate for regularization
        learning_rate (float): Learning rate for optimizer
        
    Returns:
        tf.keras.Model: Compiled model ready for training
    """
    model = build_bert_model(dropout_rate=dropout_rate)
    model = compile_model(model, learning_rate=learning_rate)
    
    return model

