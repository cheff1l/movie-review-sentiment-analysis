"""
Source package for IMDb Movie Review Sentiment Analysis pipeline.
Provides modular components for preprocessing, tokenization, training, and inference.
"""

from src.preprocess import TextPreprocessor
from src.tokenizer import ReviewTokenizer

try:
    from src.model import build_bilstm_model
    from src.predict import predict_sentiment, predict_batch
except ImportError:
    build_bilstm_model = None
    predict_sentiment = None
    predict_batch = None

__all__ = [
    "TextPreprocessor",
    "ReviewTokenizer",
    "build_bilstm_model",
    "predict_sentiment",
    "predict_batch",
]
