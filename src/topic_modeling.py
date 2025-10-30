"""Utilities for movie review topic modeling using Latent Dirichlet Allocation (LDA).

This module provides helper functions to load the dataset, preprocess text, train an
LDA model, and summarise the discovered topics. The implementation relies on
scikit-learn to keep the dependencies lightweight and well supported.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, List, Sequence

import numpy as np
import pandas as pd
from sklearn.decomposition import LatentDirichletAllocation
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.pipeline import Pipeline

# Daftar stopword sederhana untuk Bahasa Indonesia. Daftar ini dapat diperluas
# sesuai kebutuhan dataset yang digunakan.
INDONESIAN_STOP_WORDS = frozenset(
    [
        "yang",
        "dan",
        "di",
        "ke",
        "dengan",
        "dari",
        "untuk",
        "pada",
        "itu",
        "ini",
        "karena",
        "atau",
        "sebagai",
        "sangat",
        "lebih",
        "agar",
        "serta",
        "tidak",
        "ada",
        "sudah",
        "kami",
        "kamu",
        "mereka",
        "para",
        "juga",
        "dalam",
        "bagi",
        "bahwa",
        "dapat",
        "saja",
        "satu",
        "setiap",
    ]
)


@dataclass
class TopicModelResult:
    """Container that stores artefacts from the topic modelling pipeline."""

    model: LatentDirichletAllocation
    vectorizer: CountVectorizer
    document_topic_matrix: np.ndarray

    def top_words_per_topic(self, n_words: int) -> List[List[str]]:
        """Return the top ``n_words`` for each topic sorted by relevance.

        Parameters
        ----------
        n_words:
            Number of terms to return for every topic.
        """

        feature_names = np.array(self.vectorizer.get_feature_names_out())
        topics: List[List[str]] = []

        for topic_idx, topic in enumerate(self.model.components_):
            top_indices = topic.argsort()[: -n_words - 1 : -1]
            topics.append(feature_names[top_indices].tolist())

        return topics


def load_reviews(csv_path: str) -> pd.Series:
    """Load movie reviews from a CSV file.

    The CSV file is expected to contain a ``review`` column with free-form text.
    The function returns a :class:`pandas.Series` containing the raw reviews.
    """

    frame = pd.read_csv(csv_path)
    if "review" not in frame.columns:
        raise ValueError("Kolom 'review' tidak ditemukan pada dataset.")
    reviews = frame["review"].dropna().astype(str)
    if reviews.empty:
        raise ValueError("Dataset tidak memiliki review yang valid.")
    return reviews


def build_pipeline(
    *,
    max_features: int = 1000,
    max_df: float = 0.95,
    min_df: int | float = 2,
    n_topics: int = 5,
    random_state: int = 42,
) -> Pipeline:
    """Create a scikit-learn Pipeline for LDA topic modelling."""

    vectorizer = CountVectorizer(
        stop_words=INDONESIAN_STOP_WORDS,
        max_features=max_features,
        max_df=max_df,
        min_df=min_df,
    )
    lda = LatentDirichletAllocation(
        n_components=n_topics,
        random_state=random_state,
        learning_method="batch",
    )

    return Pipeline([("vectorizer", vectorizer), ("lda", lda)])


def train_topic_model(reviews: Sequence[str], pipeline: Pipeline) -> TopicModelResult:
    """Fit the supplied pipeline and return the trained artefacts."""

    pipeline.fit(reviews)
    lda_model: LatentDirichletAllocation = pipeline.named_steps["lda"]
    vectorizer: CountVectorizer = pipeline.named_steps["vectorizer"]
    document_topic_matrix = pipeline.transform(reviews)
    return TopicModelResult(
        model=lda_model,
        vectorizer=vectorizer,
        document_topic_matrix=document_topic_matrix,
    )


def summarise_documents(
    *,
    reviews: Sequence[str],
    document_topic_matrix: np.ndarray,
    top_k_topics: int = 2,
) -> List[str]:
    """Create human-readable summaries for each document's dominant topics."""

    summaries: List[str] = []
    for review, topic_distribution in zip(reviews, document_topic_matrix):
        dominant_topics = topic_distribution.argsort()[: -top_k_topics - 1 : -1]
        weights = topic_distribution[dominant_topics]
        weight_str = ", ".join(f"Topik {idx}: {weight:.2f}" for idx, weight in zip(dominant_topics, weights))
        summaries.append(f"\"{review}\" -> {weight_str}")
    return summaries


def display_topics(topics: Iterable[Iterable[str]]) -> str:
    """Return a formatted string representing topics and their top words."""

    lines = []
    for idx, words in enumerate(topics):
        joined_words = ", ".join(words)
        lines.append(f"Topik {idx}: {joined_words}")
    return "\n".join(lines)


__all__ = [
    "TopicModelResult",
    "build_pipeline",
    "display_topics",
    "load_reviews",
    "summarise_documents",
    "train_topic_model",
]
