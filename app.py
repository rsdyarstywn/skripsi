"""Aplikasi pemodelan topik ulasan film menggunakan LDA."""

from __future__ import annotations

import argparse
from pathlib import Path

from src.topic_modeling import (
    build_pipeline,
    display_topics,
    load_reviews,
    summarise_documents,
    train_topic_model,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Latent Dirichlet Allocation untuk ulasan film bahasa Indonesia.",
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=Path("data/movie_reviews.csv"),
        help="Path ke file CSV yang berisi kolom 'review'.",
    )
    parser.add_argument(
        "--n-topics",
        type=int,
        default=3,
        help="Jumlah topik yang ingin diekstraksi oleh model LDA.",
    )
    parser.add_argument(
        "--n-words",
        type=int,
        default=7,
        help="Jumlah kata teratas yang ditampilkan untuk setiap topik.",
    )
    parser.add_argument(
        "--max-features",
        type=int,
        default=500,
        help="Jumlah fitur unik maksimum untuk vektorizer.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    reviews = load_reviews(str(args.dataset))
    pipeline = build_pipeline(
        max_features=args.max_features,
        min_df=1,
        n_topics=args.n_topics,
    )
    result = train_topic_model(reviews, pipeline)

    top_words = result.top_words_per_topic(args.n_words)
    print("=== Ringkasan Topik ===")
    print(display_topics(top_words))

    print("\n=== Distribusi Topik per Review ===")
    for summary in summarise_documents(
        reviews=reviews,
        document_topic_matrix=result.document_topic_matrix,
    ):
        print(summary)


if __name__ == "__main__":
    main()
