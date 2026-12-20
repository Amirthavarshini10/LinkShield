
import math
from collections import Counter

import numpy as np
from scipy.sparse import csr_matrix

from ml.text_preprocessing import preprocess_text


class TFIDFVectorizer:
    """Sparse TF-IDF vectorizer supporting unigrams and bigrams."""

    def __init__(self, ngram_range=(1, 2)):
        self.vocabulary = {}
        self.idf = {}
        self.ngram_range = ngram_range

    def _generate_features(self, document):
        tokens = preprocess_text(document).split()
        features = []

        min_n, max_n = self.ngram_range

        for n in range(min_n, max_n + 1):
            for index in range(len(tokens) - n + 1):
                features.append(
                    " ".join(tokens[index:index + n])
                )

        return features

    def fit(self, documents):
        """Learn vocabulary and inverse document frequencies."""

        tokenized_documents = [
            self._generate_features(doc)
            for doc in documents
        ]

        document_count = len(tokenized_documents)

        if document_count == 0:
            raise ValueError(
                "Training documents cannot be empty."
            )

        document_frequency = Counter()

        for features in tokenized_documents:
            document_frequency.update(set(features))

        self.vocabulary = {
            feature: index
            for index, feature in enumerate(
                sorted(document_frequency)
            )
        }

        self.idf = {
            feature: math.log(
                (1 + document_count) /
                (1 + document_frequency[feature])
            ) + 1
            for feature in self.vocabulary
        }

        return self

    def transform(self, documents):
        """Transform documents into normalized sparse TF-IDF vectors."""

        if not self.vocabulary:
            raise ValueError(
                "Fit the vectorizer before transforming."
            )

        row_indices = []
        column_indices = []
        values = []

        for row, document in enumerate(documents):

            features = self._generate_features(document)
            counts = Counter(features)

            total_features = len(features)

            if total_features == 0:
                continue

            row_columns = []
            row_values = []

            for feature, count in counts.items():

                if feature not in self.vocabulary:
                    continue

                column = self.vocabulary[feature]

                term_frequency = count / total_features
                tfidf_value = term_frequency * self.idf[feature]

                row_columns.append(column)
                row_values.append(tfidf_value)

            # L2 normalization
            norm = np.linalg.norm(row_values)

            if norm > 0:
                row_values = [
                    value / norm for value in row_values
                ]

            for column, value in zip(row_columns, row_values):
                row_indices.append(row)
                column_indices.append(column)
                values.append(value)

        matrix = csr_matrix(
            (
                np.asarray(values, dtype=np.float64),
                (row_indices, column_indices)
            ),
            shape=(len(documents), len(self.vocabulary)),
            dtype=np.float64
        )

        return matrix

    def fit_transform(self, documents):
        """Learn vocabulary and transform documents."""

        self.fit(documents)
        return self.transform(documents)
