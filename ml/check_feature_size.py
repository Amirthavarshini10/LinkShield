
from ml.train_model import load_dataset
from ml.tfidf import TFIDFVectorizer


def main():
    texts, labels = load_dataset()

    print("\nLINKSHIELD SPARSE FEATURE DIAGNOSTIC")
    print("-" * 45)

    vectorizer = TFIDFVectorizer()

    X = vectorizer.fit_transform(texts)

    print("Dataset samples:", len(texts))
    print("Total features:", X.shape[1])
    print("Matrix dimensions:", X.shape)
    print("Matrix type:", type(X).__name__)
    print("Data type:", X.dtype)

    dense_memory = (
        X.shape[0] * X.shape[1] * 8
    )

    sparse_memory = (
        X.data.nbytes +
        X.indices.nbytes +
        X.indptr.nbytes
    )

    density = (
        X.nnz / (X.shape[0] * X.shape[1]) * 100
        if X.shape[0] * X.shape[1] else 0
    )

    print(
        "Non-zero values:",
        X.nnz
    )

    print(
        "Matrix density:",
        round(density, 2),
        "%"
    )

    print(
        "Dense memory:",
        round(dense_memory / (1024 ** 2), 2),
        "MB"
    )

    print(
        "Sparse memory:",
        round(sparse_memory / (1024 ** 2), 2),
        "MB"
    )

    print(
        "Memory reduction:",
        round(
            (1 - sparse_memory / dense_memory) * 100,
            2
        ),
        "%"
    )

    print("\nDiagnostic completed.")
    print("No dataset or model files were modified.")


if __name__ == "__main__":
    main()
