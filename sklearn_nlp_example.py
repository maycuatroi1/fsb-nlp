"""Simple NLP pipeline using scikit-learn and NLTK."""

import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize
from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer

nltk.download("punkt", quiet=True)
nltk.download("punkt_tab", quiet=True)
nltk.download("stopwords", quiet=True)
nltk.download("wordnet", quiet=True)


def tokenize(text: str) -> list[str]:
    """Tokenize text into lowercase words."""
    return word_tokenize(text.lower())


def remove_stopwords(tokens: list[str], stop_words: set[str]) -> list[str]:
    """Remove stopwords and non-alphabetic tokens."""
    return [token for token in tokens if token.isalpha() and token not in stop_words]


def lemmatize(tokens: list[str], lemmatizer: WordNetLemmatizer) -> list[str]:
    """Lemmatize tokens to their base form."""
    return [lemmatizer.lemmatize(token) for token in tokens]


def preprocess_documents(
    documents: list[str],
    stop_words: set[str],
    lemmatizer: WordNetLemmatizer,
) -> list[list[str]]:
    """Apply full preprocessing pipeline to documents."""
    result: list[list[str]] = []
    for doc in documents:
        tokens = tokenize(doc)
        tokens = remove_stopwords(tokens, stop_words)
        tokens = lemmatize(tokens, lemmatizer)
        result.append(tokens)
    return result


def compute_tfidf(documents: list[str]) -> tuple[csr_matrix, TfidfVectorizer]:
    """Compute TF-IDF matrix from preprocessed documents."""
    vectorizer = TfidfVectorizer()
    tfidf_matrix = vectorizer.fit_transform(documents)
    return tfidf_matrix, vectorizer


def print_section(title: str) -> None:
    """Print a formatted section header."""
    print("\n" + "=" * 60)
    print(title)
    print("=" * 60)


def print_tokens(docs: list[list[str]]) -> None:
    """Print tokenized documents."""
    for i, tokens in enumerate(docs):
        print(f"{i + 1}. {tokens}")


def print_tfidf_vectors(
    tfidf_matrix: csr_matrix,
    feature_names: list[str],
    num_docs: int,
) -> None:
    """Print TF-IDF scores for each document."""
    for i in range(num_docs):
        print(f"\nDocument {i + 1}:")
        row = tfidf_matrix.getrow(i)
        for idx, score in zip(row.indices, row.data):
            print(f"  '{feature_names[idx]}': {score:.4f}")


def main() -> None:
    """Run the NLP pipeline demonstration."""
    documents: list[str] = [
        "The quick brown fox jumps over the lazy dog.",
        "Machine learning is a subset of artificial intelligence.",
        "Natural language processing helps computers understand human language.",
        "Deep learning models are transforming the technology industry.",
        "Python is a popular programming language for data science.",
    ]

    stop_words: set[str] = set(stopwords.words("english"))
    lemmatizer: WordNetLemmatizer = WordNetLemmatizer()

    print_section("ORIGINAL DOCUMENTS")
    for i, doc in enumerate(documents):
        print(f"{i + 1}. {doc}")

    print_section("1. TOKENIZATION")
    tokenized_docs: list[list[str]] = [tokenize(doc) for doc in documents]
    print_tokens(tokenized_docs)

    print_section("2. STOP WORD REMOVAL")
    docs_no_stopwords: list[list[str]] = [
        remove_stopwords(tokens, stop_words) for tokens in tokenized_docs
    ]
    print_tokens(docs_no_stopwords)

    print_section("3. LEMMATIZATION")
    lemmatized_docs: list[list[str]] = [
        lemmatize(tokens, lemmatizer) for tokens in docs_no_stopwords
    ]
    print_tokens(lemmatized_docs)

    print_section("4. TF-IDF VECTORIZATION")
    processed_docs: list[str] = [" ".join(tokens) for tokens in lemmatized_docs]
    tfidf_matrix, vectorizer = compute_tfidf(processed_docs)
    feature_names: list[str] = list(vectorizer.get_feature_names_out())

    print(f"\nVocabulary: {feature_names}")
    print("\nTF-IDF vectors:")
    print_tfidf_vectors(tfidf_matrix, feature_names, len(documents))

    print_section("SUMMARY")
    print(f"Number of documents: {len(documents)}")
    print(f"Vocabulary size: {len(feature_names)}")
    print(f"TF-IDF matrix shape: {tfidf_matrix.shape}")


if __name__ == "__main__":
    main()
