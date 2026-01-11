"""
Simple NLP example using Gensim library
Demonstrates: Tokenization, Stop word removal, Lemmatization, TF-IDF vectorization
"""

from gensim.utils import simple_preprocess
from gensim.parsing.preprocessing import STOPWORDS
from gensim.corpora import Dictionary
from gensim.models import TfidfModel
import nltk
from nltk.stem import WordNetLemmatizer

# Download required NLTK data
nltk.download('wordnet', quiet=True)

# Sample documents
documents = [
    "The quick brown fox jumps over the lazy dog.",
    "Machine learning is a subset of artificial intelligence.",
    "Natural language processing helps computers understand human language.",
    "Deep learning models are transforming the technology industry.",
    "Python is a popular programming language for data science."
]

print("=" * 60)
print("ORIGINAL DOCUMENTS:")
print("=" * 60)
for i, doc in enumerate(documents):
    print(f"{i+1}. {doc}")

# 1. TOKENIZATION
# simple_preprocess converts text to lowercase and tokenizes
print("\n" + "=" * 60)
print("1. TOKENIZATION (using gensim.utils.simple_preprocess):")
print("=" * 60)
tokenized_docs = [simple_preprocess(doc) for doc in documents]
for i, tokens in enumerate(tokenized_docs):
    print(f"{i+1}. {tokens}")

# 2. STOP WORD REMOVAL
print("\n" + "=" * 60)
print("2. STOP WORD REMOVAL:")
print("=" * 60)
print(f"Sample stopwords: {list(STOPWORDS)[:10]}...")

def remove_stopwords_from_tokens(tokens):
    return [token for token in tokens if token not in STOPWORDS]

docs_no_stopwords = [remove_stopwords_from_tokens(tokens) for tokens in tokenized_docs]
for i, tokens in enumerate(docs_no_stopwords):
    print(f"{i+1}. {tokens}")

# 3. LEMMATIZATION
print("\n" + "=" * 60)
print("3. LEMMATIZATION (using NLTK WordNetLemmatizer):")
print("=" * 60)
lemmatizer = WordNetLemmatizer()

def lemmatize_tokens(tokens):
    return [lemmatizer.lemmatize(token) for token in tokens]

lemmatized_docs = [lemmatize_tokens(tokens) for tokens in docs_no_stopwords]
for i, tokens in enumerate(lemmatized_docs):
    print(f"{i+1}. {tokens}")

# 4. TF-IDF VECTORIZATION
print("\n" + "=" * 60)
print("4. TF-IDF VECTORIZATION:")
print("=" * 60)

# Create dictionary (mapping of words to IDs)
dictionary = Dictionary(lemmatized_docs)
print(f"\nDictionary: {dict(dictionary.token2id)}")

# Create bag-of-words corpus
bow_corpus = [dictionary.doc2bow(doc) for doc in lemmatized_docs]
print("\nBag-of-Words corpus:")
for i, bow in enumerate(bow_corpus):
    print(f"  Doc {i+1}: {bow}")

# Create TF-IDF model
tfidf_model = TfidfModel(bow_corpus)

# Transform corpus to TF-IDF
tfidf_corpus = [tfidf_model[doc] for doc in bow_corpus]

print("\nTF-IDF vectors:")
for i, tfidf_vec in enumerate(tfidf_corpus):
    print(f"\nDocument {i+1}:")
    for word_id, tfidf_score in tfidf_vec:
        word = dictionary[word_id]
        print(f"  '{word}': {tfidf_score:.4f}")

# Summary
print("\n" + "=" * 60)
print("SUMMARY:")
print("=" * 60)
print(f"Number of documents: {len(documents)}")
print(f"Vocabulary size: {len(dictionary)}")
print(f"Unique tokens in dictionary: {list(dictionary.values())}")
