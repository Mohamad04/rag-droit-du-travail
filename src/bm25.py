import re
import math
from collections import Counter


class BM25:
    """Keyword search: rare words shared with the question weigh the most."""

    def __init__(self, documents):
        self.documents = [tokenize(document) for document in documents]
        # Number of documents containing each word
        self.document_frequency = Counter()
        for words in self.documents:
            self.document_frequency.update(set(words))

    def idf(self, word):
        n = len(self.documents)
        df = self.document_frequency[word]
        return math.log(1 + (n - df + 0.5) / (df + 0.5))

    def scores(self, question, k1=1.5, b=0.75):
        """One score per document, in the order they were given."""
        average_length = sum(len(words) for words in self.documents) / len(
            self.documents
        )
        results = []
        for words in self.documents:
            # Long documents contain more words by chance, so they are penalized
            length_factor = 1 - b + b * len(words) / average_length
            counts = Counter(words)
            score = 0
            for word in tokenize(question):
                tf = counts[word]
                score += self.idf(word) * tf * (k1 + 1) / (tf + k1 * length_factor)
            results.append(score)
        return results


def tokenize(text: str):
    """Lowercase words, without punctuation."""
    return re.findall(r"\w+", text.lower())
