
import os
import re

from pathlib import Path
from pypdf import PdfReader

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


DOCUMENT_FOLDER = Path("documents")


class RAGSystem:

    def __init__(self):

        self.chunks = []
        self.vectorizer = None
        self.document_vectors = None

    # =================================
    # READ PDF FILES
    # =================================

    def load_documents(self):

        self.chunks = []

        DOCUMENT_FOLDER.mkdir(exist_ok=True)

        for file in DOCUMENT_FOLDER.glob("*.pdf"):

            try:

                reader = PdfReader(str(file))

                for page_number, page in enumerate(reader.pages, 1):

                    text = page.extract_text() or ""

                    if not text.strip():
                        continue

                    # Split page into smaller sections
                    sections = re.split(
                        r'\n\s*\n',
                        text
                    )

                    for section in sections:

                        section = section.strip()

                        if len(section) > 30:

                            self.chunks.append({

                                "text": section,

                                "source": file.name,

                                "page": page_number

                            })

            except Exception as error:

                print(
                    f"Could not read {file.name}: {error}"
                )

        return len(self.chunks)

    # =================================
    # CREATE SEARCH INDEX
    # =================================

    def build_index(self):

        if not self.chunks:
            return False

        documents = [
            item["text"]
            for item in self.chunks
        ]

        self.vectorizer = TfidfVectorizer(
            stop_words="english",
            ngram_range=(1, 2),
            max_features=20000
        )

        self.document_vectors = (
            self.vectorizer.fit_transform(documents)
        )

        return True

    # =================================
    # RETRIEVE RELEVANT INFORMATION
    # =================================

    def search(self, question, top_k=5):

        if self.document_vectors is None:
            return []

        question_vector = self.vectorizer.transform(
            [question]
        )

        scores = cosine_similarity(
            question_vector,
            self.document_vectors
        ).flatten()

        ranked = scores.argsort()[::-1]

        results = []

        for index in ranked:

            if scores[index] <= 0:
                continue

            item = self.chunks[index].copy()

            item["score"] = float(scores[index])

            results.append(item)

            if len(results) >= top_k:
                break

        return results

    # =================================
    # PREPARE CONTEXT FOR GROQ
    # =================================

    def get_context(self, question):

        results = self.search(question)

        if not results:
            return "", []

        context = ""

        for item in results:

            context += (
                f"\nSource: {item['source']}\n"
                f"Page: {item['page']}\n"
                f"Information: {item['text']}\n"
            )

        return context, results
