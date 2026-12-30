from pathlib import Path
from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


class RAGSystem:

    def __init__(self):

        self.document_dir = Path(__file__).parent / "documents"

        self.document_dir.mkdir(exist_ok=True)

        self.chunks = []

        self.vectorizer = None

        self.matrix = None

    def load_documents(self):

        self.chunks = []

        pdf_files = list(self.document_dir.glob("*.pdf"))

        for pdf_file in pdf_files:

            try:

                reader = PdfReader(str(pdf_file))

                for page_number, page in enumerate(
                    reader.pages,
                    start=1
                ):

                    text = page.extract_text() or ""

                    text = " ".join(text.split())

                    if not text:
                        continue

                    # Split page into manageable sections
                    words = text.split()

                    chunk_size = 180
                    overlap = 30

                    step = chunk_size - overlap

                    for start in range(0, len(words), step):

                        chunk_text = " ".join(
                            words[start:start + chunk_size]
                        )

                        if len(chunk_text.strip()) < 30:
                            continue

                        self.chunks.append({

                            "text": chunk_text,

                            "source": pdf_file.name,

                            "page": page_number

                        })

            except Exception as error:

                print(
                    f"Could not read {pdf_file.name}: {error}"
                )

        return len(self.chunks)

    def build_index(self):

        self.vectorizer = None

        self.matrix = None

        if not self.chunks:
            return

        texts = [
            chunk["text"]
            for chunk in self.chunks
        ]

        self.vectorizer = TfidfVectorizer(
            stop_words="english",
            ngram_range=(1, 2),
            max_features=50000
        )

        self.matrix = self.vectorizer.fit_transform(texts)

    def get_context(self, question, top_k=5):

        if (
            not self.chunks
            or self.vectorizer is None
            or self.matrix is None
        ):

            return "", []

        try:

            query_vector = self.vectorizer.transform(
                [question]
            )

            scores = cosine_similarity(
                query_vector,
                self.matrix
            ).flatten()

            ranked_indices = scores.argsort()[::-1]

            results = []

            sources = []

            for index in ranked_indices:

                if len(results) >= top_k:
                    break

                if scores[index] <= 0:
                    continue

                chunk = self.chunks[index]

                results.append(
                    chunk["text"]
                )

                sources.append({

                    "source": chunk["source"],

                    "page": chunk["page"]

                })

            context = "\n\n".join(results)

            return context, sources

        except Exception as error:

            print("RAG retrieval error:", error)

            return "", []