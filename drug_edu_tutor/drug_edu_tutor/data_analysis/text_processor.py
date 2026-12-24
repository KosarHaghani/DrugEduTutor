import spacy
from pathlib import Path
from collections import Counter
from typing import Dict, List, Tuple
import statistics


class TextProcessor:
    """Unified text processor supporting both standard spaCy and LLM-based lemmatization."""

    def __init__(
        self, use_llm: bool = False, model_name: str = "meta-llama/Llama-2-7b-chat-hf"
    ):
        """Initialize text processor with chosen lemmatization method."""
        self.use_llm = use_llm
        self.model_name = model_name

        if use_llm:
            self._init_llm_processor()
        else:
            self._init_standard_processor()

    def _init_standard_processor(self):
        """Initialize standard spaCy processor."""
        try:
            self.nlp = spacy.load("en_core_web_sm")
        except OSError:
            raise RuntimeError(
                "English spaCy model not found. Please install it with: "
                "python -m spacy download en_core_web_sm"
            )

    def _init_llm_processor(self):
        """Initialize LLM-based processor."""
        try:
            from spacy_llm.util import assemble
            from huggingface_hub import login, whoami

            # Check if user is logged in to HuggingFace
            try:
                whoami()
                print("✅ Already authenticated with HuggingFace")
            except Exception:
                print("🔐 HuggingFace authentication required for Llama-2 models")
                print(
                    "📝 You can get your token from: https://huggingface.co/settings/tokens"
                )
                print("Please enter your HuggingFace token:")
                try:
                    login()
                    print("✅ Successfully authenticated with HuggingFace")
                except Exception as e:
                    raise RuntimeError(f"Failed to authenticate with HuggingFace: {e}")

            # Create a temporary config file for spacy-llm
            # Map the model name to the correct spacy-llm format
            # Note: spacy-llm only supports base Llama-2 models, not chat versions
            if "llama-2-7b" in self.model_name.lower():
                model_name = "Llama-2-7b-hf"
            elif "llama-2-13b" in self.model_name.lower():
                model_name = "Llama-2-13b-hf"
            elif "llama-2-70b" in self.model_name.lower():
                model_name = "Llama-2-70b-hf"
            else:
                model_name = "Llama-2-7b-hf"  # default

            config_content = f"""[nlp]
lang = "en"
pipeline = ["sentencizer", "llm"]

[components]

[components.sentencizer]
factory = "sentencizer"

[components.llm]
factory = "llm"

[components.llm.task]
@llm_tasks = "spacy.Lemma.v1"
examples = null

[components.llm.model]
@llm_models = "spacy.Llama2.v1"
name = "{model_name}"
"""

            # Write config to temporary file
            config_path = Path("/tmp/spacy_llm_config.cfg")
            with open(config_path, "w") as f:
                f.write(config_content)

            # Load the model using the config file
            self.nlp = assemble(str(config_path))

        except ImportError:
            raise RuntimeError(
                "spacy-llm not found. Please install it with: pip install spacy-llm"
            )
        except Exception as e:
            raise RuntimeError(f"Failed to initialize LLM processor: {e}")

    def process_text(self, text: str) -> List[str]:
        """Process text to extract lemmatized tokens without stop words."""
        if self.use_llm:
            return self._process_text_with_chunking(text)
        else:
            return self._process_text_standard(text)

    def _process_text_standard(self, text: str) -> List[str]:
        """Process text using standard spaCy (no chunking needed)."""
        doc = self.nlp(text)
        lemmas = []

        for token in doc:
            # Skip stop words, punctuation, whitespace, and very short tokens
            if (
                not token.is_stop
                and not token.is_punct
                and not token.is_space
                and len(token.lemma_.strip()) > 1
                and token.lemma_.isalpha()
            ):
                lemmas.append(token.lemma_.lower())

        return lemmas

    def _process_text_with_chunking(self, text: str) -> List[str]:
        """Process text using LLM with markdown-aware chunking for large texts."""
        try:
            from langchain_text_splitters import (
                MarkdownHeaderTextSplitter,
                RecursiveCharacterTextSplitter,
            )

            # Check if text is too long (rough estimate: 1 token ≈ 4 characters)
            max_chars = 3000  # Conservative limit to stay well under 4096 tokens

            if len(text) <= max_chars:
                # Text is short enough, process normally
                doc = self.nlp(text)
                return self._extract_lemmas_from_doc(doc)

            # Text is too long, use markdown-aware chunking
            print(
                f"📄 Text too long ({len(text)} chars), using markdown-aware chunking..."
            )

            # First, try to split by markdown headers
            headers_to_split_on = [
                ("#", "Header 1"),
                ("##", "Header 2"),
                ("###", "Header 3"),
                ("####", "Header 4"),
            ]

            markdown_splitter = MarkdownHeaderTextSplitter(
                headers_to_split_on=headers_to_split_on, strip_headers=False
            )

            # Split by markdown headers first
            md_header_splits = markdown_splitter.split_text(text)
            print(f"📝 Split by markdown headers into {len(md_header_splits)} sections")

            # If sections are still too long, use recursive character splitter
            text_splitter = RecursiveCharacterTextSplitter(
                chunk_size=max_chars,
                chunk_overlap=200,  # Small overlap to maintain context
                length_function=len,
                separators=["\n\n", "\n", ". ", "! ", "? ", " ", ""],
            )

            all_lemmas = []
            total_chunks = 0

            for i, section in enumerate(md_header_splits):
                section_text = section.page_content

                if len(section_text) <= max_chars:
                    # Section is small enough, process directly
                    print(
                        f"🔄 Processing markdown section {i + 1}/{len(md_header_splits)}..."
                    )
                    doc = self.nlp(section_text)
                    chunk_lemmas = self._extract_lemmas_from_doc(doc)
                    all_lemmas.extend(chunk_lemmas)
                    total_chunks += 1
                else:
                    # Section is still too long, split further
                    print(f"📄 Section {i + 1} still too long, splitting further...")
                    chunks = text_splitter.split_text(section_text)
                    print(f"📝 Split section into {len(chunks)} chunks")

                    for j, chunk in enumerate(chunks):
                        print(
                            f"🔄 Processing chunk {j + 1}/{len(chunks)} of section {i + 1}..."
                        )
                        doc = self.nlp(chunk)
                        chunk_lemmas = self._extract_lemmas_from_doc(doc)
                        all_lemmas.extend(chunk_lemmas)
                        total_chunks += 1

            print(f"✅ Processed {total_chunks} total chunks")
            return all_lemmas

        except ImportError:
            print("⚠️ LangChain not available, falling back to standard processing")
            return self._process_text_standard(text)
        except Exception as e:
            print(f"⚠️ Chunking failed: {e}, falling back to standard processing")
            return self._process_text_standard(text)

    def _extract_lemmas_from_doc(self, doc) -> List[str]:
        """Extract lemmas from a spaCy document."""
        lemmas = []
        for token in doc:
            # Skip stop words, punctuation, whitespace, and very short tokens
            if (
                not token.is_stop
                and not token.is_punct
                and not token.is_space
                and len(token.lemma_.strip()) > 1
                and token.lemma_.isalpha()
            ):
                lemmas.append(token.lemma_.lower())
        return lemmas

    def get_most_common_lemmas(
        self, lemmas: List[str], top_n: int = 10
    ) -> List[Tuple[str, int]]:
        """Get the most common lemmas."""
        counter = Counter(lemmas)
        return counter.most_common(top_n)

    def analyze_document(self, file_path: Path) -> Dict:
        """Analyze a single document and return statistics."""
        try:
            with open(file_path, "r", encoding="utf-8") as f:
                text = f.read()
        except Exception as e:
            print(f"Error reading {file_path}: {e}")
            return {}

        # Basic text statistics
        sentences = list(self.nlp(text).sents)
        words = text.split()

        # Process with spaCy (standard or LLM)
        lemmas = self.process_text(text)

        return {
            "file_path": str(file_path),
            "word_count": len(words),
            "sentence_count": len(sentences),
            "lemma_count": len(lemmas),
            "unique_lemmas": len(set(lemmas)),
            "lemmas": lemmas,
        }

    def analyze_documents(self, file_paths: List[Path]) -> Dict:
        """Analyze multiple documents and return aggregated statistics."""
        results = []
        all_lemmas = []

        for file_path in file_paths:
            doc_stats = self.analyze_document(file_path)
            if doc_stats:
                results.append(doc_stats)
                all_lemmas.extend(doc_stats["lemmas"])

        if not results:
            return {}

        # Aggregate statistics
        word_counts = [doc["word_count"] for doc in results]
        sentence_counts = [doc["sentence_count"] for doc in results]
        lemma_counts = [doc["lemma_count"] for doc in results]

        return {
            "total_documents": len(results),
            "total_words": sum(word_counts),
            "total_sentences": sum(sentence_counts),
            "total_lemmas": len(all_lemmas),
            "vocabulary_size": len(set(all_lemmas)),
            "word_count_stats": {
                "mean": statistics.mean(word_counts),
                "median": statistics.median(word_counts),
                "min": min(word_counts),
                "max": max(word_counts),
            },
            "sentence_count_stats": {
                "mean": statistics.mean(sentence_counts),
                "median": statistics.median(sentence_counts),
                "min": min(sentence_counts),
                "max": max(sentence_counts),
            },
            "lemma_count_stats": {
                "mean": statistics.mean(lemma_counts),
                "median": statistics.median(lemma_counts),
                "min": min(lemma_counts),
                "max": max(lemma_counts),
            },
            "most_common_lemmas": self.get_most_common_lemmas(all_lemmas, 10),
            "individual_documents": results,
        }
