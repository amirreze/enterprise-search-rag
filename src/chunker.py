"""Load Markdown and text files, then split them into overlapping chunks."""

from dataclasses import asdict, dataclass
from pathlib import Path
import re


@dataclass(frozen=True)
class Chunk:
    doc_id: str
    chunk_id: str
    text: str

    def to_dict(self) -> dict[str, str]:
        return asdict(self)


def load_documents(docs_dir: str | Path = "data/docs") -> dict[str, str]:
    """Load supported files, using each filename stem as its document ID."""
    directory = Path(docs_dir)
    documents: dict[str, str] = {}
    for path in sorted((*directory.glob("*.md"), *directory.glob("*.txt"))):
        text = path.read_text(encoding="utf-8").strip()
        if text:
            documents[path.stem] = text
    if not documents:
        raise FileNotFoundError(f"No non-empty .md or .txt documents found in {directory}")
    return documents


def chunk_documents(
    documents: dict[str, str], max_words: int = 220, overlap_words: int = 40
) -> list[Chunk]:
    """Split each document into word-bounded chunks with a small overlap."""
    if max_words <= 0 or overlap_words < 0 or overlap_words >= max_words:
        raise ValueError("Require max_words > overlap_words >= 0")

    chunks: list[Chunk] = []
    for doc_id, text in documents.items():
        words = re.findall(r"\S+", text)
        start = 0
        chunk_number = 1
        while start < len(words):
            end = min(start + max_words, len(words))
            chunks.append(
                Chunk(
                    doc_id=doc_id,
                    chunk_id=f"{doc_id}-{chunk_number:03d}",
                    text=" ".join(words[start:end]),
                )
            )
            if end == len(words):
                break
            start = end - overlap_words
            chunk_number += 1
    return chunks