import re

from .cleaner import TextCleaner


class TextChunker:
    """Progressive text chunker: short first chunk for low TTFB, larger subsequent chunks."""

    _SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?…])\s+")
    _CLAUSE_SPLIT_RE = re.compile(r"(?<=[,;:])\s+")

    @classmethod
    def _split_long_text(cls, text: str, max_len: int) -> list[str]:
        """Recursively break text exceeding max_len by sentence, clause, word, then hard slice."""
        if len(text) <= max_len:
            return [text]

        for pattern in (
            cls._SENTENCE_SPLIT_RE, 
            cls._CLAUSE_SPLIT_RE, 
        ):
            parts = [p.strip() for p in pattern.split(text) if p.strip()]
            if len(parts) > 1:
                units: list[str] = []
                for part in parts:
                    units.extend(cls._split_long_text(part, max_len))
                return units

        # return if not find best place for split
        return [text]

    
    @classmethod
    def split(  cls, 
                text: str, 
                first_chunk_chars: int = 180, 
                max_chunk_chars: int = 700
        ) -> list[str]:

        """Clean text and split it into progressive chunks."""
        cleaned = TextCleaner.clean_text(text)
        if not cleaned:
            return []

        chunks: list[str] = []
        current = ""

        for para in re.split(r"\n+", cleaned):
            limit = first_chunk_chars if not chunks else max_chunk_chars
            for idx, unit in enumerate(cls._split_long_text(para, limit)):
                sep = "\n\n" if idx == 0 else " "
                limit = first_chunk_chars if not chunks else max_chunk_chars

                if not current:
                    current = unit
                elif len(current) + len(sep) + len(unit) <= limit:
                    current = f"{current}{sep}{unit}"
                else:
                    chunks.append(current)
                    current = unit

        if current:
            chunks.append(current)

        return chunks
