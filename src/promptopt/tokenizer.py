from abc import ABC, abstractmethod

import tiktoken

from promptopt.schemas import TokenMetrics


class BaseTokenizer(ABC):
    """Abstract interface for tokenizer implementations"""

    @abstractmethod
    def count_tokens(self, text: str) -> int:
        """Return the number of tokens in the input text"""
        raise NotImplementedError

    def compare(self, original: str, optimized: str) -> TokenMetrics:
        """Compare token usage between two prompts"""
        return TokenMetrics(
            original_tokens=self.count_tokens(original),
            optimized_tokens=self.count_tokens(optimized),
        )


class TiktokenTokenizer(BaseTokenizer):
    """Tokenizer implementation using tiktoken"""

    def __init__(self, encoding_name: str = "o200k_base") -> None:
        self.encoding_name = encoding_name
        self.encoding = tiktoken.get_encoding(encoding_name)

    def encode(self, text: str) -> list[int]:
        """Convert text into token IDs"""
        return self.encoding.encode(text, disallowed_special=())

    def decode(self, tokens: list[int]) -> str:
        """Convert token IDs back into text"""
        return self.encoding.decode(tokens)

    def count_tokens(self, text: str) -> int:
        """Return number of tokens in text input"""
        return len(self.encode(text))
