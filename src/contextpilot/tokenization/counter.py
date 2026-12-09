import tiktoken


class TokenCounter:
    def __init__(self, encoding_name: str = "cl100k_base"):
        self.encoding_name = encoding_name
        self.encoding = tiktoken.get_encoding(encoding_name)

    def count(self, text: str) -> int:
        return len(self.encoding.encode(text, disallowed_special=()))

    def reduction_percent(self, original: str, optimized: str) -> float:
        before = self.count(original)
        after = self.count(optimized)
        return 100 * (before - after) / before if before else 0.0
