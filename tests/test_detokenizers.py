import threading
import unittest

from machboost.detokenizers import SharedVocabularySource, new_detokenizer


class CountingDetokenizer:
    """Behaves like mlx-lm's: a large shared table, and state replaced by reset()."""

    def __init__(self) -> None:
        self.table = ["a", "b", "c"]
        self.reset()

    def reset(self) -> None:
        self.tokens: list[int] = []
        self.text = ""

    def add_token(self, token: int) -> None:
        self.tokens.append(token)
        self.text += self.table[token]


def build(tokenizer):
    return tokenizer.detokenizer


class CountingTokenizer:
    def __init__(self) -> None:
        self.built = 0

    @property
    def detokenizer(self) -> CountingDetokenizer:
        self.built += 1
        return CountingDetokenizer()


class SlottedTokenizer(CountingTokenizer):
    """Equal to nothing it can be stored under, as some tokenizers are."""

    __hash__ = None  # type: ignore[assignment]


class SharedVocabularySourceTests(unittest.TestCase):
    def test_builds_once_and_shares_only_the_table(self) -> None:
        source, tokenizer = SharedVocabularySource(), CountingTokenizer()
        first, second = source.new(tokenizer, build), source.new(tokenizer, build)
        first.add_token(0)
        second.add_token(1)
        first.add_token(2)
        self.assertEqual((first.text, second.text), ("ac", "b"))
        self.assertEqual((first.tokens, second.tokens), ([0, 2], [1]))
        self.assertIs(first.table, second.table)
        self.assertEqual(tokenizer.built, 1)

    def test_a_used_decoder_does_not_leak_into_the_next(self) -> None:
        source, tokenizer = SharedVocabularySource(), CountingTokenizer()
        source.new(tokenizer, build).add_token(0)
        self.assertEqual(source.new(tokenizer, build).text, "")

    def test_each_tokenizer_has_its_own(self) -> None:
        source = SharedVocabularySource()
        one, two = CountingTokenizer(), CountingTokenizer()
        self.assertIsNot(source.new(one, build).table, source.new(two, build).table)

    def test_requests_that_arrive_together_build_it_once(self) -> None:
        source, tokenizer = SharedVocabularySource(), CountingTokenizer()
        threads = [threading.Thread(target=source.new, args=(tokenizer, build)) for _ in range(16)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        self.assertEqual(tokenizer.built, 1)

    def test_a_tokenizer_that_cannot_be_a_key_still_works(self) -> None:
        source, tokenizer = SharedVocabularySource(), SlottedTokenizer()
        source.new(tokenizer, build).add_token(0)
        self.assertEqual(source.new(tokenizer, build).text, "")

    def test_a_tokenizer_without_a_decoder_says_so(self) -> None:
        with self.assertRaises(AttributeError):
            new_detokenizer(object())


if __name__ == "__main__":
    unittest.main()
