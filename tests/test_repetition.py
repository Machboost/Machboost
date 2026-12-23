from pathlib import Path
import unittest

from machboost.repetition import RepetitionGuard, is_looping

LOOP = "If `items` was `[(10, 3)]`, subtotal = 230.\nWait, 210.0...\n"


class RepetitionTests(unittest.TestCase):
    def test_a_loop_is_noticed_early(self):
        guard = RepetitionGuard()
        guard.feed("Some real thinking first. " * 3)
        fed = 0
        for character in LOOP * 60:
            fed += 1
            if guard.feed(character):
                break
        self.assertLess(fed, 2_000)

    def test_ordinary_text_is_left_alone(self):
        for text in (
            Path(__file__).read_text(encoding="utf-8"),
            "-" * 4_000,
            "\n" * 4_000,
            "\n".join(f"LIMIT_{index} = {index}" for index in range(400)),
            LOOP * 3,
        ):
            self.assertFalse(is_looping(text[-4_000:]))


if __name__ == "__main__":
    unittest.main()
