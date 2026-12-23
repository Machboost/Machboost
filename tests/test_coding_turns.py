import unittest

from machboost.coding_turns import announces_work


class AnnouncementTests(unittest.TestCase):
    def test_promises_without_a_tool_call_are_noticed(self):
        for reply in (
            "The folder has tests. I will now search for the cause.",
            "I’ll add the option.\n```python\nx = 1\n```",
            "Let's start by listing the files.",
            "Next, I need to run the tests.",
        ):
            with self.subTest(reply=reply):
                self.assertTrue(announces_work(reply, acted=False))

    def test_answers_are_left_alone(self):
        for reply in (
            "The function returns a list.",
            "Fixed both bugs. Let me know if you want more tests.",
            "Use this:\n```python\n# now I am a comment, let's go\n```",
        ):
            with self.subTest(reply=reply):
                self.assertFalse(announces_work(reply, acted=False))

    def test_a_report_of_finished_work_is_not_a_promise(self):
        report = "I said I will fix it. " + "The cart now multiplies the quantity. " * 12
        self.assertFalse(announces_work(report, acted=True))
        self.assertTrue(announces_work(report + "Now I will run the tests.", acted=True))


if __name__ == "__main__":
    unittest.main()
