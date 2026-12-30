import unittest

from backend.services.context_retrieval import PRSymbolExtractor


class PRSymbolExtractorTests(unittest.TestCase):
    def test_ignores_diff_markers_in_referenced_call_tokens(self):
        symbols = PRSymbolExtractor.extract_symbols(
            "sample.py",
            "process_item()\n(+\n+ truncated)()",
        )

        self.assertEqual(symbols["referenced"], {"process_item"})


if __name__ == "__main__":
    unittest.main()
