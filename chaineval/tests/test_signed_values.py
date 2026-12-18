"""Exercise the evaluator's numeric path without loading text models."""
import ast
from collections import Counter
import math
from pathlib import Path
import re
from typing import Any, Dict, List, Optional, Tuple
import unittest

import numpy as np


def load_numeric_scoring():
    path = Path(__file__).resolve().parents[1] / "evaluate_predictions.py"
    module = ast.parse(path.read_text(encoding="utf-8"))
    functions = {
        "_signed_numbers", "parse_numeric_value", "extract_final_value",
        "split_trace_into_steps", "build_value_match_mask", "score_trace",
        "bag_of_words_cosine",
    }
    constants = {"VALUE_REL_TOL", "FINAL_REL_TOL", "ALIGN_THRESHOLD"}
    body = [
        node for node in module.body
        if (isinstance(node, ast.FunctionDef) and node.name in functions)
        or (isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name)
            and node.targets[0].id in constants)
    ]
    from types import SimpleNamespace

    # A fixed semantic alignment isolates how the real scorer weights numbers.
    metric = SimpleNamespace(fmeasure=0.0)
    scope = dict(globals(), EMBEDDER=SimpleNamespace(encode=lambda steps: steps),
                 pairwise_cosine=lambda a, b: np.ones((len(a), len(b))),
                 ROUGE=SimpleNamespace(score=lambda *_: dict(rouge2=metric, rougeL=metric,
                                                              rougeLsum=metric)),
                 compute_bert_score=lambda *_: 0.0)
    exec(compile(ast.Module(body=body, type_ignores=[]), str(path), "exec"), scope)
    return scope


NUMERIC = load_numeric_scoring()


class SignedAmountsTest(unittest.TestCase):
    def test_signed_extraction(self):
        cases = [
            ("Answer: -$12.50", -12.5),
            ("Answer: $-12.50", -12.5),
            ("Final answer: USD −12.50", -12.5),
            ("Cash flow = -1,250.25", -1250.25),
            ("Delta = − USD 2.5 million", -2500000.0),
            ("Delta = USD -2.5 million", -2500000.0),
            ("The total was -12.50", -12.5),
            ("Answer: +12.50", 12.5),
            ("Answer: - 12.50", -12.5),
            ("Amount = $−1,000", -1000),
            ("Amount = $ +1,000", 1000),
            ("Answer: −5%", -5),
            ("Cash flow = -0.00", 0),
            ("Total = 5 − 10 = -5", -5),
            ("Total = 150% - 20%", 150),
            ("Total = (150) - 20", 20),
            ("Last amount $5 followed by $-5.00", -5),
            ("$23 - $50", 50),
            ("Answer: in 2024, expected -50.00", -50),
            ("Step text, balance = -3.25 thousand", -3250),
            ("Balance = 12.50; answer: $−13.40", -13.4),
            ("Sensitivity = -0.04 Answer: -$465.25", -465.25),
            ("Sensitivity = 0.04 Answer: $465.25", 465.25),
            ("Answer: 10.125 million", 10125000.0),
            ("Yield = -0.04641", -0.04641),
            ("d2 = d1 − σ√T ≈ -0.6434", -0.6434),
            ("FV = D × [((1 + r)^n − 1) / r]", None),
            ("Bands: - 0–5 = Low - 6–8 = Medium - 9+ = High", None),
            ("Check conditional escalation: - volume > 25k → No → +0", 25),
        ]
        for line, expected in cases:
            with self.subTest(line=line):
                self.assertEqual(NUMERIC["extract_final_value"](line), expected)

    def test_direct_parser(self):
        for line, expected in [
            ("$−1,000", -1000), ("− USD 2.5 million", -2500000),
            ("USD +1,200.50", 1200.5), ("Answer: - 8.00", -8),
            ("Revenue 2 thousand", 2000), ("Neither date nor amount", None),
        ]:
            with self.subTest(line=line):
                self.assertEqual(NUMERIC["parse_numeric_value"](line), expected)

    def test_unsigned_fallback(self):
        examples = [("End value = 42", 42), ("Delta = 0", 0),
                    ("Balance = USD 1,200.50", 1200.5),
                    ("Revenue = 4.5 billion", 4_500_000_000),
                    ("6", None), ("No amount stated", None)]
        for line, expected in examples:
            with self.subTest(line=line):
                self.assertEqual(NUMERIC["extract_final_value"](line), expected)

    def test_final_and_step_scores(self):
        reference = "Step 1: Interim loss = -$50.00\nStep 2: Answer: $-20.00"
        cases = [
            ("Step 1: Interim loss = $50.00\nStep 2: Answer: $-20.00", (0.5, 0.5, 1)),
            ("Step 1: Interim loss = -$50.00\nStep 2: Answer: $20.00", (0.5, 0.5, 0)),
            ("Step 1: Interim loss = USD −50.00\nStep 2: Answer: −$20.00", (1.0, 1.0, 1)),
        ]
        for prediction, expected in cases:
            with self.subTest(prediction=prediction):
                self.assertEqual(NUMERIC["score_trace"](reference, prediction)[:3], expected)


if __name__ == "__main__":
    unittest.main()
