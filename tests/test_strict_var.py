import unittest
from pickvar.adjudication import Evidence, adjudicate, strict_candidate


class TestStrictVAR(unittest.TestCase):
    def setUp(self):
        self.valid = Evidence(True, True, True, True, True)

    def test_missing_evidence(self):
        for field in Evidence.__dataclass_fields__:
            flags = dict(vars(self.valid))
            flags[field] = False
            self.assertEqual(adjudicate(1, .01, Evidence(**flags))["verdict"], "UNKNOWN")

    def test_invalid_numeric_inputs(self):
        for d, u, r in [(float("nan"), .01, 0), (0, 0, 0),
                         (0, -.01, 0), (0, float("inf"), 0),
                         (None, .01, 0), (0, .01, -.01)]:
            self.assertEqual(adjudicate(d, u, self.valid, r)["verdict"], "UNKNOWN")

    def test_bounded_decisions(self):
        for d, expected in [(.05, "IN"), (-.05, "OUT"), (.01, "CLOSE"), (0, "CLOSE")]:
            self.assertEqual(adjudicate(d, .02, self.valid)["verdict"], expected)

    def test_legacy_candidate_cannot_be_final(self):
        source = {"verdict": "IN", "spatial_verdict": "IN", "final": {"verdict": "IN"}}
        result = strict_candidate(source)
        self.assertEqual(result["verdict"], "UNKNOWN")
        self.assertEqual(result["final"]["verdict"], "UNKNOWN")
        self.assertEqual(result["spatial_verdict"], "UNKNOWN")
        self.assertEqual(result["candidate"]["verdict"], "IN")
        self.assertEqual(source["verdict"], "IN")


if __name__ == "__main__":
    unittest.main()
