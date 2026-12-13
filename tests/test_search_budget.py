"""规划搜索的预算分配和停止判定。"""
import unittest

from rcpp_core.search_budget import low_yield_stop, proposal_limit


def scored(reduction):
    return {"evaluated": True, "review": {"gap_reduction": reduction}}


class SearchBudgetTest(unittest.TestCase):
    def test_first_score_and_remaining_quota(self):
        self.assertEqual(proposal_limit(12, 4, 0), 12)
        self.assertEqual(proposal_limit(6, 2, 0), 6)
        self.assertEqual(proposal_limit(9, 3, 1), 4)
        self.assertEqual(proposal_limit(7, 2, 2), 5)
        self.assertEqual(proposal_limit(3, 1, 3), 3)
        self.assertEqual(proposal_limit(1, 3, 1), 1)

    def test_review_only_counts_scored_layouts(self):
        self.assertEqual(low_yield_stop([], scored(0)), "")
        self.assertEqual(low_yield_stop([scored(0)], {"evaluated": False}), "")
        self.assertEqual(low_yield_stop([scored(0), {"evaluated": False}], scored(0)), "quality_plateau")

    def test_gain_resets_plateau_and_allows_recovery(self):
        trace = []
        for change in (0, 0.01, 0, 0.02):
            row = scored(change)
            self.assertEqual(low_yield_stop(trace, row), "")
            trace.append(row)

    def test_proposal_limit_requires_unscored_exhaustion(self):
        row = {"evaluated": False, "candidate_budget_exhausted": True, "usage": {"model_calls": 4}}
        self.assertEqual(low_yield_stop([], row), "")
        self.assertEqual(low_yield_stop([], dict(row, proposal_call_limit=5)), "")
        self.assertEqual(low_yield_stop([], dict(row, proposal_call_limit=4)), "proposal_call_limit")
        self.assertEqual(low_yield_stop([], dict(row, proposal_call_limit=4, **scored(0.01))), "")


if __name__ == "__main__":
    unittest.main()
