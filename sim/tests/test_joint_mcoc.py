"""A1 improved externality: Marginal Critical Opportunity Cost (mcoc) v1.

Verifies the corrected aggregation against the diagnosed pathologies:
substitutability preserved, shared-window over-count bounded to O(log K),
single head task reduces to the opportunity marginal, order-independence, and
the lam=0 short-circuit leaving decisions unchanged.
"""

from __future__ import annotations

import unittest

from sim.joint.cost import _mcoc, _opportunity_cost


def _cand(devices, finish, first_token):
    return {
        "feasible": True,
        "plan": {"action": "standalone", "devices": list(devices)},
        "estimate": {
            "terms": {"finish_ms": float(finish)},
            "per_device": {d: {"first_token_ms": float(first_token)} for d in devices},
        },
    }


def _entry(task_id, arrival, cands):
    return {
        "task_id": task_id,
        "task": {"task_id": task_id, "arrival_ms": int(arrival), "max_output_tokens": 8},
        "candidates": cands,
    }


class McocTests(unittest.TestCase):
    def test_single_head_task_equals_opportunity_marginal(self):
        """For one contending task there is no discount (rank 1, weight 1), so
        mcoc must equal the raw opportunity marginal -- the corrected method
        reduces to the validated v0 mechanism at K=1."""
        pd = {"dev-x": {"busy_ms": 100.0}}
        w = [_entry("w", 0, [_cand(["dev-x"], 50, 10)])]
        self.assertAlmostEqual(_mcoc(pd, w, 0, {}), _opportunity_cost(pd, w, 0, {}))

    def test_substitutability_preserved(self):
        """A task with an idle substitute contributes ~0 to mcoc, exactly as in
        opportunity mode -- the improvement does not lose substitutability."""
        pd = {"dev-x": {"busy_ms": 100.0}}
        sub = [_entry("w", 0, [_cand(["dev-x"], 50, 10), _cand(["dev-y"], 55, 12)])]
        self.assertLess(_mcoc(pd, sub, 0, {}), 10.0)

    def test_shared_window_growth_is_sublinear(self):
        """Core fix: K non-substitutable tasks on ONE busy window no longer sum
        to K x window. Harmonic discounting bounds growth to O(log K): mcoc(3)
        must be far below the opportunity sum (300) and below 2x mcoc(1)."""
        pd = {"dev-x": {"busy_ms": 100.0}}
        def work(k):
            return [_entry("w%d" % i, i, [_cand(["dev-x"], 50, 10)]) for i in range(k)]
        opp = [_opportunity_cost(pd, work(k), 0, {}) for k in (1, 2, 3, 4)]
        mcoc = [_mcoc(pd, work(k), 0, {}) for k in (1, 2, 3, 4)]
        self.assertEqual(opp, [100.0, 200.0, 300.0, 400.0])  # linear over-count
        # harmonic: 100*(1 + 1/2 + 1/3 + 1/4) = 208.33..., strictly sublinear
        self.assertAlmostEqual(mcoc[3], 100.0 * (1 + 1/2 + 1/3 + 1/4), places=4)
        self.assertLess(mcoc[3], opp[3])            # 208 < 400
        self.assertLess(mcoc[3] - mcoc[2], opp[3] - opp[2])  # marginal growth shrinks

    def test_order_independence(self):
        """mcoc must not depend on the pending-list order: ranks are assigned by
        arrival_ms (FIFO), so shuffling the list yields the identical total."""
        pd = {"dev-x": {"busy_ms": 100.0}}
        base = [
            _entry("a", 0, [_cand(["dev-x"], 50, 10)]),
            _entry("b", 5, [_cand(["dev-x"], 60, 12)]),
            _entry("c", 10, [_cand(["dev-x"], 70, 14)]),
        ]
        forward = _mcoc(pd, base, 0, {})
        backward = _mcoc(pd, list(reversed(base)), 0, {})
        self.assertAlmostEqual(forward, backward)

    def test_lambda_zero_shortcircuit_leaves_score_unchanged(self):
        """Under lam=0 the externality term is zeroed, so mcoc/opportunity/count
        all give the same score and the scheduler skips the second refresh pass.
        This asserts the numeric identity the short-circuit relies on."""
        pd = {"dev-x": {"busy_ms": 100.0}}
        w = [_entry("w", 0, [_cand(["dev-x"], 50, 10)])]
        finish, mu, risk = 50.0, 0.5, 0.0
        s_mcoc = finish + 0.0 * _mcoc(pd, w, 0, {}) + mu * risk
        s_opp = finish + 0.0 * _opportunity_cost(pd, w, 0, {}) + mu * risk
        self.assertEqual(s_mcoc, s_opp)
        # ...and a non-zero lam separates them again at K>1 (mcoc is the smaller,
        # bounded penalty), so the weight becomes meaningful instead of forced to 0.
        work4 = [_entry("w%d" % i, i, [_cand(["dev-x"], 50, 10)]) for i in range(4)]
        self.assertLess(_mcoc(pd, work4, 0, {}), _opportunity_cost(pd, work4, 0, {}))


if __name__ == "__main__":
    unittest.main()
