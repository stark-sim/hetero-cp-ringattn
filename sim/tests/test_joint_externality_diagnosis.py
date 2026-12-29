"""A1 diagnosis: minimal reproducible counterexamples for the externality terms.

These call the REAL cost.py functions (_externality, _opportunity_cost, _risk)
on hand-built minimal inputs so the claimed pathologies are demonstrated by
numbers, not inferred from source. Each test encodes one diagnosis claim.
"""

from __future__ import annotations

import unittest

from sim.joint.cost import _externality, _opportunity_cost, _risk


def _cand(devices, finish, first_token, action="standalone", feasible=True):
    return {
        "feasible": feasible,
        "plan": {"action": action, "devices": list(devices)},
        "estimate": {
            "terms": {"finish_ms": float(finish)},
            "per_device": {d: {"first_token_ms": float(first_token)} for d in devices},
        },
    }


def _entry(task_id, arrival, candidates, slo=None, deadline=None):
    task = {"task_id": task_id, "arrival_ms": int(arrival), "max_output_tokens": 8}
    if slo is not None:
        task["slo_ttft_ms"] = float(slo)
    if deadline is not None:
        task["deadline_ms"] = float(deadline)
    return {"task_id": task_id, "task": task, "candidates": candidates}


class ExternalityDiagnosis(unittest.TestCase):
    def test_A_count_externality_scales_linearly_with_queue(self):
        """Claim A: count mode charges busy_ms x waiting -> N-fold over-count.

        A single busy window of 100 ms on dev-x is imposed ONCE, but count mode
        multiplies it by the number of queued tasks, so the shadow cost grows
        linearly (100, 200, 300 ...) even though the physical contention is one
        window draining serially.
        """
        per_device = {"dev-x": {"busy_ms": 100.0}}
        costs = []
        for n in (1, 2, 3):
            params = {}
            c = _externality(None, None, per_device, {"dev-x": n}, params)
            costs.append(c)
        self.assertEqual(costs, [100.0, 200.0, 300.0])  # exactly linear in N

    def test_B_count_ignores_substitutability_opportunity_captures_it(self):
        """Claim B: a waiting task with an idle alternative device is still
        charged by count mode, but opportunity mode sees it can switch -> ~0.
        """
        # Waiting task can run on dev-x (busy) OR dev-y (idle alternative).
        waiting = _entry("w", 0, [_cand(["dev-x"], 50, 10), _cand(["dev-y"], 55, 12)])
        per_device = {"dev-x": {"busy_ms": 100.0}}
        # count mode: charges because w lists dev-x among required devices.
        count_cost = _externality(None, None, per_device, {"dev-x": 1}, {})
        self.assertEqual(count_cost, 100.0)
        # opportunity mode: w's best alternative (dev-y) avoids the busy device,
        # so the marginal added cost is ~0 (only the tiny dev-y finish delta).
        opp_cost = _opportunity_cost(per_device, [waiting], 0, {})
        self.assertLess(opp_cost, count_cost)
        self.assertLess(opp_cost, 10.0)  # near-zero: substitution available

    def test_B2_opportunity_charges_full_when_no_substitute(self):
        """Control for B: when the waiting task ONLY fits the busy device, the
        opportunity cost is the full marginal delay (mechanism is not trivially
        zero -- it responds to substitutability)."""
        waiting = _entry("w", 0, [_cand(["dev-x"], 50, 10)])  # no alternative
        per_device = {"dev-x": {"busy_ms": 100.0}}
        opp_cost = _opportunity_cost(per_device, [waiting], 0, {})
        self.assertGreaterEqual(opp_cost, 90.0)  # ~ full busy window imposed

    def test_C_lambda_zero_makes_count_and_opportunity_identical(self):
        """Claim C: the frozen policy uses lam=0, so score = finish + mu*risk and
        the externality term vanishes -> count and opportunity arms MUST produce
        identical scores. The 'identical decisions' holdout result is therefore a
        degenerate artifact of lam=0, not evidence the mechanisms agree."""
        # Use a SUBSTITUTABLE waiting task (idle alternative dev-y): this is where
        # count and opportunity genuinely differ. For a single non-substitutable
        # task both charge the full busy window and agree, so divergence must be
        # demonstrated on the substitutable case.
        sub = _entry("w", 0, [_cand(["dev-x"], 50, 10), _cand(["dev-y"], 55, 12)])
        per_device = {"dev-x": {"busy_ms": 100.0}}
        ext_count = _externality(None, None, per_device, {"dev-x": 1}, {})
        ext_opp = _opportunity_cost(per_device, [sub], 0, {})
        finish, mu, risk = 50.0, 0.5, 0.0
        # Under lam=0 the externality term is zeroed -> identical scores.
        self.assertEqual(finish + 0.0 * ext_count + mu * risk,
                         finish + 0.0 * ext_opp + mu * risk)
        # ...but the raw terms differ, and lam>0 exposes the difference, proving
        # the mechanisms are NOT the same and the holdout tie was a lam=0 artifact.
        self.assertEqual(ext_count, 100.0)   # ignores the dev-y substitute
        self.assertLess(ext_opp, 10.0)       # sees the substitute -> ~0
        self.assertNotEqual(finish + 1.0 * ext_count, finish + 1.0 * ext_opp)

    def test_D_risk_double_counts_own_lateness_on_top_of_finish(self):
        """Claim D: a task whose predicted TTFT already exceeds its SLO is
        penalised twice -- once via finish_ms in the score and again via the
        risk slo_ttft_over term -- so tight-SLO tasks are over-weighted by mu."""
        task = {"task_id": "t", "arrival_ms": 0, "slo_ttft_ms": 50.0,
                "max_output_tokens": 8}
        plan = {"action": "standalone", "devices": ["dev-x"]}
        terms = {"comm_ms": 0.0, "finish_ms": 120.0}
        per_device = {"dev-x": {"first_token_ms": 80.0}}  # TTFT=80 > SLO=50
        params = {}
        risk = _risk(task, plan, None, terms, params, None, per_device, now_ms=0)
        self.assertEqual(risk, 30.0)  # 80 - 50, charged AGAIN beyond finish_ms=120

    def test_E_opportunity_sum_overcounts_shared_window(self):
        """Claim E (the core over-count): K non-substitutable tasks waiting on the
        SAME busy device each contribute their full marginal delay and are SUMMED,
        so opportunity externality also grows ~linearly in K even though the busy
        window is imposed once and drains serially."""
        per_device = {"dev-x": {"busy_ms": 100.0}}
        totals = []
        for k in (1, 2, 3):
            waiting = [_entry("w%d" % i, 0, [_cand(["dev-x"], 50, 10)]) for i in range(k)]
            totals.append(_opportunity_cost(per_device, waiting, 0, {}))
        # strictly increasing and roughly linear -> over-count for a single window
        self.assertLess(totals[0], totals[1])
        self.assertLess(totals[1], totals[2])
        self.assertAlmostEqual(totals[2], 2 * totals[1] - totals[0], delta=1.0)


if __name__ == "__main__":
    unittest.main()
