import threading
import unittest

from experiments.bench.elastic import Controller, RemoteFailure


class FakeWorker:
    def __init__(self, name, fail=False):
        self.name = name
        self._lock = threading.Lock()
        self.fail = fail
        self.calls = []

    def run(self, request, attempt_id, crash_after_tokens=0):
        self.calls.append((request["request_id"], attempt_id, crash_after_tokens))
        if self.fail or crash_after_tokens:
            self.fail = False
            raise RemoteFailure("synthetic EOF")
        return dict(output_ids=[11, 12], remote_service_ms=20.0,
                    remote_decode_after_first_ms=10.0)


def request(name="r", budget=2):
    return dict(request_id=name, input_ids=[1, 2, 3], max_output_tokens=budget)


class ControllerTests(unittest.TestCase):
    def setUp(self):
        self.white = FakeWorker("white")
        self.laptop = FakeWorker("laptop")
        self.controller = Controller(
            {"white": self.white, "laptop": self.laptop}, 32)

    def test_failure_releases_and_reassigns_same_logical_request(self):
        self.white.fail = True
        result = self.controller.execute(
            request(), ["white", "laptop"], crash_after_tokens=1)
        self.assertEqual("finished", result["status"])
        self.assertEqual("laptop", result["device"])
        self.assertEqual("failed", result["attempts"][0]["status"])
        self.assertEqual(1, self.white.calls[0][2])
        self.assertEqual(0, self.laptop.calls[0][2])
        self.assertEqual({"white": 0, "laptop": 0}, self.controller.occupancy)
        kinds = [e["event"] for e in self.controller.events]
        self.assertIn("failed", kinds)
        self.assertEqual(2, kinds.count("release"))

    def test_dedupe_returns_original_result_without_second_execution(self):
        first = self.controller.execute(request(), ["white"])
        second = self.controller.execute(request(), ["white"])
        self.assertEqual(first["attempt_id"], second["attempt_id"])
        self.assertTrue(second["deduplicated"])
        self.assertEqual(1, len(self.white.calls))

    def test_concurrent_duplicate_waits_for_original(self):
        barrier = threading.Barrier(2)

        def invoke():
            barrier.wait()
            return self.controller.execute(request(), ["white"])

        thread = threading.Thread(target=invoke)
        thread.start()
        other = invoke()
        thread.join()
        self.assertTrue(other["deduplicated"] or
                        any(e["event"] == "deduplicated" for e in self.controller.events))
        self.assertEqual(1, len(self.white.calls))

    def test_contended_request_waits_for_exclusive_worker(self):
        entered = threading.Event()
        unblock = threading.Event()
        original_run = self.white.run
        started = []

        def blocking_run(req, attempt_id, crash_after_tokens=0):
            started.append(attempt_id)
            entered.set()
            self.assertTrue(unblock.wait(2))
            return original_run(req, attempt_id, crash_after_tokens)

        self.white.run = blocking_run
        first = threading.Thread(
            target=self.controller.execute, args=(request("first"), ["white"]))
        second = threading.Thread(
            target=self.controller.execute, args=(request("second"), ["white"]))
        first.start()
        self.assertTrue(entered.wait(1))
        second.start()
        self.assertEqual(1, len(started))
        self.assertEqual(0, len(self.white.calls))
        unblock.set()
        first.join()
        second.join()
        self.assertEqual(2, len(self.white.calls))
        self.assertEqual({"white": 0, "laptop": 0}, self.controller.occupancy)

    def test_permanent_rejection_never_sends_or_acquires(self):
        result = self.controller.execute(request(budget=31), ["white"])
        self.assertEqual("rejected", result["status"])
        self.assertEqual([], self.white.calls)
        self.assertEqual({"white": 0, "laptop": 0}, self.controller.occupancy)
        self.assertEqual(
            ["arrival", "rejected", "release"],
            [e["event"] for e in self.controller.events])

    def test_success_has_mac_lifecycle_and_remote_duration_separate(self):
        result = self.controller.execute(request(), ["white"])
        kinds = [e["event"] for e in self.controller.events]
        self.assertEqual(["arrival", "acquire", "finish", "release"], kinds)
        self.assertEqual(20.0, result["remote_service_ms"])
        for event in self.controller.events:
            self.assertIn("controller_monotonic_ms", event)


if __name__ == "__main__":
    unittest.main()
