import unittest

import torch
from torch import nn

from rl.lora_torch import LoRALinear
from rl.shared_pool import CacheRegistry, base_sha256, optimizer_summary, parameter_isolation


class Adapter(nn.Module):
    def __init__(self):
        super().__init__()
        self.lora_A = nn.Parameter(torch.ones(1, 2))
        self.lora_B = nn.Parameter(torch.zeros(1, 1))


class Tiny(nn.Module):
    def __init__(self, adapter=True):
        super().__init__()
        self.base = nn.Parameter(torch.ones(2, 2), requires_grad=False)
        if adapter:
            self.q_proj = Adapter()


class FakeCache:
    def __init__(self, key, value):
        self.cache = ((key, value),)

    def to_legacy_cache(self):
        return self.cache


class IsolationTests(unittest.TestCase):
    def test_lora_wrapper_does_not_change_base_value_digest(self):
        class Projection(nn.Module):
            def __init__(self, wrapped):
                super().__init__()
                base = nn.Linear(2, 2, bias=False)
                with torch.no_grad():
                    base.weight.copy_(torch.arange(4.).reshape(2, 2))
                self.q_proj = (LoRALinear(base, torch.ones(1, 2), torch.zeros(2, 1), 1.)
                               if wrapped else base)

        plain, wrapped = Projection(False), Projection(True)
        self.assertEqual(base_sha256(plain), base_sha256(wrapped))
        with torch.no_grad():
            wrapped.q_proj.base.weight.add_(1.)
        self.assertNotEqual(base_sha256(plain), base_sha256(wrapped))

    def test_parameter_and_optimizer_ownership_is_checked_not_named(self):
        online, actor, learner = Tiny(False), Tiny(), Tiny()
        optimizer = torch.optim.AdamW(
            [p for p in learner.parameters() if p.requires_grad], lr=1e-3)
        audit = parameter_isolation(online, actor, learner, optimizer)
        self.assertTrue(audit["independent_base_storage"])
        self.assertTrue(audit["independent_base_objects"])
        self.assertTrue(audit["optimizer_matches_learner_lora"])
        self.assertTrue(audit["optimizer_excludes_online_and_actor"])
        actor.base = learner.base
        shared = parameter_isolation(online, actor, learner, optimizer)
        self.assertFalse(shared["independent_base_storage"])
        self.assertFalse(shared["independent_base_objects"])

    def test_optimizer_state_belongs_only_to_learner_lora(self):
        learner = Tiny()
        params = [p for p in learner.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(params, lr=1e-3)
        sum(p.sum() for p in params).backward()
        optimizer.step()
        summary = optimizer_summary(optimizer)
        self.assertEqual(summary["state_entries"], len(params))
        self.assertEqual(summary["steps"], [1])
        self.assertGreater(summary["state_tensor_bytes"], 0)
        self.assertFalse(learner.base.requires_grad)

    def test_same_numeric_address_on_different_devices_is_not_sharing(self):
        class Storage:
            @staticmethod
            def data_ptr():
                return 12345

        class Tensor:
            dtype = torch.float32
            shape = (1, 1, 2, 3)

            def __init__(self, device):
                self.device = device

            @staticmethod
            def untyped_storage():
                return Storage()

            @staticmethod
            def numel():
                return 6

            @staticmethod
            def element_size():
                return 4

        registry = CacheRegistry()
        cpu = FakeCache(Tensor("cpu"), Tensor("cpu"))
        mps = FakeCache(Tensor("mps:0"), Tensor("mps:0"))
        cpu_id = registry.register("cpu", cpu)
        mps_id = registry.register("mps", mps)
        self.assertEqual(registry.active_count(), 2)
        with self.assertRaisesRegex(RuntimeError, "shared"):
            registry.register("cpu-alias", FakeCache(Tensor("cpu"), Tensor("cpu")))
        registry.release(cpu_id, cpu)
        registry.release(mps_id, mps)

    def test_live_kv_tensor_and_storage_overlap_is_rejected_and_released(self):
        registry = CacheRegistry()
        first = FakeCache(torch.ones(1, 1, 2, 3), torch.ones(1, 1, 2, 3))
        second = FakeCache(torch.ones(1, 1, 4, 3), torch.ones(1, 1, 4, 3))
        first_id = registry.register("request-a", first)
        second_id = registry.register("request-b", second)
        self.assertEqual(registry.active_count(), 2)
        with self.assertRaisesRegex(RuntimeError, "shared"):
            registry.register("bad", FakeCache(*first.cache[0]))
        released = registry.release(first_id, first)
        self.assertEqual(released["final_sequence_lengths"], [2, 2])
        self.assertEqual(released["active_after"], 1)
        registry.release(second_id, second)
        self.assertEqual(registry.active_count(), 0)
        self.assertEqual(len(registry.observations), 2)


if __name__ == "__main__":
    unittest.main()
