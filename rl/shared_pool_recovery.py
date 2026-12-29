"""020 S20-2 CPU RL worker with retry, checkpoint, and independent-process resume."""

from __future__ import annotations

import argparse
import gc
import json
import os
import time
from pathlib import Path

from rl import GROUP_SIZE, LR, MAX_NEW_TOKENS, TEMPERATURE, TOP_P, task
from rl.recovery import AcknowledgementFault, RecoveryLedger
from rl.resident import fingerprint, load_model, sync_adapter, update
from rl.shared_pool import (CacheRegistry, generate_rl, memory_snapshot, model_summary, now,
                            optimizer_summary)

PROTOCOL = "020-shared-pool-recovery-v1"


def wall_ms():
    return time.time() * 1000


class ExecutionBoundaryFault(RuntimeError):
    def __init__(self, boundary):
        super().__init__("synthetic %s boundary failure" % boundary)
        self.boundary = boundary


def injected_shared_fault(arm, batch, attempt):
    if arm != "recovered" or attempt != 0:
        return None
    return {0: "lease_ttl", 1: "before_execute", 2: "before_publish",
            3: "after_publish_unacked"}.get(batch)


class SharedRecoveryRunner:
    def __init__(self, arm, path, tokenizer, batches, held, seed, *, stop_after_two=False,
                 checkpoint=None):
        import torch
        from rl import lora_torch

        self.arm = arm
        self.path = Path(path)
        self.tokenizer = tokenizer
        self.batches = batches
        self.held = held
        self.seed = seed
        self.stop_after_two = stop_after_two
        self.start_wall_ms = wall_ms()
        self.registry = CacheRegistry()
        self.resume_info = None
        self.prior_train_ms = 0.
        load_start = now()
        self.learner = load_model(path, "cpu", seed)
        self.actor = load_model(path, "cpu", seed)
        self.params = lora_torch.lora_parameters(self.learner)
        self.optimizer = torch.optim.AdamW(self.params, lr=LR, weight_decay=0.)
        self.quota = {"rollout": 0, "learner": 0}
        self.active_lease = None
        self.begin = now()
        if checkpoint is None:
            self.version = 0
            self.ledger = RecoveryLedger()
            self.events = []
            self.records = []
            self.publications = []
            self.quality = []
            self.ready = []
            self.next_batch = 0
            self.lease_counter = 0
            self.executed_samples = 0
            self.unpublished_samples = 0
            self.preexecute_failures = 0
            self.initial = fingerprint(self.learner)
            if fingerprint(self.actor) != self.initial:
                raise RuntimeError("initial actor/learner adapter mismatch")
            self.initial_models = {name: model_summary(model) for name, model in
                                   (("actor", self.actor), ("learner", self.learner))}
            self.load_ms = now() - load_start
            self.memory = []
            self.record_quality(0)
            self.begin = now()
            self.emit("process_start", arm=arm)
        else:
            self.version = checkpoint["version"]
            self.ledger = RecoveryLedger.from_dict(checkpoint["ledger"])
            self.events = checkpoint["events"]
            self.records = checkpoint["records"]
            self.publications = checkpoint["publications"]
            self.quality = checkpoint["quality"]
            self.ready = checkpoint["ready"]
            self.next_batch = checkpoint["next_batch"]
            self.lease_counter = checkpoint["lease_counter"]
            self.executed_samples = checkpoint["executed_samples"]
            self.unpublished_samples = checkpoint["unpublished_samples"]
            self.preexecute_failures = checkpoint["preexecute_failures"]
            self.prior_train_ms = checkpoint["train_window_ms"]
            self.initial = checkpoint["initial"]
            self.initial_models = checkpoint["initial_models"]
            self.memory = checkpoint["memory"]
            with torch.no_grad():
                for name, value in checkpoint["adapter"].items():
                    self.learner.get_parameter(name).copy_(value.to(self.learner.device))
            self.optimizer.load_state_dict(checkpoint["optimizer"])
            if fingerprint(self.learner) != checkpoint["adapter_sha256"]:
                raise RuntimeError("checkpoint adapter fingerprint mismatch")
            steps = {int(self.optimizer.state[p]["step"].item())
                     for p in self.params if p in self.optimizer.state}
            if self.version and steps != {self.version}:
                raise RuntimeError("checkpoint optimizer/version mismatch")
            sync_adapter(self.learner, self.actor)
            self.load_ms = now() - load_start
            self.resume_info = dict(
                checkpoint_pid=checkpoint["pid"], resume_pid=os.getpid(),
                checkpoint_wall_ms=checkpoint["checkpoint_wall_ms"],
                resume_start_wall_ms=self.start_wall_ms, resume_ready_wall_ms=wall_ms(),
                recovery_window_ms=wall_ms() - checkpoint["checkpoint_wall_ms"],
                resume_load_ms=self.load_ms, checkpoint_executed_samples=self.executed_samples,
                restored_ready_batches=[item["batch"] for item in self.ready],
                restored_ready_attempt_ids=[item["attempt_id"] for item in self.ready],
                restored_ready_sample_ids=[sid for item in self.ready for sid in item["sample_ids"]],
                checkpoint_adapter_sha256=checkpoint["adapter_sha256"],
                restored_adapter_sha256=fingerprint(self.learner),
                restored_optimizer_steps=sorted(steps), restored_version=self.version,
            )
            self.emit("process_resume", next_batch=self.next_batch, **self.resume_info)
            for item in self.ready:
                self.emit("ready_queue_restore", batch=item["batch"], attempt_id=item["attempt_id"],
                          sample_ids=item["sample_ids"], regenerated=False)
        self.checkpoint_wall_ms = None
        self.memory_point("process_ready")

    def emit(self, kind, **fields):
        event = dict(seq=len(self.events), kind=kind, observed_ms=now() - self.begin,
                     wall_ms=wall_ms(), pid=os.getpid())
        event.update(fields)
        self.events.append(event)

    def memory_point(self, label):
        self.memory.append(dict(label=label, observed_ms=now() - self.begin, wall_ms=wall_ms(),
                                pid=os.getpid(), active_lease=self.active_lease,
                                ready_batches=[item["batch"] for item in self.ready],
                                quota=dict(self.quota), **memory_snapshot(self.registry)))

    def sample_ids(self, batch):
        return ["%s-b%03d-s%03d" % (self.arm, batch, i)
                for i in range(len(self.batches[batch]) * GROUP_SIZE)]

    def accounting(self):
        result = self.ledger.counts()
        result.update(active_leases=int(self.active_lease is not None),
                      rollout_in_use=self.quota["rollout"], learner_in_use=self.quota["learner"],
                      executed=self.executed_samples, unpublished=self.unpublished_samples,
                      preexecute_failures=self.preexecute_failures, duplicate_consumption=0)
        return result

    def record_quality(self, batch):
        start = now()
        samples, _, end, kv = generate_rl(self.learner, self.tokenizer, self.held, None,
                                          self.registry, "quality-b%03d" % batch)
        self.quality.append(dict(
            batch=batch, optimizer_step=self.version, sample_version=self.version,
            adapter=self.initial if batch == 0 else fingerprint(self.learner),
            score=sum(s["reward"] for s in samples) / len(samples), samples=samples,
            decode="greedy", kv=kv, pid=os.getpid(), evaluation_ms=end - start,
            observed_ms=None if batch == 0 else end - self.begin, wall_ms=wall_ms(),
        ))

    def release_lease(self, lease_id, reason):
        if self.active_lease != lease_id:
            raise RuntimeError("lease ownership mismatch")
        self.quota["rollout"] -= 1
        self.active_lease = None
        self.emit("lease_release", lease_id=lease_id, reason=reason,
                  rollout_in_use=self.quota["rollout"])

    def execute_attempt(self, batch, attempt):
        fault = injected_shared_fault(self.arm, batch, attempt)
        ttl_ms = 1 if fault == "lease_ttl" else 60000
        self.lease_counter += 1
        lease_id = "%s-lease-%04d" % (self.arm, self.lease_counter)
        attempt_id = "%s-b%03d-a%03d" % (self.arm, batch, attempt)
        sample_ids = self.sample_ids(batch)
        self.active_lease = lease_id
        self.quota["rollout"] += 1
        self.emit("lease_grant", batch=batch, attempt=attempt, attempt_id=attempt_id,
                  lease_id=lease_id, ttl_ms=ttl_ms, sample_version=self.version,
                  sample_ids=sample_ids, rollout_in_use=self.quota["rollout"])
        started = now()
        started_wall = wall_ms()
        if fault == "before_execute":
            self.preexecute_failures += 1
            self.emit("execution_fault", classification="synthetic_trigger_real_exception",
                      boundary="before_execute", batch=batch, attempt_id=attempt_id,
                      lease_id=lease_id, executed=0, active_kv=self.registry.active_count())
            self.release_lease(lease_id, "before_execute_fault")
            raise ExecutionBoundaryFault("before_execute")
        samples, rollout_start, rollout_end, kv = generate_rl(
            self.actor, self.tokenizer, self.batches[batch],
            self.seed + 1000 * (batch + 1), self.registry, attempt_id)
        elapsed_ms = now() - started
        ended_wall = wall_ms()
        self.executed_samples += len(samples)
        self.emit("execution_finish", batch=batch, attempt_id=attempt_id, lease_id=lease_id,
                  elapsed_ms=elapsed_ms, executed=len(samples), kv_released=kv["released"])
        if fault == "before_publish":
            self.unpublished_samples += len(samples)
            self.emit("execution_fault", classification="synthetic_trigger_real_exception",
                      boundary="before_publish", batch=batch, attempt_id=attempt_id,
                      lease_id=lease_id, unpublished=len(samples),
                      output_ids=[s["output_ids"] for s in samples])
            self.release_lease(lease_id, "before_publish_fault")
            raise ExecutionBoundaryFault("before_publish")
        for sample, sample_id in zip(samples, sample_ids):
            sample.update(sample_id=sample_id, attempt_id=attempt_id, lease_id=lease_id,
                          sample_version=self.version, rollout_device="cpu")
        item = dict(batch=batch, attempt=attempt, attempt_id=attempt_id, lease_id=lease_id,
                    device="cpu", sample_version=self.version, sample_ids=sample_ids,
                    samples=samples, rollout_start=rollout_start - self.begin,
                    rollout_end=rollout_end - self.begin, rollout_wall_start=started_wall,
                    rollout_wall_end=ended_wall, elapsed_ms=elapsed_ms, kv=kv,
                    generation_pid=os.getpid())
        if elapsed_ms > ttl_ms:
            if not self.ledger.publish(attempt_id, sample_ids, "discarded_expired"):
                raise RuntimeError("unexpected expired-attempt replay")
            item["outcome"] = "discarded_expired"
            self.publications.append(item)
            self.emit("lease_expire", classification="real_monotonic_ttl_expiry",
                      batch=batch, attempt_id=attempt_id, lease_id=lease_id,
                      ttl_ms=ttl_ms, elapsed_ms=elapsed_ms, discarded=len(samples))
            self.release_lease(lease_id, "ttl_expired")
            return "retry", item
        lag = self.version - item["sample_version"]
        if lag != 0:
            raise RuntimeError("shared fixed runner produced stale samples")
        if not self.ledger.publish(attempt_id, sample_ids, "accepted"):
            raise RuntimeError("first publication was treated as replay")
        item.update(outcome="accepted", lag=lag)
        self.publications.append(item)
        self.release_lease(lease_id, "result_published")
        self.ready.append(item)
        self.emit("sample_accept", batch=batch, attempt_id=attempt_id, sample_ids=sample_ids,
                  sample_version=item["sample_version"], lag=lag, queue_depth=len(self.ready))
        if fault == "after_publish_unacked":
            self.emit("acknowledgement_fault", classification="synthetic_trigger_real_exception",
                      boundary="after_publish_before_ack", batch=batch,
                      attempt_id=attempt_id, lease_id=lease_id)
            raise AcknowledgementFault(item)
        return "accepted", item

    def ensure_ready(self, batch):
        attempt = 0
        while not self.ready:
            if attempt >= 2:
                raise RuntimeError("generation retry budget exceeded")
            attempt_id = "%s-b%03d-a%03d" % (self.arm, batch, attempt)
            try:
                status, _ = self.execute_attempt(batch, attempt)
            except ExecutionBoundaryFault as exc:
                self.emit("reassign", cause=exc.boundary, batch=batch,
                          from_attempt_id=attempt_id,
                          to_attempt_id="%s-b%03d-a%03d" % (self.arm, batch, attempt + 1),
                          sample_ids=self.sample_ids(batch), regenerated_required=True)
            except AcknowledgementFault as exc:
                item = exc.item
                duplicate = not self.ledger.publish(item["attempt_id"], item["sample_ids"], "accepted")
                if not duplicate:
                    raise RuntimeError("ack replay was not deduplicated")
                self.emit("result_replay", classification="synthetic_unacked_replay",
                          batch=batch, attempt_id=item["attempt_id"],
                          sample_ids=item["sample_ids"],
                          duplicate_publications=len(item["sample_ids"]), regenerated=False)
                self.emit("result_acknowledged", batch=batch, attempt_id=item["attempt_id"])
                return
            else:
                if status == "retry":
                    self.emit("reassign", cause="lease_ttl", batch=batch,
                              from_attempt_id=attempt_id,
                              to_attempt_id="%s-b%03d-a%03d" % (self.arm, batch, attempt + 1),
                              sample_ids=self.sample_ids(batch), regenerated_required=True)
            attempt += 1

    def checkpoint(self, path):
        from rl import lora_torch

        self.emit("checkpoint_save", next_batch=self.next_batch, version=self.version,
                  ready_batches=[item["batch"] for item in self.ready],
                  adapter_sha256=fingerprint(self.learner))
        checkpoint_wall = wall_ms()
        state = dict(
            protocol=PROTOCOL, pid=os.getpid(), checkpoint_wall_ms=checkpoint_wall,
            seed=self.seed, arm=self.arm, initial=self.initial, initial_models=self.initial_models,
            adapter=lora_torch.lora_state_dict(self.learner), adapter_sha256=fingerprint(self.learner),
            optimizer=self.optimizer.state_dict(), version=self.version,
            ledger=self.ledger.to_dict(), events=self.events, records=self.records,
            publications=self.publications, quality=self.quality, ready=self.ready,
            next_batch=self.next_batch, lease_counter=self.lease_counter,
            executed_samples=self.executed_samples, unpublished_samples=self.unpublished_samples,
            preexecute_failures=self.preexecute_failures, memory=self.memory,
            train_window_ms=self.prior_train_ms + now() - self.begin,
            active_lease=self.active_lease, quota=self.quota,
        )
        if self.active_lease is not None or any(self.quota.values()):
            raise RuntimeError("cannot checkpoint with occupied execution resources")
        temporary = path.with_suffix(".tmp")
        __import__("torch").save(state, temporary)
        os.replace(temporary, path)
        self.checkpoint_wall_ms = checkpoint_wall
        self.memory_point("checkpoint_saved")

    def train(self, checkpoint_path=None):
        if self.next_batch == 0:
            self.ensure_ready(0)
        stopped = False
        while self.next_batch < len(self.batches):
            if not self.ready:
                self.ensure_ready(self.next_batch)
            item = self.ready.pop(0)
            if item["batch"] != self.next_batch:
                raise RuntimeError("ready queue batch order mismatch")
            restored = bool(self.resume_info and item["attempt_id"]
                            in self.resume_info["restored_ready_attempt_ids"])
            self.ledger.consume(item["sample_ids"])
            self.quota["learner"] += 1
            self.emit("ready_consume", batch=self.next_batch, attempt_id=item["attempt_id"],
                      sample_ids=item["sample_ids"], restored_from_checkpoint=restored,
                      regenerated=False, generation_pid=item["generation_pid"])
            self.emit("learner_step_start", batch=self.next_batch, attempt_id=item["attempt_id"],
                      sample_ids=item["sample_ids"], consume_version=self.version,
                      learner_in_use=self.quota["learner"])
            train_start = now()
            train_wall_start = wall_ms()
            loss, nonzero = update(self.learner, self.optimizer, self.tokenizer.pad_token_id,
                                   item["samples"])
            train_end = now()
            train_wall_end = wall_ms()
            previous = self.version
            self.version += int(nonzero > 0)
            if self.version > previous:
                self.emit("version_publish", batch=self.next_batch, parent_version=previous,
                          version=self.version, adapter_sha256=fingerprint(self.learner))
                sync_adapter(self.learner, self.actor)
            steps = {int(self.optimizer.state[p]["step"].item())
                     for p in self.params if p in self.optimizer.state}
            if self.version and (steps != {self.version} or len(self.optimizer.state) != len(self.params)):
                raise RuntimeError("optimizer state did not survive batch/resume boundary")
            self.quota["learner"] -= 1
            self.emit("learner_step_finish", batch=self.next_batch, optimizer_step=self.version,
                      nonzero_adv=nonzero, learner_in_use=self.quota["learner"])
            item = dict(item)
            item.update(loss=loss, nonzero_adv=nonzero, optimizer_step=self.version,
                        update_start=train_start - self.begin, update_end=train_end - self.begin,
                        update_wall_start=train_wall_start, update_wall_end=train_wall_end,
                        update_pid=os.getpid(),
                        restored_from_checkpoint=restored, accounting=self.accounting(),
                        optimizer=optimizer_summary(self.optimizer))
            self.records.append(item)
            self.next_batch += 1
            if self.next_batch < len(self.batches):
                self.ensure_ready(self.next_batch)
            self.record_quality(self.next_batch)
            if checkpoint_path is not None:
                self.checkpoint(checkpoint_path)
            if self.stop_after_two and self.next_batch == 2:
                stopped = True
                break
        return self.snapshot(stopped)

    def snapshot(self, stopped=False):
        complete = not stopped and self.next_batch == len(self.batches)
        terminal = self.accounting()
        if complete and (self.ready or terminal["ready"] or terminal["active_leases"]
                         or terminal["rollout_in_use"] or terminal["learner_in_use"]
                         or terminal["pending"] or self.registry.active_count()):
            raise RuntimeError("terminal resources or samples remain")
        final = fingerprint(self.learner)
        final_models = {name: model_summary(model) for name, model in
                        (("actor", self.actor), ("learner", self.learner))}
        for name in final_models:
            if final_models[name]["base_sha256"] != self.initial_models[name]["base_sha256"]:
                raise RuntimeError("frozen base weights changed")
        if complete:
            if not self.quality or self.quality[-1]["adapter"] != final:
                raise RuntimeError("final quality adapter mismatch")
            self.emit("terminal", **terminal)
        result = dict(
            protocol=PROTOCOL, arm=self.arm, status="checkpoint_stopped" if stopped else "complete",
            initial=self.initial, final=final, learner=str(self.learner.device),
            rollout=str(self.actor.device), load_ms=self.load_ms, pid=os.getpid(),
            start_wall_ms=self.start_wall_ms, end_wall_ms=wall_ms(),
            train_window_ms=self.prior_train_ms + now() - self.begin,
            eval_before=self.quality[0]["score"],
            eval_after=self.quality[-1]["score"] if complete else None,
            quality=self.quality, batches=self.records, publications=self.publications,
            events=self.events, next_batch=self.next_batch,
            ready_batches=[item["batch"] for item in self.ready], terminal=terminal,
            resume=self.resume_info, checkpoint_wall_ms=self.checkpoint_wall_ms,
            initial_models=self.initial_models, final_models=final_models, memory=self.memory,
        )
        self.learner = self.actor = self.optimizer = None
        self.params = []
        gc.collect()
        result["memory"] = list(self.memory)
        result["memory"].append(dict(label="post_cleanup", observed_ms=now() - self.begin,
                                     wall_ms=wall_ms(), pid=os.getpid(), active_lease=None,
                                     ready_batches=self.ready_batches,
                                     quota={"rollout": 0, "learner": 0},
                                     **memory_snapshot(self.registry)))
        return result

    @property
    def ready_batches(self):
        return [item["batch"] for item in self.ready]


def summarize(run):
    c = run["terminal"]
    return dict(executed=c["executed"], generated=c["generated"], accepted=c["accepted"],
                discarded=c["discarded"], unpublished=c["unpublished"], consumed=c["consumed"],
                duplicate_publications=c["duplicate_publications"],
                preexecute_failures=c["preexecute_failures"],
                steps=run["batches"][-1]["optimizer_step"] if run["batches"] else 0,
                reassign=sum(e["kind"] == "reassign" for e in run["events"]),
                replay=sum(e["kind"] == "result_replay" for e in run["events"]))


def metadata(tokenizer, seed, batches, prompts, held):
    held_prompts = task.holdout_prompts("small_add", n=held)
    train = task.train_prompts("small_add", n=batches * prompts, seed=seed,
                               exclude={(p["a"], p["b"]) for p in held_prompts})
    return [train[i:i + prompts] for i in range(0, len(train), prompts)], held_prompts


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", choices=("control", "recover", "resume"), required=True)
    parser.add_argument("--model-dir", type=Path, default=Path("models/Qwen2-0.5B"))
    parser.add_argument("--out", type=Path, default=Path("reports/020-shared-pool/s20-2"))
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--batches", type=int, default=5)
    parser.add_argument("--prompts", type=int, default=1)
    parser.add_argument("--held", type=int, default=8)
    args = parser.parse_args(argv)
    if (args.seed, args.batches, args.prompts, args.held) != (7, 5, 1, 8):
        parser.error("arguments differ from frozen S20-2 preregistration")
    raw = args.out / "raw"
    checkpoint_path = raw / "recovery-checkpoint.pt"
    if args.worker == "control" and (raw / "control-rl.json").exists():
        parser.error("refusing to overwrite control")
    if args.worker == "recover" and checkpoint_path.exists():
        parser.error("refusing to overwrite recovery checkpoint")
    if args.worker == "resume" and not checkpoint_path.exists():
        parser.error("checkpoint is missing")

    import torch
    from transformers import AutoTokenizer

    torch.set_num_threads(4)
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir, local_files_only=True,
                                              padding_side="left")
    tokenizer.pad_token = tokenizer.eos_token
    batches, held = metadata(tokenizer, args.seed, args.batches, args.prompts, args.held)
    if args.worker == "resume":
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        runner = SharedRecoveryRunner("recovered", args.model_dir, tokenizer, batches, held,
                                      args.seed, checkpoint=checkpoint)
        result = runner.train()
        destination = raw / "recovered-rl.json"
    else:
        arm = "control" if args.worker == "control" else "recovered"
        runner = SharedRecoveryRunner(arm, args.model_dir, tokenizer, batches, held, args.seed,
                                      stop_after_two=args.worker == "recover")
        result = runner.train(checkpoint_path if args.worker == "recover" else None)
        destination = raw / ("control-rl.json" if arm == "control" else "recovery-partial-rl.json")
    destination.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(args.worker, summarize(result), "pid", os.getpid(), "next_batch", result["next_batch"],
          "ready", result["ready_batches"], flush=True)


if __name__ == "__main__":
    main()
