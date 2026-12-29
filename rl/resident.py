"""018 local GRPO-lite baselines with a persistent optimizer and versioned rollout."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter

from rl import GROUP_SIZE, LR, MAX_NEW_TOKENS, SEED, TEMPERATURE, TOP_P, task


QUALITY_PROTOCOL = "018-quality-v1"


def now():
    return perf_counter() * 1000


def load_model(path, device, seed):
    import torch
    from transformers import AutoModelForCausalLM
    from rl import lora_torch

    model = AutoModelForCausalLM.from_pretrained(
        path, local_files_only=True, dtype=torch.float32, attn_implementation="eager"
    ).to(device)
    if model.config.model_type != "qwen2" or model.config.hidden_size != 896:
        raise ValueError("expected Qwen2-0.5B")
    model.requires_grad_(False)
    return lora_torch.inject_lora(model, seed=seed).eval()


def fingerprint(model):
    from rl import lora_torch

    state = lora_torch.lora_state_dict(model)
    return hashlib.sha256(lora_torch.adapter_to_bytes(state)).hexdigest()


def sync_adapter(source, target):
    import torch
    from rl import lora_torch

    with torch.no_grad():
        for name, value in lora_torch.lora_state_dict(source).items():
            target.get_parameter(name).copy_(value)


def generate(model, tokenizer, prompts, seed=None):
    """Decode greedily without a seed, or sample a fixed-size GRPO group with one."""
    import torch
    from rl import lora_torch

    start = now()
    group = GROUP_SIZE if seed is not None else 1
    batch = [p for p in prompts for _ in range(group)]
    enc = tokenizer([p["prompt"] for p in batch], padding=True, return_tensors="pt")
    ids = enc.input_ids.to(model.device)
    mask = enc.attention_mask.to(model.device)
    seqs = [[] for _ in batch]
    cache = None
    if seed is not None:
        rng = torch.Generator().manual_seed(seed)
    model.eval()
    with torch.no_grad():
        for _ in range(MAX_NEW_TOKENS):
            pos = (mask.cumsum(-1) - 1).clamp_min(0)[:, -ids.size(1):]
            out = model(input_ids=ids, attention_mask=mask, position_ids=pos,
                        past_key_values=cache, use_cache=True)
            cache = out.past_key_values
            logits = out.logits[:, -1].float().cpu()
            if seed is None:
                picked = logits.argmax(-1, keepdim=True)
            else:
                scores, indices = (logits / TEMPERATURE).sort(descending=True)
                probs = scores.softmax(-1)
                probs.masked_fill_(probs.cumsum(-1) - probs >= TOP_P, 0)
                picked = indices.gather(1, torch.multinomial(probs, 1, generator=rng))
            for seq, token in zip(seqs, picked.flatten().tolist()):
                if not seq or seq[-1] != tokenizer.eos_token_id:
                    seq.append(token)
            if all(seq[-1] == tokenizer.eos_token_id for seq in seqs):
                break
            ids = picked.to(model.device)
            mask = torch.cat((mask, torch.ones_like(ids)), dim=1)
    samples = []
    for i, (prompt, seq) in enumerate(zip(batch, seqs)):
        prefix = enc.input_ids[i][enc.attention_mask[i].bool()].tolist()
        text = tokenizer.decode(seq, skip_special_tokens=True)
        judged = task.reward(text, prompt["answer"])
        terminated = bool(seq) and seq[-1] == tokenizer.eos_token_id
        samples.append(dict(
            prompt_id=prompt["prompt_id"], prompt=prompt["prompt"], a=prompt["a"],
            b=prompt["b"], answer=prompt["answer"], completion=text,
            prompt_ids=prefix, output_ids=seq, reward=judged["reward"],
            parsed=judged["parsed"], parse_ok=judged["parse_ok"],
            terminated=terminated,
            truncated=not terminated and len(seq) == MAX_NEW_TOKENS,
            decode="sample" if seed is not None else "greedy",
        ))
    for sample, advantage in zip(samples, lora_torch.group_advantages(samples)):
        sample["advantage"] = advantage
    return samples, start, now()


def update(model, optimizer, pad_token_id, samples):
    import torch
    from rl import lora_torch

    # Train on exactly the sampled tokens, including any terminal EOS.
    inputs, labels = [], []
    for sample in samples:
        prefix = sample["prompt_ids"]
        inputs.append(prefix + sample["output_ids"])
        labels.append([-100] * len(prefix) + sample["output_ids"])
    adv = lora_torch.group_advantages(samples)
    model.train()
    optimizer.zero_grad(set_to_none=True)
    loss, nonzero = lora_torch.grpo_lite_loss(
        model, model.device, inputs, labels, adv, pad_token_id
    )
    if not torch.isfinite(loss).item():
        raise ArithmeticError("non-finite loss")
    if nonzero:
        loss.backward()
        torch.nn.utils.clip_grad_norm_(lora_torch.lora_parameters(model), 1.,
                                       error_if_nonfinite=True)
        optimizer.step()
        if model.device.type == "mps":
            torch.mps.synchronize()
    return loss.item(), nonzero


def evaluate_detailed(model, tokenizer, prompts):
    samples, _, _ = generate(model, tokenizer, prompts)
    return dict(score=sum(s["reward"] for s in samples) / len(samples), samples=samples)


def evaluate(model, tokenizer, prompts):
    return evaluate_detailed(model, tokenizer, prompts)["score"]


def run_arm(arm, path, tokenizer, batches, held, seed, eval_every=4):
    import torch
    from rl import lora_torch

    if eval_every < 1:
        raise ValueError("eval_every must be positive")
    start = now()
    learner = load_model(path, "mps", seed)
    params = lora_torch.lora_parameters(learner)
    optimizer = torch.optim.AdamW(params, lr=LR, weight_decay=0.)
    actor = learner if arm == "serial" else load_model(path, "cpu", seed)
    initial = fingerprint(learner)
    if fingerprint(actor) != initial:
        raise RuntimeError("initial adapter mismatch")
    load_ms = now() - start
    records = []
    quality = []
    begin = None
    version = 0
    sync_ms = 0.
    pipeline = arm == "pipeline"
    pad_token_id = tokenizer.pad_token_id

    def record_quality(batch):
        measured = evaluate_detailed(learner, tokenizer, held)
        quality.append(dict(
            batch=batch, optimizer_step=version, sample_version=version,
            adapter=initial if batch == 0 else fingerprint(learner),
            score=measured["score"], samples=measured["samples"], decode="greedy",
            observed_ms=None if begin is None else now() - begin,
        ))

    record_quality(0)
    begin = now()
    with ThreadPoolExecutor(max_workers=1) as executor:
        def submit(i):
            nonlocal sync_ms
            if actor is not learner and i:
                tick = now()
                sync_adapter(learner, actor)
                sync_ms += now() - tick
            return (version, executor.submit(generate, actor, tokenizer, batches[i],
                                             seed + 1000 * (i + 1)))

        pending = submit(0)
        for i, prompts in enumerate(batches):
            sample_version, future = pending
            wait_start = now()
            samples, t0, t1 = future.result()
            wait_ms = now() - wait_start
            if len(samples) != len(prompts) * GROUP_SIZE:
                raise RuntimeError("incomplete batch")
            lag = version - sample_version
            if not 0 <= lag <= int(pipeline):
                raise RuntimeError("stale or future samples")
            # Evaluation is a pipeline barrier so it never shares the tokenizer
            # concurrently with rollout. Other batches retain one-deep overlap.
            evaluation_barrier = (i + 1) % eval_every == 0
            if pipeline and i + 1 < len(batches) and not evaluation_barrier:
                pending = submit(i + 1)
            train_start = now()
            loss, count = update(learner, optimizer, pad_token_id, samples)
            train_end = now()
            version += int(count > 0)
            steps = {int(optimizer.state[p]["step"].item()) for p in params if p in optimizer.state}
            if version and (steps != {version} or len(optimizer.state) != len(params)):
                raise RuntimeError("optimizer state did not survive the batch boundary")
            records.append(dict(
                batch=i, sample_version=sample_version, lag=lag, optimizer_step=version,
                loss=loss, nonzero_adv=count,
                sampling_score=sum(s["reward"] for s in samples) / len(samples),
                zero_reward_groups=sum(
                    all(s["reward"] == 0 for s in samples[j:j + GROUP_SIZE])
                    for j in range(0, len(samples), GROUP_SIZE)),
                one_reward_groups=sum(
                    all(s["reward"] == 1 for s in samples[j:j + GROUP_SIZE])
                    for j in range(0, len(samples), GROUP_SIZE)),
                truncated=sum(s["truncated"] for s in samples),
                samples=samples, rollout_start=t0 - begin, rollout_end=t1 - begin,
                update_start=train_start - begin, update_end=train_end - begin,
                wait_ms=wait_ms,
            ))
            if evaluation_barrier:
                record_quality(i + 1)
            if i + 1 < len(batches) and (not pipeline or evaluation_barrier):
                pending = submit(i + 1)
    if quality[-1]["batch"] != len(batches):
        record_quality(len(batches))
    wall = now() - begin
    final = fingerprint(learner)
    if quality[-1]["adapter"] != final:
        raise RuntimeError("quality fingerprint does not match final adapter")
    return dict(arm=arm, rollout=str(actor.device), learner=str(learner.device),
                initial=initial, final=final, load_ms=load_ms, train_window_ms=wall,
                eval_before=quality[0]["score"], eval_after=quality[-1]["score"],
                eval_every=eval_every, quality=quality, sync_ms=sync_ms, batches=records)


def summarize(run):
    rows = run["batches"]
    overlap = sum(max(0., min(a["update_end"], b["rollout_end"])
                      - max(a["update_start"], b["rollout_start"]))
                  for a, b in zip(rows, rows[1:]))
    return dict(samples=sum(len(r["samples"]) for r in rows),
                effective=sum(r["nonzero_adv"] for r in rows),
                steps=rows[-1]["optimizer_step"], max_lag=max(r["lag"] for r in rows),
                rollout_ms=sum(r["rollout_end"] - r["rollout_start"] for r in rows),
                update_ms=sum(r["update_end"] - r["update_start"] for r in rows),
                wait_ms=sum(r["wait_ms"] for r in rows), overlap_ms=overlap)


def _validate_judged_sample(sample, prompt, data, decode):
    judged = task.reward(sample["completion"], prompt["answer"])
    expected_end = bool(sample["output_ids"]) and sample["output_ids"][-1] == data["eos_token_id"]
    if (sample["a"] != prompt["a"] or sample["b"] != prompt["b"]
            or sample["answer"] != prompt["answer"] or sample["parsed"] != judged["parsed"]
            or sample["parse_ok"] != judged["parse_ok"] or sample["decode"] != decode
            or sample["terminated"] != expected_end
            or sample["truncated"] != (not expected_end and len(sample["output_ids"]) == data["max_new_tokens"])):
        raise ValueError("judgment or truncation metadata mismatch")


def validate(data):
    """Check archived runs, quality diagnostics, and interleaved seed comparisons."""
    if "seeds" in data:
        actual_order = [(r.get("seed"), r["arm"]) for r in data["runs"]]
        expected_order = [(entry["seed"], entry["arm"]) for entry in data["run_order"]]
        if actual_order != expected_order or set(data["seeds"]) != {seed for seed, _ in actual_order}:
            raise ValueError("interleaved seed/arm schedule mismatch")
        for seed in data["seeds"]:
            arms = [arm for entry_seed, arm in expected_order if entry_seed == seed]
            subset = {k: v for k, v in data.items() if k not in {"seeds", "runs", "run_order"}}
            subset.update(
                seed=seed, arms=arms,
                runs=[r for r in data["runs"] if r.get("seed") == seed],
            )
            validate(subset)
        return
    runs = data["runs"]
    expected_arms = data.get("arms", ["serial", "static", "pipeline"])
    if [r["arm"] for r in runs] != expected_arms:
        raise ValueError("arm set or order mismatch")
    if len({r["initial"] for r in runs}) != 1:
        raise ValueError("initial adapter mismatch")
    quality_protocol = data.get("protocol") == QUALITY_PROTOCOL
    n = data["prompts"] * data["batches"]
    if quality_protocol:
        held = task.holdout_prompts("small_add", n=data["held"])
        held_pairs = {(p["a"], p["b"]) for p in held}
        train = task.train_prompts(
            "small_add", n=n, seed=data["seed"], exclude=held_pairs,
            allow_repeat=data["allow_repeat"],
        )
        if data["holdout_seed"] != task.HOLDOUT_SEED or data["ordered_pairs"] != 441:
            raise ValueError("holdout seed or ordered-pair boundary mismatch")
        unique_pairs = len({(p["a"], p["b"]) for p in train})
        if (data["unique_train_pairs"] != unique_pairs
                or data["repeated_occurrences"] != n - unique_pairs):
            raise ValueError("repeat-sampling accounting mismatch")
    else:
        train = task.train_prompts("small_add", n=n, seed=data["seed"])
        held = task.eval_prompts("small_add", n=data["held"], seed=data["seed"], train=train)
    if held != data["evaluation"] or {(p["a"], p["b"]) for p in train} & {(p["a"], p["b"]) for p in held}:
        raise ValueError("held-out set mismatch or training leakage")
    for run in runs:
        if len(run["batches"]) != data["batches"]:
            raise ValueError("batch budget mismatch")
        version = previous = 0
        for i, row in enumerate(run["batches"]):
            evaluation_barrier = quality_protocol and i > 0 and i % data["eval_every"] == 0
            stale_pipeline = run["arm"] == "pipeline" and i and not evaluation_barrier
            expected = previous if stale_pipeline else version
            if row["sample_version"] != expected or row["lag"] != version - expected:
                raise ValueError("sample version mismatch")
            if not (0 <= row["rollout_start"] <= row["rollout_end"] <= row["update_start"]
                    <= row["update_end"] <= run["train_window_ms"]):
                raise ValueError("invalid batch timing")
            samples = row["samples"]
            if row["batch"] != i or len(samples) != data["prompts"] * data["group"]:
                raise ValueError("sample budget mismatch")
            nonzero = 0
            zero_groups = one_groups = 0
            for j in range(data["prompts"]):
                group = samples[j * data["group"]:(j + 1) * data["group"]]
                p = train[i * data["prompts"] + j]
                for sample in group:
                    if (sample["prompt_id"] != p["prompt_id"] or sample["prompt"] != p["prompt"]
                            or not sample["prompt_ids"] or not sample["output_ids"]
                            or sample["reward"] != task.reward(sample["completion"], p["answer"])["reward"]):
                        raise ValueError("sample or reward mismatch")
                    if quality_protocol:
                        _validate_judged_sample(sample, p, data, "sample")
                if len({s["reward"] for s in group}) > 1:
                    nonzero += len(group)
                zero_groups += int(all(s["reward"] == 0 for s in group))
                one_groups += int(all(s["reward"] == 1 for s in group))
                if quality_protocol:
                    from rl import lora_torch
                    advantages = lora_torch.group_advantages(group)
                    if any(not math.isclose(s["advantage"], a, abs_tol=1e-7)
                           for s, a in zip(group, advantages)):
                        raise ValueError("group advantage mismatch")
            previous = version
            version += int(nonzero > 0)
            if nonzero != row["nonzero_adv"] or row["optimizer_step"] != version:
                raise ValueError("advantage count or optimizer step mismatch")
            if quality_protocol:
                expected_score = sum(s["reward"] for s in samples) / len(samples)
                if (not math.isclose(row["sampling_score"], expected_score, abs_tol=1e-12)
                        or row["zero_reward_groups"] != zero_groups
                        or row["one_reward_groups"] != one_groups
                        or row["truncated"] != sum(s["truncated"] for s in samples)):
                    raise ValueError("sampling diagnostics mismatch")
        if version and run["initial"] == run["final"]:
            raise ValueError("unchanged trained adapter")
        if quality_protocol:
            expected_quality = list(range(0, data["batches"] + 1, data["eval_every"]))
            if expected_quality[-1] != data["batches"]:
                expected_quality.append(data["batches"])
            if [q["batch"] for q in run["quality"]] != expected_quality:
                raise ValueError("quality evaluation interval mismatch")
            for q in run["quality"]:
                step = 0 if q["batch"] == 0 else run["batches"][q["batch"] - 1]["optimizer_step"]
                if q["optimizer_step"] != step or q["sample_version"] != step or q["decode"] != "greedy":
                    raise ValueError("quality update/version record mismatch")
                if len(q["samples"]) != data["held"] or not math.isclose(
                        q["score"], sum(s["reward"] for s in q["samples"]) / data["held"], abs_tol=1e-12):
                    raise ValueError("greedy quality score mismatch")
                for sample, p in zip(q["samples"], held):
                    if sample["prompt_id"] != p["prompt_id"] or sample["prompt"] != p["prompt"]:
                        raise ValueError("quality prompt mismatch")
                    _validate_judged_sample(sample, p, data, "greedy")
                    if sample["advantage"] != 0:
                        raise ValueError("greedy evaluation must not create training advantages")
                if "observed_ms" in q and q["observed_ms"] is not None:
                    if not 0 <= q["observed_ms"] <= run["train_window_ms"]:
                        raise ValueError("quality observation time mismatch")
            if run["eval_before"] != run["quality"][0]["score"] or run["eval_after"] != run["quality"][-1]["score"]:
                raise ValueError("quality endpoint mismatch")


def _cell(value):
    if isinstance(value, str):
        value = json.dumps(value, ensure_ascii=False)
    return str(value).replace("|", "\\|").replace("\n", "<br>")


def quality_report(data):
    multi = "seeds" in data
    seeds = data["seeds"] if multi else [data["seed"]]
    seed_label = ", ".join(str(s) for s in seeds)
    lines = [
        "# 018 固定留出集质量诊断", "",
        "本地真实模型实测；采样奖励与固定留出集贪心评估分开报告。"
        "Qwen2-0.5B，float32，small_add，训练 seed %s，留出 seed %d（不随训练 seed 改变）。" % (
            seed_label, data["holdout_seed"]),
        "small_add 的 0…20 操作数构成 **441 个有序数对**。%s共 %d 次出现、%d 个不同数对、%d 次重复；采样方式为 %s。"
        "训练生成前已排除全部留出数对。" % (
            "每 seed 训练" if multi else "训练", data["batches"] * data["prompts"],
            data["unique_train_pairs"], data["repeated_occurrences"], data["train_sampling"]),
        "每 %d 批做一次贪心评估；最后一批无论是否落在间隔上都评估。"
        "raw/run.json 保留全部生成文本、token、截断、最后整数、奖励、组内优势、版本与适配器摘要。" % data["eval_every"],
        "", "## 固定留出集", "",
        "| prompt_id | a | b | 答案 |", "|---|---:|---:|---:|",
    ]
    for p in data["evaluation"]:
        lines.append("| %s | %d | %d | %d |" % (p["prompt_id"], p["a"], p["b"], p["answer"]))
    lines += ["", "## 更新与质量", "",
              "| 组 | 样本 | 非零优势样本 | 实际 AdamW 步数 | 最大版本差 | 贪心评估前 → 后 | 训练窗口 ms |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for run in data["runs"]:
        s = summarize(run)
        lines.append("| %s | %d | %d | %d | %d | %.3f → %.3f | %.1f |" % (
            run["arm"] if not multi else "seed %d · %s" % (run["seed"], run["arm"]),
            s["samples"], s["effective"], s["steps"], s["max_lag"],
            run["eval_before"], run["eval_after"], run["train_window_ms"]))
    if multi:
        target = data["quality_target"]
        lines += ["", "预注册目标为固定留出贪心得分 ≥ %.3f；每臂每 seed 预算为 %d 批 × %d 题 × %d 样本 = %d 样本。"
                  "执行顺序按 raw/run.json 的 run_order 预先固定并在各 seed 间轮转臂次序。" % (
                      target, data["batches"], data["prompts"], data["group"],
                      data["batches"] * data["prompts"] * data["group"]), "",
                  "| seed | 组 | 达标 | 首次达标批 | 观测用时 ms | 最终得分 | 未达标标记 |",
                  "|---:|---|---:|---:|---:|---:|---|"]
        for run in data["runs"]:
            hit = next((q for q in run["quality"] if q["score"] >= target), None)
            lines.append("| %d | %s | %s | %s | %s | %.3f | %s |" % (
                run["seed"], run["arm"], "是" if hit else "否",
                hit["batch"] if hit else "—",
                "%.1f" % hit["observed_ms"] if hit and hit["observed_ms"] is not None else "0.0" if hit else "—",
                run["eval_after"], "" if hit else "未达标"))
        lines += ["", "| 组 | 达标比例 | 达标运行观测用时 ms | 未达标运行（seed，最终得分） |",
                  "|---|---:|---|---|"]
        for arm in data["arms"]:
            runs = [r for r in data["runs"] if r["arm"] == arm]
            reached = [(r, next(q for q in r["quality"] if q["score"] >= target))
                       for r in runs if any(q["score"] >= target for q in r["quality"])]
            missed = ["%d，%.3f" % (r["seed"], r["eval_after"]) for r in runs
                      if not any(q["score"] >= target for q in r["quality"])]
            times = ["seed %d: %.1f" % (r["seed"], q["observed_ms"] or 0.) for r, q in reached]
            lines.append("| %s | %d/%d | %s | %s |" % (
                arm, len(reached), len(runs), "; ".join(times) or "—", "; ".join(missed) or "—"))
        lines += ["", "观测用时从首次训练批开始前到该次贪心评估结束，含中间评估，排除模型加载与初始评估。"
                  "训练窗口也包含中间/末次评估；未达标运行不计算达标用时。", "",
                  "| seed | 组 | 采样 ms | 更新 ms | 等待 ms | 同步 ms | 重叠 ms | 训练窗口 ms |",
                  "|---:|---|---:|---:|---:|---:|---:|---:|"]
        for run in data["runs"]:
            s = summarize(run)
            lines.append("| %d | %s | %.1f | %.1f | %.1f | %.1f | %.1f | %.1f |" % (
                run["seed"], run["arm"], s["rollout_ms"], s["update_ms"], s["wait_ms"],
                run["sync_ms"], s["overlap_ms"], run["train_window_ms"]))
    lines += ["", "### 贪心质量曲线", "",
              "| 组 | 已训练批 | 实际优化器步数/版本 | 适配器 SHA256 前 12 位 | 留出得分 |",
              "|---|---:|---:|---|---:|"]
    for run in data["runs"]:
        for q in run["quality"]:
            lines.append("| %s | %d | %d | %s | %.3f |" % (
                run["arm"] if not multi else "seed %d · %s" % (run["seed"], run["arm"]),
                q["batch"], q["optimizer_step"], q["adapter"][:12], q["score"]))
    lines += ["", "### 每批采样与零优势来源", "",
              "| 组 | 批 | 采样得分 | 全零奖励组 | 全一奖励组 | 非零优势样本 | 截断样本 | 采样版本 → 更新版本 |",
              "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for run in data["runs"]:
        for row in run["batches"]:
            lines.append("| %s | %d | %.3f | %d | %d | %d | %d | %d → %d |" % (
                run["arm"] if not multi else "seed %d · %s" % (run["seed"], run["arm"]),
                row["batch"], row["sampling_score"], row["zero_reward_groups"],
                row["one_reward_groups"], row["nonzero_adv"], row["truncated"],
                row["sample_version"], row["optimizer_step"]))
    for run in data["runs"]:
        run_label = run["arm"] if not multi else "seed %d · %s" % (run["seed"], run["arm"])
        lines += ["", "## %s：最终留出逐题判分" % run_label, "",
                  "| 题 | 贪心生成文本 | 最后整数 | 答案 | 奖励 | 截断 |",
                  "|---|---|---:|---:|---:|---:|"]
        for s in run["quality"][-1]["samples"]:
            lines.append("| %s | %s | %s | %d | %.0f | %s |" % (
                s["prompt_id"], _cell(s["completion"]), _cell(s["parsed"]), s["answer"],
                s["reward"], s["truncated"]))
        failures = [(row["batch"], s) for row in run["batches"] for s in row["samples"] if not s["reward"]]
        lines += ["", "### %s：采样失败样例（完整失败保留在 raw）" % run_label, "",
                  "| 批 | 题 | 生成文本 | 最后整数 | 答案 | 截断 | 优势 |",
                  "|---:|---|---|---:|---:|---:|---:|"]
        for batch, s in failures[:12]:
            lines.append("| %d | %s | %s | %s | %d | %s | %.6f |" % (
                batch, s["prompt_id"], _cell(s["completion"]), _cell(s["parsed"]),
                s["answer"], s["truncated"], s["advantage"]))
    unchanged = all(r["eval_before"] == r["eval_after"] for r in data["runs"])
    lines += ["", "## 判读", ""]
    if unchanged:
        lines.append("固定留出集的贪心得分未变化。即使部分采样批有正确答案和非零优势，也不能把它当作贪心质量提升；"
                     "本次只交付可复现诊断，不据此比较多臂达标用时。")
    elif multi:
        lines.append("多种子结果只适用于上述预注册目标、预算与本机放置。达标比例和重叠耗时分开呈现，"
                     "不把采样后端差异或单次顺序运行解释为普适调度收益。")
    else:
        lines.append("至少一组固定留出集贪心得分发生变化。扩大实验前仍需在独立种子上复核，并预先固定目标与预算。")
    lines += ["", "运行命令见 cmd.txt；计时是本机实测，不是仿真或估计。", ""]
    return "\n".join(lines)


def report(data):
    if data.get("protocol") == QUALITY_PROTOCOL:
        return quality_report(data)
    lines = [
        "# 018 常驻后训练对照 · 单机流程验证", "",
        "Qwen2-0.5B，float32，small_add，seed %d。每组 %d 批，每批 %d 个问题，每题 %d 个样本。"
        "另用 %d 个不重复的留出问题做贪心评估。" % (
            data["seed"], data["batches"], data["prompts"], data["group"], data["held"]),
        "", "各组训练端均为 MPS。serial 的采样也在 MPS，static 和 pipeline 使用 CPU 采样。"
        "后两组复制适配器，只有 pipeline 允许下一批采样与本批更新重叠。", "",
        "| 组 | 样本 | 非零优势样本 | AdamW 步数 | 最大版本差 | 评估前 → 后 | 训练窗口 ms |",
        "|---|---:|---:|---:|---:|---|---:|",
    ]
    timing = ["| 组 | 启动 | 采样与奖励 | 更新 | 等待采样 | 同步 | 采样与更新重叠 |",
              "|---|---:|---:|---:|---:|---:|"]
    for run in data["runs"]:
        s = summarize(run)
        lines.append("| %s | %d | %d | %d | %d | %.3f → %.3f | %.1f |" % (
            run["arm"], s["samples"], s["effective"], s["steps"], s["max_lag"],
            run["eval_before"], run["eval_after"], run["train_window_ms"]))
        timing.append("| %s | %.1f | %.1f | %.1f | %.1f | %.1f | %.1f |" % (
            run["arm"], run["load_ms"], s["rollout_ms"], s["update_ms"],
            s["wait_ms"], run["sync_ms"], s["overlap_ms"]))
    lines += ["", "各阶段的主机时间窗口（ms）可重叠，不能相加或解释为 GPU 利用率。", ""]
    lines += timing + ["", "训练窗口排除模型启动与前后评估。有效样本按组内优势非零计，"
                      "无信号批跳过更新并保留记录。单机共享内存、单次顺序运行，"
                      "没有控制预热次序。仅核对流程，不判断策略优劣或训练收敛。", "",
                      "运行命令见 cmd.txt，逐批计时、采样 token 和适配器摘要见 raw/run.json。"]
    return "\n".join(lines) + "\n"


def main():

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=Path.home() / "models/qwen2-0.5b")
    parser.add_argument("--out", type=Path, default=Path("reports/018-resident-rl"))
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--seeds", type=int, nargs="+",
                        help="pre-registered multi-seed comparison; requires all arms and --quality-target")
    parser.add_argument("--batches", type=int, default=3)
    parser.add_argument("--prompts", type=int, default=3)
    parser.add_argument("--held", type=int, default=32)
    parser.add_argument("--eval-every", type=int, default=4)
    parser.add_argument("--allow-repeat", action="store_true",
                        help="cycle through the non-held-out pool only after exhausting its ordered pairs")
    parser.add_argument("--arms", nargs="+", choices=("serial", "static", "pipeline"),
                        default=["serial", "static", "pipeline"])
    parser.add_argument("--quality-target", type=float,
                        help="pre-registered greedy holdout target for a later multi-arm run")
    parser.add_argument("--check", action="store_true", help="verify existing raw result and summary offline")
    parser.add_argument("--write-summary", action="store_true",
                        help="with --check, explicitly regenerate summary.md from validated raw records")
    args = parser.parse_args()
    if args.check:
        data = json.loads((args.out / "raw/run.json").read_text())
        validate(data)
        rendered = report(data)
        if args.write_summary:
            (args.out / "summary.md").write_text(rendered)
        elif (args.out / "summary.md").read_text() != rendered:
            raise ValueError("summary does not match recorded batches")
        print("018: recorded arms, judgments, versions, and summary agree")
        return
    if args.write_summary:
        parser.error("--write-summary requires --check")
    n = args.batches * args.prompts
    if min(args.batches, args.prompts, args.held, args.eval_every) < 1:
        parser.error("batch, prompt, held-out, and evaluation-interval counts must be positive")
    if args.held > 441 or (n + args.held > 441 and not args.allow_repeat):
        parser.error("small_add has 441 ordered pairs; use --allow-repeat only for budgets beyond the non-held-out pool")
    if len(set(args.arms)) != len(args.arms):
        parser.error("each arm may appear only once")
    if args.quality_target is not None and not 0 <= args.quality_target <= 1:
        parser.error("quality target must be between zero and one")
    seeds = args.seeds or [args.seed]
    multi = args.seeds is not None
    if multi and (len(set(seeds)) < 2 or set(args.arms) != {"serial", "static", "pipeline"}
                  or args.quality_target is None):
        parser.error("multi-seed comparison requires distinct seeds, all three arms, and a pre-registered quality target")
    if (args.out / "raw/run.json").exists():
        parser.error("refusing to overwrite an existing run; choose an independent --out directory")

    import torch
    import transformers
    from transformers import AutoTokenizer

    torch.set_num_threads(4)
    tok = AutoTokenizer.from_pretrained(args.model_dir, local_files_only=True, padding_side="left")
    tok.pad_token = tok.eos_token
    held = task.holdout_prompts("small_add", n=args.held)
    held_pairs = {(p["a"], p["b"]) for p in held}
    batches_by_seed = {}
    unique_pair_counts = set()
    for seed in seeds:
        train = task.train_prompts(
            "small_add", n=n, seed=seed, exclude=held_pairs, allow_repeat=args.allow_repeat)
        batches_by_seed[seed] = [train[i:i + args.prompts] for i in range(0, n, args.prompts)]
        unique_pair_counts.add(len({(p["a"], p["b"]) for p in train}))
    if len(unique_pair_counts) != 1:
        raise RuntimeError("seed-dependent repeat accounting needs per-seed metadata")
    unique_pairs = unique_pair_counts.pop()
    data = dict(
        protocol=QUALITY_PROTOCOL, seed=args.seed, holdout_seed=task.HOLDOUT_SEED,
        batches=args.batches, prompts=args.prompts, group=GROUP_SIZE, held=len(held),
        eval_every=args.eval_every, evaluation=held, arms=args.arms,
        ordered_pairs=441, available_train_pairs=441 - len(held),
        allow_repeat=args.allow_repeat,
        train_sampling="cyclic epochs without replacement within each epoch" if args.allow_repeat else "without replacement",
        unique_train_pairs=unique_pairs, repeated_occurrences=n - unique_pairs,
        quality_target=args.quality_target, eos_token_id=tok.eos_token_id,
        lr=LR, max_new_tokens=MAX_NEW_TOKENS, temperature=TEMPERATURE, top_p=TOP_P,
        torch=torch.__version__, transformers=transformers.__version__, runs=[],
    )
    schedule = []
    for seed_index, seed in enumerate(seeds):
        rotated = args.arms[seed_index % len(args.arms):] + args.arms[:seed_index % len(args.arms)]
        schedule.extend(dict(seed=seed, arm=arm) for arm in rotated)
    if multi:
        data.pop("seed")
        data.update(seeds=seeds, run_order=schedule)
    raw = args.out / "raw"
    raw.mkdir(parents=True, exist_ok=False)
    for entry in schedule:
        seed, arm = entry["seed"], entry["arm"]
        run = run_arm(arm, args.model_dir, tok, batches_by_seed[seed], held, seed,
                      eval_every=args.eval_every)
        if multi:
            run["seed"] = seed
        data["runs"].append(run)
        (raw / "run.json").write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
        print(seed, arm, summarize(run), "quality", run["eval_before"], "->", run["eval_after"], flush=True)
    validate(data)
    (args.out / "summary.md").write_text(report(data))


if __name__ == "__main__":
    main()
