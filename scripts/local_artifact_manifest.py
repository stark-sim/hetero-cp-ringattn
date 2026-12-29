"""I0 supplement: verifiable manifest of local-only (gitignored) experiment artifacts.

Generates reports/LOCAL_ARTIFACTS.md (human summary) and reports/LOCAL_ARTIFACTS.sha256
(machine-verifiable `shasum -a 256 -c` listing) for every gitignored file under the
thesis lines' report directories, plus checkpoint and model identifiers. Raw data
itself stays out of Git by design; this manifest is the recovery/drift checklist.

Usage:
  python3 scripts/local_artifact_manifest.py          # regenerate
  python3 scripts/local_artifact_manifest.py --check  # verify digests, non-zero on drift
"""

from __future__ import annotations

import hashlib
import os
import subprocess
import sys
from datetime import datetime, timezone

REPO = subprocess.run(["git", "rev-parse", "--show-toplevel"], capture_output=True, text=True).stdout.strip()
LINE_DIRS = [
    "reports/015-scheduling-core",
    "reports/015-round2",
    "reports/015-online",
    "reports/015-policy",
    "reports/016-elastic-inference",
    "reports/018-quality",
    "reports/018-resident-rl",
    "reports/019-dynamic-rl",
    "reports/020-shared-pool",
]
MODEL_DIRS = ["models/Qwen2-0.5B", "models/Qwen2.5-7B"]
MODEL_HASH_MAX_BYTES = 2 * 1024 * 1024 * 1024  # hash model weights up to 2 GiB
SHA_PATH = os.path.join(REPO, "reports", "LOCAL_ARTIFACTS.sha256")
MD_PATH = os.path.join(REPO, "reports", "LOCAL_ARTIFACTS.md")

LINE_PROVENANCE = {
    "reports/015-scheduling-core": ("cc9ec4a", "第 1 轮 joint-*；重放 `bash scripts/reproduce_thesis.sh`"),
    "reports/015-round2": ("68091d9", "第 2 轮准入反例/留出；见该目录 cmd.txt"),
    "reports/015-online": ("68091d9", "第 2/3 轮真机 online；`--check` 见 015-online cmd.txt 与 A 审计"),
    "reports/015-policy": ("68091d9", "第 3/4 轮 freeze + online-audit；重跑 joint-policy-online-audit（参数见 015-online/policy_summary.md），输出写新 vN 路径，勿覆盖既有归档"),
    "reports/016-elastic-inference": ("df15ecf", "第 2/3 轮 elastic/kv_wire/resident 计时；各子目录 cmd.txt"),
    "reports/018-quality": ("fe884cc", "质量线预注册 + raw run.json（.json 被忽略规则挡在库外）；summary 在库内"),
    "reports/018-resident-rl": ("fe884cc", "`$py -B -m rl.resident --check <raw>` 逐记录复算"),
    "reports/019-dynamic-rl": ("fe884cc", "`$py -B -m rl.dynamic --check <raw>` / `rl.recovery --check <raw>`"),
    "reports/020-shared-pool": ("2a88142", "`$py -B -m experiments.bench.shared_pool --check <raw>` 四臂 + recovery"),
}
CHECKPOINT_NOTES = {
    "reports/019-dynamic-rl/s19-2/raw/checkpoint.pt":
        "注意：复核指出 rl/recovery.py:399–400 在恢复运行后覆盖写同一 checkpoint，本文件为恢复后状态，不能还原恢复前快照（C1 修复项）。",
    "reports/020-shared-pool/s20-2/raw/recovery-checkpoint.pt":
        "s20-2 有效运行的中断-恢复快照；配合 `experiments/bench/shared_pool.py --check` 复算 reclaim 序列（重复计数问题 B0/I1 修复前数据）。",
    "reports/020-shared-pool/s20-2/invalid/controller-model-retention/raw/recovery-checkpoint.pt":
        "无效目录（controller 模型驻留导致内存超标，已判 invalid），保留供归因，不作为结论依据。",
}


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git_ignored_files(dirs: list[str]) -> list[str]:
    out = subprocess.run(
        ["git", "ls-files", "-o", "-i", "-z", "--exclude-standard", "--"] + dirs,
        capture_output=True, text=True, cwd=REPO,
    ).stdout
    return sorted(p for p in out.split("\0") if p and os.path.isfile(os.path.join(REPO, p)))


def model_rows() -> list[tuple[str, int, str, str]]:
    rows = []
    for d in MODEL_DIRS:
        root = os.path.join(REPO, d)
        if not os.path.isdir(root):
            rows.append((d, 0, "-", "目录缺失"))
            continue
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = [x for x in dirnames if x != ".git"]
            for name in sorted(filenames):
                full = os.path.join(dirpath, name)
                rel = os.path.relpath(full, REPO)
                size = os.path.getsize(full)
                if ".cache" in rel or name.endswith(".incomplete"):
                    rows.append((rel, size, "-", "下载残片，非可用权重，不摘要"))
                    continue
                if size > MODEL_HASH_MAX_BYTES:
                    rows.append((rel, size, "-", f"> {MODEL_HASH_MAX_BYTES // (2**30)} GiB，仅记大小"))
                    continue
                rows.append((rel, size, sha256_file(full), ""))
    return rows


def env_label() -> str:
    py = os.path.expanduser("~/.venv-vllm-metal/bin/python")
    if not os.path.exists(py):
        return "venv ~/.venv-vllm-metal 不存在（记录失效）"
    pyv = subprocess.run([py, "-V"], capture_output=True, text=True).stdout.strip()
    tov = subprocess.run(
        [py, "-c", "import torch;print(torch.__version__)"], capture_output=True, text=True
    ).stdout.strip() or "unknown"
    return f"{py}: {pyv}, torch {tov}"


def build() -> None:
    files = git_ignored_files(LINE_DIRS)
    per_dir: dict[str, list[str]] = {}
    for p in files:
        per_dir.setdefault(os.path.dirname(p).split("/")[0] + "/" + p.split("/")[1], []).append(p)

    with open(SHA_PATH, "w") as f:
        for p in files:
            f.write(f"{sha256_file(os.path.join(REPO, p))}  {p}\n")

    mrows = model_rows()
    md = []
    md.append("# 本机构建工件清单（I0 补充）\n")
    md.append("Schema：`local-artifacts-v1`。原始数据按约定不入 Git（`reports/**/raw/`、`models/` 均被忽略）；"
              "本清单登记其**路径、大小、mtime、SHA-256、生成版本与恢复入口**，用于换机/丢失后判定可复现性。"
              "由 `python3 scripts/local_artifact_manifest.py` 生成，勿手改；"
              "校验：`shasum -a 256 -c reports/LOCAL_ARTIFACTS.sha256`（逐文件）或 "
              "`python3 scripts/local_artifact_manifest.py --check`。\n")
    head = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    md.append(f"- 生成时间：{datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')}；记录 HEAD：`{head}`；分支：main")
    md.append(f"- 运行环境（实验基线 venv）：{env_label()}")
    md.append(f"- 被忽略工件总数：{len(files)}；总大小：{sum(os.path.getsize(os.path.join(REPO, p)) for p in files) / 1e6:.1f} MB\n")

    md.append("## 按任务线清单\n")
    md.append("| 目录 | 文件数 | 大小 | 入库 commit | 恢复/校验入口 |")
    md.append("|---|---:|---:|---|---|")
    for d in LINE_DIRS:
        ps = per_dir.get(d, [])
        size = sum(os.path.getsize(os.path.join(REPO, p)) for p in ps) if ps else 0
        commit, how = LINE_PROVENANCE[d]
        md.append(f"| `{d}` | {len(ps)} | {size / 1e6:.2f} MB | `{commit}` | {how} |")
    md.append("")

    md.append("## Checkpoint（.pt）\n")
    md.append("| 路径 | 大小 | mtime | SHA-256 | 说明 |")
    md.append("|---|---:|---|---|---|")
    for p in files:
        if not p.endswith(".pt"):
            continue
        full = os.path.join(REPO, p)
        mt = datetime.fromtimestamp(os.path.getmtime(full)).strftime("%Y-%m-%d %H:%M")
        note = CHECKPOINT_NOTES.get(p, "")
        md.append(f"| `{p}` | {os.path.getsize(full) / 1e6:.2f} MB | {mt} | `{sha256_file(full)}` | {note} |")
    md.append("")

    md.append("## 模型（`models/`，gitignored）\n")
    md.append("| 路径 | 大小 | SHA-256 | 说明 |")
    md.append("|---|---:|---|---|")
    for rel, size, sha, note in mrows:
        sha_s = f"`{sha}`" if sha != "-" else "-"
        md.append(f"| `{rel}` | {size / 1e6:.2f} MB | {sha_s} | {note} |")
    md.append("")
    md.append("备注：`models/Qwen2.5-7B` 权重不完整——目录内无 `model-*-of-*.safetensors`，仅 `.cache` 下载残片；"
              "使用该模型的实验需先 `huggingface-cli download Qwen/Qwen2.5-7B` 重取并重建本清单。"
              "018/019/020 的 RL checkpoint 为小策略网络权重（非 LLM），与上表独立。\n")

    md.append("## 已确认的完整性告警\n")
    md.append("- `reports/019-dynamic-rl/s19-2/raw/checkpoint.pt` 为恢复后覆盖态，恢复前快照已丢失（reviewer P0，C1 处理）。")
    md.append("- `reports/020-shared-pool/s20-2/raw/*.json` 的 reclaim 计数含重复计入（`shared_pool.py:216`），归档保留原样，重算口径见其 summary。")
    md.append("- 旧 raw 的 `prediction_error_ms` 方向为 `actual − predicted`，与 METRICS §15.8 相反；换算与两预测时点见 `reports/015-online/policy_summary.md`（A0）。")

    with open(MD_PATH, "w") as f:
        f.write("\n".join(md) + "\n")
    print(f"wrote {MD_PATH} and {SHA_PATH}: {len(files)} files, {len(mrows)} model entries")


def check() -> int:
    bad = 0
    with open(SHA_PATH) as f:
        for line in f:
            sha, _, rel = line.rstrip("\n").partition("  ")
            full = os.path.join(REPO, rel)
            if not os.path.isfile(full):
                print(f"MISSING  {rel}")
                bad += 1
            elif sha256_file(full) != sha:
                print(f"DRIFTED  {rel}")
                bad += 1
    print(f"check: {'FAIL' if bad else 'PASS'} ({bad} issues)")
    return 1 if bad else 0


if __name__ == "__main__":
    if "--check" in sys.argv:
        sys.exit(check())
    build()
