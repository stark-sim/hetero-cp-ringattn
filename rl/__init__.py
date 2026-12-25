"""007 rl-scheduling: decoupled rollout/learner scheduling prototype + E6 three-arm.

Local orchestrator is pure Python stdlib (this package); remote learner/rollout
scripts run on the GPU hosts over ssh.  Zero Rust changes.
"""

AUDIT_SCHEMA_VERSION = "rl-audit-v0"
EVENT_SCHEMA_VERSION = "rl-event-v0"
RUN_SCHEMA_VERSION = "rl-run-v0"
DATA_SOURCE = "measured:e6-rl"

MODEL = "Qwen2-0.5B"
MODEL_1_5B = "Qwen2.5-1.5B-Instruct"

STEPS = 16
PROMPTS_PER_STEP = 16
GROUP_SIZE = 4
MAX_NEW_TOKENS = 8
MAX_STALENESS = 2
EVAL_EVERY = 4

TRAIN_N = 64
EVAL_N = 32
SEED = 7

PRIMARY_TASK = "two_digit_add"
TASK_VARIANTS = ("two_digit_add", "small_add", "single_digit_add")
TASK_RANGES = {
    "two_digit_add": (10, 99),
    "small_add": (0, 20),
    "single_digit_add": (0, 9),
}
PROMPT_TEMPLATE = "Compute {a} + {b}. Reply with the integer only."

LORA_R = 8
LORA_ALPHA = 16
LORA_TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj")
LR = 1e-4
TEMPERATURE = 0.8
TOP_P = 0.95

WHITE_SSH = "stark@100.118.253.68"
LAPTOP_SSH = "stark@100.96.154.1"
PEARL_SSH = "stark@100.111.242.55"

# local-mac MLX/python candidates, in preference order (clean venv first)
LOCAL_MAC_PYTHON_CANDIDATES = (
    "~/.venv-rl-mlx/bin/python",
    "~/.venv-vllm-metal/bin/python",
)
