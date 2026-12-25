"""E7 discrete-event scheduler simulator (010-e7-simulator).

Pure Python 3.9 stdlib.  The simulator is *model-level only*: its parameters
are calibrated from measured raw (005/006/008/009) and its outputs are always
tagged ``data_source=simulator:e7-discrete-event`` -- never reported as
physical measurements.  See docs/specs/010-e7-simulator/ and docs/METRICS.md
section 12.
"""

SIM_SCHEMA_VERSION = "e7-sim-v0"
CALIBRATION_SCHEMA_VERSION = "e7-calibration-v0"
VALIDATION_SCHEMA_VERSION = "e7-validation-v0"
SWEEP_SCHEMA_VERSION = "e7-sweep-v0"
SIM_DATA_SOURCE = "simulator:e7-discrete-event"
MIN_PREFILL_MS = 1.0

__all__ = [
    "SIM_SCHEMA_VERSION",
    "CALIBRATION_SCHEMA_VERSION",
    "VALIDATION_SCHEMA_VERSION",
    "SWEEP_SCHEMA_VERSION",
    "SIM_DATA_SOURCE",
    "MIN_PREFILL_MS",
]
