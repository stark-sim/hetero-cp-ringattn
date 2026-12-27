"""015 scheduling-core: joint heterogeneous scheduling modules (FR-1501..FR-1505).

Pure Python 3.9 stdlib.  Lives alongside (and never modifies) the E7 engine
``sim/engine.py`` which stays the regression anchor for L0 baselines.
Outputs are model-level records tagged with their schema versions and parameter
provenance -- never physical measurements.  See docs/specs/015-scheduling-core/.
"""

JOINT_SCHEMA_VERSION = "hcp-joint-v0"
TASK_SCHEMA_VERSION = "hcp-task-v0"
PLAN_SCHEMA_VERSION = "hcp-plan-candidate-v0"
DECISION_SCHEMA_VERSION = "hcp-decision-log-v0"
OUTCOME_SCHEMA_VERSION = "hcp-decision-outcome-v0"
RESOURCE_VIEW_SCHEMA_VERSION = "hcp-resource-view-v0"
ESTIMATE_SCHEMA_VERSION = "hcp-plan-estimate-v0"
JOINT_DATA_SOURCE = "simulator:015-joint"

__all__ = [
    "JOINT_SCHEMA_VERSION",
    "TASK_SCHEMA_VERSION",
    "PLAN_SCHEMA_VERSION",
    "DECISION_SCHEMA_VERSION",
    "OUTCOME_SCHEMA_VERSION",
    "RESOURCE_VIEW_SCHEMA_VERSION",
    "ESTIMATE_SCHEMA_VERSION",
    "JOINT_DATA_SOURCE",
]
