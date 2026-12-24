"""Mixed-workload bench harness v0 (trace generator, event schema, metrics).

Pure Python 3.9, no third-party dependencies.  See docs/METRICS.md for the
field-level definitions and the ``bench-event-v1`` event schema.
"""

SCHEMA_VERSION = "bench-event-v1"
METRICS_VERSION = "bench-metrics-v0"

__all__ = ["SCHEMA_VERSION", "METRICS_VERSION"]
