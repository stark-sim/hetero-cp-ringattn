"""011-thesis-repro: thesis consistency checker and repro manifest tooling.

Pure Python 3.9 stdlib; no third-party dependencies; zero Rust changes.
"""

__version__ = "0.1.0"

# Schema versions pinned by docs/specs/011-thesis-repro/spec.md (FR-1104 / FR-1105).
THESIS_CHECK_SCHEMA_VERSION = "thesis-consistency-v0"
REPRO_MANIFEST_SCHEMA_VERSION = "repro-manifest-v0"

# Figure spec schema pinned by docs/specs/012-thesis-finalize/plan.md (FR-1202).
THESIS_FIGURE_SCHEMA_VERSION = "thesis-figure-v0"
