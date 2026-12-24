//! Worker capability registry for scheduler-v1 (003 FR-301).
//!
//! The coordinator's single source of truth for worker capacity and resource
//! descriptors. Workers report `WorkerCapabilities` via handshake v2 (or the
//! legacy 16-byte handshake, normalized to `unknown` backend/link hints).

use serde::{Deserialize, Deserializer, Serialize, Serializer};

/// Worker compute backend family reported in the handshake.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum WorkerBackendKind {
    Cuda,
    Rocm,
    Mps,
    Cpu,
    #[default]
    Unknown,
}

impl WorkerBackendKind {
    /// Normalize a free-form backend string; unknown values map to `Unknown`
    /// (never an error).
    pub fn from_str_lossy(value: &str) -> Self {
        match value.trim().to_ascii_lowercase().as_str() {
            "cuda" => Self::Cuda,
            "rocm" | "hip" => Self::Rocm,
            "mps" => Self::Mps,
            "cpu" => Self::Cpu,
            _ => Self::Unknown,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Cuda => "cuda",
            Self::Rocm => "rocm",
            Self::Mps => "mps",
            Self::Cpu => "cpu",
            Self::Unknown => "unknown",
        }
    }

    /// Derive the backend kind from a tch device.
    #[cfg(feature = "tch-backend")]
    pub fn from_device(device: tch::Device) -> Self {
        match device {
            tch::Device::Cuda(_) => Self::Cuda,
            tch::Device::Mps => Self::Mps,
            tch::Device::Cpu => Self::Cpu,
            _ => Self::Unknown,
        }
    }
}

impl Serialize for WorkerBackendKind {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_str(self.as_str())
    }
}

impl<'de> Deserialize<'de> for WorkerBackendKind {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let raw = String::deserialize(deserializer)?;
        Ok(Self::from_str_lossy(&raw))
    }
}

/// Network-locality hint for the link between worker and coordinator.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum LinkHint {
    Loopback,
    Lan,
    Tailscale,
    #[default]
    Unknown,
}

impl LinkHint {
    /// Normalize a free-form link string; unknown values map to `Unknown`.
    pub fn from_str_lossy(value: &str) -> Self {
        match value.trim().to_ascii_lowercase().as_str() {
            "loopback" | "local" => Self::Loopback,
            "lan" => Self::Lan,
            "tailscale" | "ts" => Self::Tailscale,
            _ => Self::Unknown,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Loopback => "loopback",
            Self::Lan => "lan",
            Self::Tailscale => "tailscale",
            Self::Unknown => "unknown",
        }
    }
}

impl Serialize for LinkHint {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_str(self.as_str())
    }
}

impl<'de> Deserialize<'de> for LinkHint {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let raw = String::deserialize(deserializer)?;
        Ok(Self::from_str_lossy(&raw))
    }
}

/// Capabilities reported by one worker in handshake v2 (and echoed by `GET /workers`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WorkerCapabilities {
    pub domain_id: u64,
    pub capacity_mb: u64,
    #[serde(default)]
    pub backend: WorkerBackendKind,
    #[serde(default)]
    pub link_hint: LinkHint,
}

/// Errors from building a `WorkerRegistry` (all fail-closed).
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum RegistryError {
    #[error("worker registry must not be empty")]
    Empty,
    #[error("duplicate domain_id {domain_id} in worker registry")]
    DuplicateDomain { domain_id: u64 },
}

/// Effective capacity after subtracting the per-domain activation workspace
/// reserve. The `u64::MAX` sentinel ("capacity unknown") is preserved so that
/// downstream admission keeps failing closed instead of becoming a huge budget.
pub fn effective_capacity_mb(capacity_mb: u64, reserve_mb: u64) -> u64 {
    if capacity_mb == u64::MAX {
        u64::MAX
    } else {
        capacity_mb.saturating_sub(reserve_mb)
    }
}

/// Sorted, deduplicated view over every connected worker's capabilities.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WorkerRegistry {
    workers: Vec<WorkerCapabilities>,
}

impl WorkerRegistry {
    /// Build a registry from raw capabilities. Rejects empty input and
    /// duplicate `domain_id`s; sorts by `domain_id` ascending.
    pub fn from_capabilities(
        mut workers: Vec<WorkerCapabilities>,
    ) -> Result<Self, RegistryError> {
        if workers.is_empty() {
            return Err(RegistryError::Empty);
        }
        workers.sort_by_key(|w| w.domain_id);
        for pair in workers.windows(2) {
            if pair[0].domain_id == pair[1].domain_id {
                return Err(RegistryError::DuplicateDomain {
                    domain_id: pair[0].domain_id,
                });
            }
        }
        Ok(Self { workers })
    }

    /// Raw capacities in MB, ordered by `domain_id`.
    pub fn capacities_mb(&self) -> Vec<u64> {
        self.workers.iter().map(|w| w.capacity_mb).collect()
    }

    /// Reserve-adjusted capacities in MB, ordered by `domain_id`.
    pub fn effective_capacities_mb(&self, reserve_mb: u64) -> Vec<u64> {
        self.workers
            .iter()
            .map(|w| effective_capacity_mb(w.capacity_mb, reserve_mb))
            .collect()
    }

    pub fn workers(&self) -> &[WorkerCapabilities] {
        &self.workers
    }

    pub fn domains(&self) -> Vec<u64> {
        self.workers.iter().map(|w| w.domain_id).collect()
    }

    pub fn len(&self) -> usize {
        self.workers.len()
    }

    pub fn is_empty(&self) -> bool {
        self.workers.is_empty()
    }

    /// Human-readable one-line summary for startup logs.
    pub fn summary_line(&self) -> String {
        self.workers
            .iter()
            .map(|w| {
                format!(
                    "domain{} capacity={}MB backend={} link={}",
                    w.domain_id,
                    w.capacity_mb,
                    w.backend.as_str(),
                    w.link_hint.as_str()
                )
            })
            .collect::<Vec<_>>()
            .join("; ")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn caps(domain_id: u64, capacity_mb: u64) -> WorkerCapabilities {
        WorkerCapabilities {
            domain_id,
            capacity_mb,
            backend: WorkerBackendKind::Unknown,
            link_hint: LinkHint::Unknown,
        }
    }

    #[test]
    fn registry_sorts_by_domain_id_and_exposes_capacities() {
        let reg = WorkerRegistry::from_capabilities(vec![caps(1, 6680), caps(0, 8192)]).unwrap();
        assert_eq!(reg.domains(), vec![0, 1]);
        assert_eq!(reg.capacities_mb(), vec![8192, 6680]);
        assert_eq!(reg.len(), 2);
        assert!(!reg.is_empty());
    }

    #[test]
    fn registry_rejects_duplicate_domain_ids() {
        let err = WorkerRegistry::from_capabilities(vec![caps(0, 8192), caps(0, 4096)]).unwrap_err();
        assert_eq!(err, RegistryError::DuplicateDomain { domain_id: 0 });
    }

    #[test]
    fn registry_rejects_empty_input() {
        let err = WorkerRegistry::from_capabilities(vec![]).unwrap_err();
        assert_eq!(err, RegistryError::Empty);
    }

    #[test]
    fn effective_capacities_subtract_reserve_but_preserve_unknown_sentinel() {
        let reg = WorkerRegistry::from_capabilities(vec![caps(0, 8192), caps(1, u64::MAX)]).unwrap();
        assert_eq!(reg.effective_capacities_mb(1536), vec![6656, u64::MAX]);
        // Saturating subtraction: a reserve larger than capacity floors at 0,
        // never wraps.
        assert_eq!(reg.effective_capacities_mb(10_000), vec![0, u64::MAX]);
        assert_eq!(effective_capacity_mb(100, 1536), 0);
        assert_eq!(effective_capacity_mb(u64::MAX, 1536), u64::MAX);
    }

    #[test]
    fn unknown_enum_strings_normalize_to_unknown() {
        assert_eq!(WorkerBackendKind::from_str_lossy("CUDA"), WorkerBackendKind::Cuda);
        assert_eq!(WorkerBackendKind::from_str_lossy("hip"), WorkerBackendKind::Rocm);
        assert_eq!(WorkerBackendKind::from_str_lossy("tpu"), WorkerBackendKind::Unknown);
        assert_eq!(WorkerBackendKind::from_str_lossy(""), WorkerBackendKind::Unknown);
        assert_eq!(LinkHint::from_str_lossy("tailscale"), LinkHint::Tailscale);
        assert_eq!(LinkHint::from_str_lossy("local"), LinkHint::Loopback);
        assert_eq!(LinkHint::from_str_lossy("carrier-pigeon"), LinkHint::Unknown);
    }

    #[test]
    fn capabilities_serde_roundtrip_and_lossy_enum_deserialization() {
        let cap = WorkerCapabilities {
            domain_id: 1,
            capacity_mb: 6633,
            backend: WorkerBackendKind::Cuda,
            link_hint: LinkHint::Tailscale,
        };
        let json = serde_json::to_string(&cap).unwrap();
        assert!(json.contains("\"backend\":\"cuda\""));
        assert!(json.contains("\"link_hint\":\"tailscale\""));
        let back: WorkerCapabilities = serde_json::from_str(&json).unwrap();
        assert_eq!(back, cap);

        // Unknown strings normalize instead of failing deserialization, and
        // missing fields default to Unknown.
        let lenient: WorkerCapabilities = serde_json::from_str(
            r#"{"domain_id":0,"capacity_mb":8192,"backend":"tpu","link_hint":"weird"}"#,
        )
        .unwrap();
        assert_eq!(lenient.backend, WorkerBackendKind::Unknown);
        assert_eq!(lenient.link_hint, LinkHint::Unknown);

        let minimal: WorkerCapabilities =
            serde_json::from_str(r#"{"domain_id":0,"capacity_mb":8192}"#).unwrap();
        assert_eq!(minimal.backend, WorkerBackendKind::Unknown);
        assert_eq!(minimal.link_hint, LinkHint::Unknown);
    }

    #[test]
    fn summary_line_lists_each_worker() {
        let reg = WorkerRegistry::from_capabilities(vec![
            WorkerCapabilities {
                domain_id: 0,
                capacity_mb: 8192,
                backend: WorkerBackendKind::Mps,
                link_hint: LinkHint::Loopback,
            },
            WorkerCapabilities {
                domain_id: 1,
                capacity_mb: 6633,
                backend: WorkerBackendKind::Cuda,
                link_hint: LinkHint::Tailscale,
            },
        ])
        .unwrap();
        let line = reg.summary_line();
        assert!(line.contains("domain0 capacity=8192MB backend=mps link=loopback"));
        assert!(line.contains("domain1 capacity=6633MB backend=cuda link=tailscale"));
    }

    #[cfg(feature = "tch-backend")]
    #[test]
    fn backend_kind_from_device_maps_known_devices() {
        assert_eq!(
            WorkerBackendKind::from_device(tch::Device::Cpu),
            WorkerBackendKind::Cpu
        );
        assert_eq!(
            WorkerBackendKind::from_device(tch::Device::Mps),
            WorkerBackendKind::Mps
        );
        assert_eq!(
            WorkerBackendKind::from_device(tch::Device::Cuda(0)),
            WorkerBackendKind::Cuda
        );
    }
}
