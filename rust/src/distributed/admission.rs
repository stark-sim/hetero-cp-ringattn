//! 【KV 字节准入模型（003 FR-302）】
//!
//! Pure-function admission model for the HTTP service path. Splits a request's
//! KV byte demand into explicit components and checks them against raw worker
//! capacity before any worker sees a `Prefill` command:
//!
//! - **P** (`p_kv_bytes_per_domain`): prompt prefix KV — `layers * chunk_tokens
//!   * bytes_per_token_per_layer`.
//! - **D** (`d_kv_bytes_per_domain`): decode growth KV planned by the frozen
//!   decode schedule (plus keep_kv continuation headroom) —
//!   `sum_l (layer_capacity - chunk_tokens) * bytes_per_token_per_layer`.
//! - **workspace** (`workspace_bytes_per_domain`): fixed per-domain activation
//!   workspace reserve (`--activation-reserve-mb`, default 1536 MiB).
//!
//! Verdict per domain (atomic across domains, fail-closed):
//! `active_kv + total_kv + workspace <= capacity_bytes`, where
//! `total_kv = P + D` (numerically `sum_l layer_capacity * bytes_per_token_per_layer`).
//! The first domain that exceeds capacity decides the `CapacityExceeded` error.
//!
//! Also hosts the active-request KV byte ledger (`ActiveKvReservation`) and its
//! RAII release guard (`ReservationGuard`), moved here from coordinator.rs so
//! the admission model and its accounting live together.
//!
//! See `docs/CAPACITY_MODEL.md` for the formulas, measured parameter sources,
//! calibration steps, and explicit unverified claims.

use std::collections::HashMap;

/// Binary megabytes: every capacity in this module is MiB-based.
pub const BYTES_PER_MIB: u64 = 1024 * 1024;

/// KV cache geometry of a single transformer layer (GQA/MHA).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KvGeometry {
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub element_size_bytes: usize,
}

impl KvGeometry {
    /// Persistent K/V payload bytes for one token in one layer: one K row and
    /// one V row, each `num_kv_heads * head_dim * element_size_bytes`.
    ///
    /// Excludes allocator rounding, host-side position metadata, activations,
    /// and transient attention workspaces (those are `workspace`).
    pub fn bytes_per_token_per_layer(&self) -> Result<u64, AdmissionError> {
        if self.num_kv_heads == 0 || self.head_dim == 0 || self.element_size_bytes == 0 {
            return Err(AdmissionError::ZeroKvGeometry);
        }
        let bytes = 2_u128
            .checked_mul(self.num_kv_heads as u128)
            .and_then(|bytes| bytes.checked_mul(self.head_dim as u128))
            .and_then(|bytes| bytes.checked_mul(self.element_size_bytes as u128))
            .and_then(|bytes| u64::try_from(bytes).ok())
            .ok_or(AdmissionError::ArithmeticOverflow)?;
        Ok(bytes)
    }
}

/// Fail-closed admission errors. Every invalid input maps to an explicit
/// variant; nothing is silently clamped or rebalanced.
#[derive(Debug, thiserror::Error, PartialEq, Eq)]
pub enum AdmissionError {
    #[error("KV admission requires at least one domain")]
    NoDomains,
    #[error("KV admission domain count mismatch: {domains} domains vs {capacities} entries")]
    CountMismatch { domains: usize, capacities: usize },
    #[error("KV admission requires at least one layer")]
    NoLayers,
    #[error("KV admission domain {domain} has {actual} layers, expected {expected}")]
    LayerCountMismatch {
        domain: usize,
        expected: usize,
        actual: usize,
    },
    #[error(
        "KV admission domain {domain} layer {layer}: chunk {chunk_tokens} tokens exceeds layer capacity {layer_capacity}"
    )]
    InvalidLayerPlan {
        domain: usize,
        layer: usize,
        chunk_tokens: usize,
        layer_capacity: usize,
    },
    #[error("KV admission requires non-zero KV heads, head dimension, and element bytes")]
    ZeroKvGeometry,
    #[error("KV admission arithmetic overflow")]
    ArithmeticOverflow,
    #[error("KV admission domain {domain} reported unknown capacity")]
    UnknownCapacity { domain: usize },
    #[error(
        "KV admission domain {domain}: active={active_kv_bytes} + required_kv={required_kv_bytes} + workspace={workspace_bytes} > capacity={capacity_bytes} bytes"
    )]
    CapacityExceeded {
        domain: usize,
        active_kv_bytes: u64,
        required_kv_bytes: u64,
        workspace_bytes: u64,
        capacity_bytes: u64,
    },
}

/// Explicit P / D / workspace breakdown for one candidate request.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DemandEstimate {
    pub bytes_per_token_per_layer: u64,
    pub p_kv_bytes_per_domain: Vec<u64>,
    pub d_kv_bytes_per_domain: Vec<u64>,
    pub workspace_bytes_per_domain: Vec<u64>,
    pub total_kv_bytes_per_domain: Vec<u64>,
}

/// Convert the per-domain activation workspace reserve from MiB to bytes.
pub fn workspace_bytes(workspace_reserve_mb: u64) -> Result<u64, AdmissionError> {
    workspace_reserve_mb
        .checked_mul(BYTES_PER_MIB)
        .ok_or(AdmissionError::ArithmeticOverflow)
}

fn checked_token_layer_bytes(
    token_layer_units: u128,
    bytes_per_token_per_layer: u64,
) -> Result<u64, AdmissionError> {
    token_layer_units
        .checked_mul(bytes_per_token_per_layer as u128)
        .and_then(|bytes| u64::try_from(bytes).ok())
        .ok_or(AdmissionError::ArithmeticOverflow)
}

/// Raw handshake capacities (MiB) to bytes. `u64::MAX` is the legacy
/// query-failure sentinel; a hard admission cannot prove a bound from it.
fn raw_capacity_bytes(raw_capacity_mb: &[u64]) -> Result<Vec<u64>, AdmissionError> {
    raw_capacity_mb
        .iter()
        .enumerate()
        .map(|(domain, &capacity_mb)| {
            if capacity_mb == u64::MAX {
                return Err(AdmissionError::UnknownCapacity { domain });
            }
            capacity_mb
                .checked_mul(BYTES_PER_MIB)
                .ok_or(AdmissionError::ArithmeticOverflow)
        })
        .collect()
}

/// Evaluate one candidate request against raw worker capacity.
///
/// The candidate's per-domain per-layer KV plan (`layer_kv_capacities`, from
/// `service_layer_capacities_sd`: prompt prefix + frozen decode schedule +
/// keep_kv continuation headroom) must satisfy `layer_capacity >= chunk_tokens`
/// on every layer. The request is admitted only if, on every domain,
/// `active_kv + (P + D) + workspace <= raw_capacity`, where `P = layers *
/// chunk_tokens * bytes_per_token_per_layer` and `D = sum_l (layer_capacity -
/// chunk_tokens) * bytes_per_token_per_layer`. Any domain over budget rejects
/// the whole request (atomic, no partial admission, no rebalancing).
pub fn evaluate_demand(
    raw_capacity_mb: &[u64],
    active_kv_bytes: &[u64],
    chunk_sizes: &[usize],
    layer_kv_capacities: &[Vec<usize>],
    geom: KvGeometry,
    workspace_reserve_mb: u64,
) -> Result<DemandEstimate, AdmissionError> {
    let domains = chunk_sizes.len();
    if domains == 0 {
        return Err(AdmissionError::NoDomains);
    }
    if raw_capacity_mb.len() != domains {
        return Err(AdmissionError::CountMismatch {
            domains,
            capacities: raw_capacity_mb.len(),
        });
    }
    if active_kv_bytes.len() != domains {
        return Err(AdmissionError::CountMismatch {
            domains,
            capacities: active_kv_bytes.len(),
        });
    }
    if layer_kv_capacities.len() != domains {
        return Err(AdmissionError::CountMismatch {
            domains,
            capacities: layer_kv_capacities.len(),
        });
    }
    let layers = layer_kv_capacities[0].len();
    if layers == 0 {
        return Err(AdmissionError::NoLayers);
    }
    for (domain, layer_capacities) in layer_kv_capacities.iter().enumerate() {
        if layer_capacities.len() != layers {
            return Err(AdmissionError::LayerCountMismatch {
                domain,
                expected: layers,
                actual: layer_capacities.len(),
            });
        }
    }

    let bytes_per_token_per_layer = geom.bytes_per_token_per_layer()?;
    let workspace = workspace_bytes(workspace_reserve_mb)?;
    let capacities = raw_capacity_bytes(raw_capacity_mb)?;

    let mut p_kv_bytes_per_domain = Vec::with_capacity(domains);
    let mut d_kv_bytes_per_domain = Vec::with_capacity(domains);
    let mut total_kv_bytes_per_domain = Vec::with_capacity(domains);
    for domain in 0..domains {
        let chunk_tokens = chunk_sizes[domain];
        let layer_capacities = &layer_kv_capacities[domain];
        let mut decode_token_units = 0_u128;
        for (layer, &layer_capacity) in layer_capacities.iter().enumerate() {
            if layer_capacity < chunk_tokens {
                return Err(AdmissionError::InvalidLayerPlan {
                    domain,
                    layer,
                    chunk_tokens,
                    layer_capacity,
                });
            }
            decode_token_units = decode_token_units
                .checked_add((layer_capacity - chunk_tokens) as u128)
                .ok_or(AdmissionError::ArithmeticOverflow)?;
        }
        let prompt_token_units = (layers as u128)
            .checked_mul(chunk_tokens as u128)
            .ok_or(AdmissionError::ArithmeticOverflow)?;
        let p_kv = checked_token_layer_bytes(prompt_token_units, bytes_per_token_per_layer)?;
        let d_kv = checked_token_layer_bytes(decode_token_units, bytes_per_token_per_layer)?;
        let total_kv = p_kv
            .checked_add(d_kv)
            .ok_or(AdmissionError::ArithmeticOverflow)?;
        let active = active_kv_bytes[domain];
        let required_with_overhead = active
            .checked_add(total_kv)
            .and_then(|bytes| bytes.checked_add(workspace))
            .ok_or(AdmissionError::ArithmeticOverflow)?;
        if required_with_overhead > capacities[domain] {
            return Err(AdmissionError::CapacityExceeded {
                domain,
                active_kv_bytes: active,
                required_kv_bytes: total_kv,
                workspace_bytes: workspace,
                capacity_bytes: capacities[domain],
            });
        }
        p_kv_bytes_per_domain.push(p_kv);
        d_kv_bytes_per_domain.push(d_kv);
        total_kv_bytes_per_domain.push(total_kv);
    }

    Ok(DemandEstimate {
        bytes_per_token_per_layer,
        p_kv_bytes_per_domain,
        d_kv_bytes_per_domain,
        workspace_bytes_per_domain: vec![workspace; domains],
        total_kv_bytes_per_domain,
    })
}

/// Per-domain KV byte budgets for the active-request ledger: raw capacity in
/// bytes minus the activation workspace reserve (saturating at 0 so a reserve
/// larger than capacity yields an unusable budget instead of wrapping).
pub fn kv_budgets_bytes(
    raw_capacity_mb: &[u64],
    workspace_reserve_mb: u64,
) -> Result<Vec<u64>, AdmissionError> {
    if raw_capacity_mb.is_empty() {
        return Err(AdmissionError::NoDomains);
    }
    let workspace = workspace_bytes(workspace_reserve_mb)?;
    let capacities = raw_capacity_bytes(raw_capacity_mb)?;
    Ok(capacities
        .into_iter()
        .map(|capacity| capacity.saturating_sub(workspace))
        .collect())
}

/// Per-request KV byte occupancy ledger for the HTTP service loop.
///
/// Tracks how many bytes each worker's KV budget is currently reserved by
/// active requests. A request is admitted only if, on every domain, the active
/// sum plus its own reservation stays within the worker budget. This is
/// correctness accounting only — no paging, preemption, priority, eviction,
/// or repair planning.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ActiveKvReservation {
    budgets: Vec<u64>,
    per_domain_used: Vec<u64>,
    by_request: HashMap<u64, Vec<u64>>,
}

impl ActiveKvReservation {
    pub fn new(budgets: Vec<u64>) -> Self {
        let domains = budgets.len();
        Self {
            budgets,
            per_domain_used: vec![0; domains],
            by_request: HashMap::new(),
        }
    }

    /// Atomically reserve `required` bytes across all domains for `request_id`.
    /// Succeeds only if every domain stays within budget; on failure nothing is
    /// recorded. A live request cannot reserve twice.
    pub fn try_reserve(&mut self, request_id: u64, required: &[u64]) -> Result<(), String> {
        if self.by_request.contains_key(&request_id) {
            return Err(format!("request {request_id} already has a KV reservation"));
        }
        if required.len() != self.budgets.len() {
            return Err(format!(
                "request {request_id} reservation has {} domains, ledger has {}",
                required.len(),
                self.budgets.len()
            ));
        }
        let mut used = self.per_domain_used.clone();
        for (domain, &bytes) in required.iter().enumerate() {
            used[domain] = used[domain].checked_add(bytes).ok_or_else(|| {
                format!("request {request_id} KV reservation overflow on domain {domain}")
            })?;
            if used[domain] > self.budgets[domain] {
                return Err(format!(
                    "request {request_id} KV reservation exceeds budget on domain {domain}: active+new={} budget={}",
                    used[domain], self.budgets[domain]
                ));
            }
        }
        self.per_domain_used = used;
        self.by_request.insert(request_id, required.to_vec());
        Ok(())
    }

    /// Release one request's reservation exactly once. Repeated release of the
    /// same id is a no-op; unknown ids are ignored, so accounting never goes
    /// negative.
    pub fn release(&mut self, request_id: u64) {
        let Some(required) = self.by_request.remove(&request_id) else {
            return;
        };
        for (domain, &bytes) in required.iter().enumerate() {
            self.per_domain_used[domain] = self.per_domain_used[domain].saturating_sub(bytes);
        }
    }

    pub fn reserved_bytes(&self, request_id: u64) -> Option<&[u64]> {
        self.by_request.get(&request_id).map(Vec::as_slice)
    }

    pub fn used_bytes(&self) -> &[u64] {
        &self.per_domain_used
    }

    pub fn budgets(&self) -> &[u64] {
        &self.budgets
    }

    /// Remaining per-domain budget after active reservations.
    pub fn free_bytes(&self) -> Vec<u64> {
        self.budgets
            .iter()
            .zip(&self.per_domain_used)
            .map(|(&budget, &used)| budget.saturating_sub(used))
            .collect()
    }
}

/// RAII guard: releases the reservation if prefill fails after reserving, and
/// keeps it once the request is admitted. Guarantees exactly-once release on
/// every error path without scattering manual cleanup.
pub struct ReservationGuard<'a> {
    pub ledger: &'a mut ActiveKvReservation,
    pub request_id: u64,
    pub committed: bool,
}

impl<'a> ReservationGuard<'a> {
    pub fn new(ledger: &'a mut ActiveKvReservation, request_id: u64) -> Self {
        Self {
            ledger,
            request_id,
            committed: false,
        }
    }
}

impl Drop for ReservationGuard<'_> {
    fn drop(&mut self) {
        if !self.committed {
            self.ledger.release(self.request_id);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const QWEN_LAYERS: usize = 24;
    const QWEN_KV_HEADS: usize = 2;
    const QWEN_HEAD_DIM: usize = 64;
    const BF16_BYTES: usize = 2;
    /// 2 (K+V) * 2 kv_heads * 64 head_dim * 2 bytes = 512 bytes per token per
    /// layer (Qwen2-0.5B geometry).
    const QWEN_BYTES_PER_TOKEN_PER_LAYER: u64 = 512;

    fn qwen_geometry() -> KvGeometry {
        KvGeometry {
            num_kv_heads: QWEN_KV_HEADS,
            head_dim: QWEN_HEAD_DIM,
            element_size_bytes: BF16_BYTES,
        }
    }

    /// 3 domains, chunks [1, 3, 2], uniform per-layer capacities [3, 5, 2].
    fn three_domain_plan() -> (Vec<usize>, Vec<Vec<usize>>) {
        let chunk_sizes = vec![1usize, 3, 2];
        let layer_capacities = vec![
            vec![3usize; QWEN_LAYERS],
            vec![5usize; QWEN_LAYERS],
            vec![2usize; QWEN_LAYERS],
        ];
        (chunk_sizes, layer_capacities)
    }

    #[test]
    fn workspace_bytes_uses_binary_mib_and_detects_overflow() {
        assert_eq!(workspace_bytes(0).unwrap(), 0);
        assert_eq!(workspace_bytes(1).unwrap(), BYTES_PER_MIB);
        assert_eq!(workspace_bytes(1536).unwrap(), 1536 * BYTES_PER_MIB);
        assert_eq!(
            workspace_bytes(u64::MAX),
            Err(AdmissionError::ArithmeticOverflow)
        );
    }

    #[test]
    fn evaluate_demand_decomposes_p_d_workspace_for_24_layers_three_domains() {
        let (chunk_sizes, layer_capacities) = three_domain_plan();
        let estimate = evaluate_demand(
            &[4096, 8192, 4096],
            &[0, 0, 0],
            &chunk_sizes,
            &layer_capacities,
            qwen_geometry(),
            1,
        )
        .unwrap();

        assert_eq!(
            estimate.bytes_per_token_per_layer,
            QWEN_BYTES_PER_TOKEN_PER_LAYER
        );
        // domain 0: chunk 1, cap 3 -> p=24*1*512=12288, d=24*(3-1)*512=24576
        // domain 1: chunk 3, cap 5 -> p=24*3*512=36864, d=24*(5-3)*512=24576
        // domain 2: chunk 2, cap 2 -> p=24*2*512=24576, d=0
        assert_eq!(
            estimate.p_kv_bytes_per_domain,
            vec![12_288, 36_864, 24_576]
        );
        assert_eq!(estimate.d_kv_bytes_per_domain, vec![24_576, 24_576, 0]);
        assert_eq!(
            estimate.total_kv_bytes_per_domain,
            vec![36_864, 61_440, 24_576]
        );
        assert_eq!(estimate.workspace_bytes_per_domain, vec![BYTES_PER_MIB; 3]);

        // total_kv (= P + D = sum_l layer_capacity * bptpl) must be numerically
        // identical to the legacy per-layer-sum admission requirement.
        let legacy = crate::capacity::admit_reserved_kv_bytes(
            &layer_capacities,
            &[u64::MAX; 3],
            QWEN_KV_HEADS,
            QWEN_HEAD_DIM,
            BF16_BYTES,
        )
        .unwrap();
        assert_eq!(
            estimate.total_kv_bytes_per_domain,
            legacy.required_bytes_per_domain
        );
    }

    #[test]
    fn evaluate_demand_rejects_one_byte_over_capacity_with_exact_numbers() {
        let (chunk_sizes, layer_capacities) = three_domain_plan();
        let capacity_bytes: u64 = 2 * BYTES_PER_MIB;
        let total_kv: u64 = 24 * 3 * QWEN_BYTES_PER_TOKEN_PER_LAYER;
        // active + total_kv == capacity fits exactly; one more byte is over.
        let active_exact = capacity_bytes - total_kv;
        let active_over = active_exact + 1;

        let error = evaluate_demand(
            &[2, 4096, 4096],
            &[active_over, 0, 0],
            &chunk_sizes,
            &layer_capacities,
            qwen_geometry(),
            0,
        )
        .unwrap_err();
        assert_eq!(
            error,
            AdmissionError::CapacityExceeded {
                domain: 0,
                active_kv_bytes: active_over,
                required_kv_bytes: total_kv,
                workspace_bytes: 0,
                capacity_bytes,
            }
        );

        // Exactly at capacity still fits (boundary is inclusive).
        let fit = evaluate_demand(
            &[2, 4096, 4096],
            &[active_exact, 0, 0],
            &chunk_sizes,
            &layer_capacities,
            qwen_geometry(),
            0,
        )
        .unwrap();
        assert_eq!(fit.total_kv_bytes_per_domain[0], total_kv);
    }

    #[test]
    fn evaluate_demand_checks_active_plus_new_plus_workspace_jointly() {
        let (chunk_sizes, layer_capacities) = three_domain_plan();
        let workspace = workspace_bytes(1).unwrap();
        let capacity_bytes: u64 = 2 * BYTES_PER_MIB;
        let total_kv_domain1: u64 = 61_440;
        let active_exact = capacity_bytes - workspace - total_kv_domain1;

        // active + new + workspace == capacity: fits on the boundary.
        evaluate_demand(
            &[4096, 2, 4096],
            &[0, active_exact, 0],
            &chunk_sizes,
            &layer_capacities,
            qwen_geometry(),
            1,
        )
        .unwrap();

        // One byte more active load violates the joint budget on domain 1.
        let error = evaluate_demand(
            &[4096, 2, 4096],
            &[0, active_exact + 1, 0],
            &chunk_sizes,
            &layer_capacities,
            qwen_geometry(),
            1,
        )
        .unwrap_err();
        assert_eq!(
            error,
            AdmissionError::CapacityExceeded {
                domain: 1,
                active_kv_bytes: active_exact + 1,
                required_kv_bytes: total_kv_domain1,
                workspace_bytes: workspace,
                capacity_bytes,
            }
        );
    }

    #[test]
    fn evaluate_demand_reports_first_exceeded_domain() {
        let (chunk_sizes, layer_capacities) = three_domain_plan();
        // Domain 0 fits (2 MiB - 1 MiB workspace leaves room for 36864 bytes),
        // domains 1 and 2 both exceed (1 MiB capacity is fully consumed by the
        // 1 MiB workspace). The first exceeded domain (1) is reported.
        let error = evaluate_demand(
            &[2, 1, 1],
            &[0, 0, 0],
            &chunk_sizes,
            &layer_capacities,
            qwen_geometry(),
            1,
        )
        .unwrap_err();
        assert_eq!(
            error,
            AdmissionError::CapacityExceeded {
                domain: 1,
                active_kv_bytes: 0,
                required_kv_bytes: 61_440,
                workspace_bytes: BYTES_PER_MIB,
                capacity_bytes: BYTES_PER_MIB,
            }
        );
    }

    #[test]
    fn evaluate_demand_rejects_invalid_inputs_fail_closed() {
        let geom = qwen_geometry();
        let caps = vec![vec![2usize; QWEN_LAYERS]];

        // No domains.
        assert_eq!(
            evaluate_demand(&[], &[], &[], &[], geom, 0),
            Err(AdmissionError::NoDomains)
        );

        // Count mismatches for capacities, active load, and layer plan.
        assert_eq!(
            evaluate_demand(&[4096, 4096], &[0], &[1], &caps, geom, 0),
            Err(AdmissionError::CountMismatch {
                domains: 1,
                capacities: 2,
            })
        );
        assert_eq!(
            evaluate_demand(&[4096], &[0, 0], &[1], &caps, geom, 0),
            Err(AdmissionError::CountMismatch {
                domains: 1,
                capacities: 2,
            })
        );
        assert_eq!(
            evaluate_demand(&[4096], &[0], &[1], &[], geom, 0),
            Err(AdmissionError::CountMismatch {
                domains: 1,
                capacities: 0,
            })
        );

        // No layers / inconsistent layer counts.
        assert_eq!(
            evaluate_demand(&[4096], &[0], &[1], &[vec![]], geom, 0),
            Err(AdmissionError::NoLayers)
        );
        let inconsistent = vec![vec![2usize; QWEN_LAYERS], vec![2usize; QWEN_LAYERS - 1]];
        assert_eq!(
            evaluate_demand(&[4096, 4096], &[0, 0], &[1, 1], &inconsistent, geom, 0),
            Err(AdmissionError::LayerCountMismatch {
                domain: 1,
                expected: QWEN_LAYERS,
                actual: QWEN_LAYERS - 1,
            })
        );

        // Zero geometry.
        let zero_geometry = KvGeometry {
            num_kv_heads: 0,
            ..geom
        };
        assert_eq!(
            evaluate_demand(&[4096], &[0], &[1], &caps, zero_geometry, 0),
            Err(AdmissionError::ZeroKvGeometry)
        );
        assert_eq!(
            evaluate_demand(
                &[4096],
                &[0],
                &[1],
                &caps,
                KvGeometry {
                    element_size_bytes: 0,
                    ..geom
                },
                0
            ),
            Err(AdmissionError::ZeroKvGeometry)
        );

        // Layer plan smaller than the prompt chunk: rejected with location.
        let mut bad_plan = vec![vec![2usize; QWEN_LAYERS]];
        bad_plan[0][5] = 0;
        assert_eq!(
            evaluate_demand(&[4096], &[0], &[1], &bad_plan, geom, 0),
            Err(AdmissionError::InvalidLayerPlan {
                domain: 0,
                layer: 5,
                chunk_tokens: 1,
                layer_capacity: 0,
            })
        );

        // Unknown capacity sentinel (legacy query-failure value).
        assert_eq!(
            evaluate_demand(
                &[4096, u64::MAX],
                &[0, 0],
                &[1, 1],
                &[vec![2usize; QWEN_LAYERS], vec![2usize; QWEN_LAYERS]],
                geom,
                0
            ),
            Err(AdmissionError::UnknownCapacity { domain: 1 })
        );

        // Capacity unit overflow.
        assert_eq!(
            evaluate_demand(&[u64::MAX - 1], &[0], &[1], &caps, geom, 0),
            Err(AdmissionError::ArithmeticOverflow)
        );

        // Token-layer arithmetic overflow (D side).
        assert_eq!(
            evaluate_demand(&[4096], &[0], &[1], &[vec![usize::MAX]], geom, 0),
            Err(AdmissionError::ArithmeticOverflow)
        );
    }

    #[test]
    fn evaluate_demand_accepts_realistic_two_domain_qwen_256_prompt() {
        // M0.3 handshake capacities: Mac MPS 8192 MiB + laptop RTX 4060
        // 6633 MiB, 1536 MiB activation reserve. Prompt 256 split [128, 128],
        // illustrating 2 / 1 decode positions per layer on domains 0 / 1.
        let chunk_sizes = [128usize, 128];
        let layer_capacities = vec![vec![130usize; QWEN_LAYERS], vec![129usize; QWEN_LAYERS]];
        let estimate = evaluate_demand(
            &[8192, 6633],
            &[0, 0],
            &chunk_sizes,
            &layer_capacities,
            qwen_geometry(),
            1536,
        )
        .unwrap();
        assert_eq!(
            estimate.workspace_bytes_per_domain,
            vec![1536 * BYTES_PER_MIB; 2]
        );
        assert_eq!(
            estimate.total_kv_bytes_per_domain,
            vec![
                (24 * 130) as u64 * QWEN_BYTES_PER_TOKEN_PER_LAYER,
                (24 * 129) as u64 * QWEN_BYTES_PER_TOKEN_PER_LAYER,
            ]
        );

        // Filling the constrained laptop domain to the last byte still fits;
        // one more byte of active load flips the verdict to CapacityExceeded.
        let total1 = (24 * 129) as u64 * QWEN_BYTES_PER_TOKEN_PER_LAYER;
        let workspace = 1536 * BYTES_PER_MIB;
        let capacity1 = 6633 * BYTES_PER_MIB;
        let active_exact = capacity1 - workspace - total1;
        evaluate_demand(
            &[8192, 6633],
            &[0, active_exact],
            &chunk_sizes,
            &layer_capacities,
            qwen_geometry(),
            1536,
        )
        .unwrap();
        let error = evaluate_demand(
            &[8192, 6633],
            &[0, active_exact + 1],
            &chunk_sizes,
            &layer_capacities,
            qwen_geometry(),
            1536,
        )
        .unwrap_err();
        assert_eq!(
            error,
            AdmissionError::CapacityExceeded {
                domain: 1,
                active_kv_bytes: active_exact + 1,
                required_kv_bytes: total1,
                workspace_bytes: workspace,
                capacity_bytes: capacity1,
            }
        );
    }

    #[test]
    fn kv_budgets_bytes_subtracts_workspace_and_floors_at_zero() {
        assert_eq!(
            kv_budgets_bytes(&[4096, 8192], 1536).unwrap(),
            vec![
                (4096 - 1536) * BYTES_PER_MIB,
                (8192 - 1536) * BYTES_PER_MIB
            ]
        );
        // Reserve larger than capacity floors at 0 instead of wrapping.
        assert_eq!(kv_budgets_bytes(&[1024], 1536).unwrap(), vec![0]);
        assert_eq!(kv_budgets_bytes(&[], 1536), Err(AdmissionError::NoDomains));
        assert_eq!(
            kv_budgets_bytes(&[4096, u64::MAX], 1536),
            Err(AdmissionError::UnknownCapacity { domain: 1 })
        );
        assert_eq!(
            kv_budgets_bytes(&[u64::MAX - 1], 0),
            Err(AdmissionError::ArithmeticOverflow)
        );
        assert_eq!(
            kv_budgets_bytes(&[4096], u64::MAX),
            Err(AdmissionError::ArithmeticOverflow)
        );
    }

    #[test]
    fn kv_ledger_accepts_two_individually_fitting_requests() {
        let budgets = vec![100, 100];
        let mut ledger = ActiveKvReservation::new(budgets);
        ledger.try_reserve(1, &[40, 40]).unwrap();
        ledger.try_reserve(2, &[40, 40]).unwrap();
        assert_eq!(ledger.used_bytes(), &[80, 80]);
        assert_eq!(ledger.reserved_bytes(1), Some(&[40, 40][..]));
        assert_eq!(ledger.reserved_bytes(2), Some(&[40, 40][..]));
    }

    #[test]
    fn kv_ledger_rejects_second_request_over_joint_budget() {
        let budgets = vec![100, 100];
        let mut ledger = ActiveKvReservation::new(budgets);
        ledger.try_reserve(1, &[80, 80]).unwrap();
        // Second request fits alone but not jointly: must fail atomically and
        // leave the ledger untouched so the first request's reservation stands.
        let error = ledger.try_reserve(2, &[60, 60]).unwrap_err();
        assert!(error.contains("exceeds budget on domain 0"));
        assert!(ledger.reserved_bytes(2).is_none());
        assert_eq!(ledger.used_bytes(), &[80, 80]);
        // Budget restores after the first request completes.
        ledger.release(1);
        assert_eq!(ledger.used_bytes(), &[0, 0]);
        ledger.try_reserve(2, &[60, 60]).unwrap();
        assert_eq!(ledger.reserved_bytes(2), Some(&[60, 60][..]));
    }

    #[test]
    fn kv_ledger_duplicate_reserve_and_repeated_release_are_safe() {
        let budgets = vec![100];
        let mut ledger = ActiveKvReservation::new(budgets);
        ledger.try_reserve(1, &[30]).unwrap();
        assert!(ledger.try_reserve(1, &[30]).is_err());
        // Repeated release is a no-op, never double-refund or negative.
        ledger.release(1);
        ledger.release(1);
        ledger.release(999);
        assert_eq!(ledger.used_bytes(), &[0]);
        // A new request can take the freed budget.
        ledger.try_reserve(2, &[30]).unwrap();
        assert_eq!(ledger.used_bytes(), &[30]);
    }

    #[test]
    fn kv_ledger_rejects_overflow_and_shape_mismatch() {
        let budgets = vec![100];
        let mut ledger = ActiveKvReservation::new(budgets);
        // Overflow only triggers when the domain already has a live reservation.
        ledger.try_reserve(1, &[50]).unwrap();
        assert!(ledger
            .try_reserve(2, &[u64::MAX])
            .unwrap_err()
            .contains("overflow"));
        assert!(ledger
            .try_reserve(3, &[10, 10])
            .unwrap_err()
            .contains("domains"));
        // Failed attempts leave no accounting behind.
        assert_eq!(ledger.used_bytes(), &[50]);
        assert!(ledger.reserved_bytes(2).is_none());
        assert!(ledger.reserved_bytes(3).is_none());
    }

    #[test]
    fn kv_ledger_exposes_budgets_and_free_bytes() {
        let mut ledger = ActiveKvReservation::new(vec![100, 60]);
        assert_eq!(ledger.budgets(), &[100, 60]);
        assert_eq!(ledger.free_bytes(), vec![100, 60]);
        ledger.try_reserve(7, &[30, 20]).unwrap();
        assert_eq!(ledger.free_bytes(), vec![70, 40]);
        assert_eq!(ledger.used_bytes(), &[30, 20]);
        ledger.release(7);
        assert_eq!(ledger.free_bytes(), vec![100, 60]);
    }

    #[test]
    fn reservation_guard_releases_on_drop_unless_committed() {
        let mut ledger = ActiveKvReservation::new(vec![100, 100]);
        ledger.try_reserve(1, &[40, 40]).unwrap();
        {
            // Dropped uncommitted (prefill error path): releases exactly once.
            let _guard = ReservationGuard::new(&mut ledger, 1);
        }
        assert_eq!(ledger.used_bytes(), &[0, 0]);
        assert!(ledger.reserved_bytes(1).is_none());

        ledger.try_reserve(2, &[40, 40]).unwrap();
        {
            // Committed (prefill success path): guard drop keeps the reservation.
            let mut guard = ReservationGuard::new(&mut ledger, 2);
            guard.committed = true;
        }
        assert_eq!(ledger.used_bytes(), &[40, 40]);
        assert_eq!(ledger.reserved_bytes(2), Some(&[40, 40][..]));
    }
}
