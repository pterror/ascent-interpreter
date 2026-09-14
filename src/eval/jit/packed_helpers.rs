//! Typed helpers for the packed u32 JIT compiler.
//!
//! Only available when both `jit` and `specialized` features are enabled.
//!
//! These work directly on PackedStorage's `packed_data: Vec<u32>` buffer,
//! bypassing the Value enum entirely. All bindings are flat `u32` arrays.
//! This eliminates Value cloning, Option<Value> overhead, and enum dispatch.

use crate::eval::jit::storage::{self, JitRelData};
use crate::eval::jit_index::{JitDedupHandle, JitLookupHandle};
use crate::eval::specialized::PackedStorage;

/// Result of a packed index lookup — pointer + length to a `&[usize]`.
#[repr(C)]
pub struct PackedLookupResult {
    pub ptr: *const usize,
    pub len: usize,
}

/// Runtime context for typed packed JIT functions.
///
/// All values in the `bindings` array are raw u32 (intern IDs for strings,
/// bit-cast i32 for signed ints, 0/1 for bools).
///
/// repr(C) layout on 64-bit:
///   rels     (ptr)  @ offset  0
///   rels_len (u32)  @ offset  8
///   _pad     (u32)  @ offset 12
///   bindings (ptr)  @ offset 16
///   results  (ptr)  @ offset 24
#[repr(C)]
pub struct PackedJitContext {
    /// Array of PackedStorage pointers, one per clause relation.
    pub rels: *const *const PackedStorage,
    pub rels_len: u32,
    pub _pad: u32,
    /// Flat u32 binding scratch: `bindings[var_id]` = current packed value.
    pub bindings: *mut u32,
    /// Results: (head_idx, packed_tuple).
    pub results: *mut Vec<(usize, Vec<u32>)>,
}

/// Type alias for packed JIT function pointer.
pub type PackedJitFn = unsafe extern "C" fn(*mut PackedJitContext);

// ─── Compile-time layout verification ───────────────────────────────

const _: () = {
    assert!(std::mem::offset_of!(PackedJitContext, rels) == 0);
    assert!(std::mem::offset_of!(PackedJitContext, rels_len) == 8);
    assert!(std::mem::offset_of!(PackedJitContext, bindings) == 16);
    assert!(std::mem::offset_of!(PackedJitContext, results) == 24);
};

// ─── Helpers called by JIT-generated code ───────────────────────────

/// Compare two interned values by their semantic ordering (not raw ID order).
///
/// Reconstructs the `&dyn InternTable` from its fat pointer components and calls
/// `cmp_ids(id_a, id_b)`. Returns -1 (Less), 0 (Equal), or 1 (Greater).
///
/// # Safety
/// `data_ptr` and `vtable_ptr` must be the components of a valid `*const dyn InternTable`
/// fat pointer that remains alive for the duration of the call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn jit_cmp_interned(
    id_a: u32,
    id_b: u32,
    data_ptr: usize,
    vtable_ptr: usize,
) -> i32 {
    let table: &dyn crate::eval::value::InternTable = unsafe {
        &*std::mem::transmute::<(usize, usize), *const dyn crate::eval::value::InternTable>((
            data_ptr, vtable_ptr,
        ))
    };
    match table.cmp_ids(id_a, id_b) {
        std::cmp::Ordering::Less => -1,
        std::cmp::Ordering::Equal => 0,
        std::cmp::Ordering::Greater => 1,
    }
}

/// Return the number of tuples (full count or recent count).
///
/// # Safety
/// `rel` must point to a valid PackedStorage.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn packed_count(rel: *const PackedStorage, use_recent: u32) -> usize {
    let rel = unsafe { &*rel };
    if use_recent != 0 {
        rel.recent.len()
    } else {
        rel.count
    }
}

/// Return pointer to the start of the packed u32 data buffer.
///
/// # Safety
/// `rel` must point to a valid PackedStorage with non-empty packed_data.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn packed_data_ptr(rel: *const PackedStorage) -> *const u32 {
    let rel = unsafe { &*rel };
    rel.packed_data.as_ptr()
}

/// For a recent scan, return the actual tuple index at sequential position `seq_idx`.
///
/// Maps `seq_idx` (0..recent.len()) to `rel.recent[seq_idx]`.
///
/// # Safety
/// `rel` must point to a valid PackedStorage. `seq_idx` must be < recent.len().
#[unsafe(no_mangle)]
pub unsafe extern "C" fn packed_recent_idx(rel: *const PackedStorage, seq_idx: usize) -> usize {
    let rel = unsafe { &*rel };
    rel.recent[seq_idx]
}

/// Return a pointer to the start of the recent-index array (`rel.recent`).
///
/// The array contains `usize` elements (pointer-sized); element `i` is the
/// tuple index of the i-th recent tuple.  Callers must not mutate through
/// this pointer.  The pointer is stable for the lifetime of the current
/// semi-naive iteration (no `advance()` call between fetch and use).
///
/// # Safety
/// `rel` must point to a valid PackedStorage.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn packed_recent_ptr(rel: *const PackedStorage) -> *const usize {
    let rel = unsafe { &*rel };
    rel.recent.as_ptr()
}

/// Look up tuples matching `key` in column `col`.
///
/// Returns a pointer+length pair pointing into the relation's index Vec.
/// The slice is valid as long as the PackedStorage is not mutated.
///
/// # Safety
/// `rel` must point to a valid PackedStorage.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn packed_lookup(
    rel: *const PackedStorage,
    col: u32,
    key: u32,
    use_recent: u32,
) -> PackedLookupResult {
    let rel = unsafe { &*rel };
    let col = col as usize;
    let indices = rel.lookup_packed(col, key, use_recent != 0);
    PackedLookupResult {
        ptr: indices.as_ptr(),
        len: indices.len(),
    }
}

// ─── Anti-join (negation) probes ─────────────────────────────────────

/// Returns 1 if `rel` does NOT contain the 1-tuple `(v0)`, 0 if it does.
///
/// Called from JIT-generated negation probes: `not r(x)`.
///
/// # Safety
/// `rel` must point to a valid PackedStorage.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn check_not_packed_1(rel: *const PackedStorage, v0: u32) -> u8 {
    let rel = unsafe { &*rel };
    !rel.contains_packed_raw(&[v0]) as u8
}

/// Returns 1 if `rel` does NOT contain the 2-tuple `(v0, v1)`, 0 if it does.
///
/// # Safety
/// `rel` must point to a valid PackedStorage.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn check_not_packed_2(rel: *const PackedStorage, v0: u32, v1: u32) -> u8 {
    let rel = unsafe { &*rel };
    !rel.contains_packed_raw(&[v0, v1]) as u8
}

/// Returns 1 if `rel` does NOT contain the 3-tuple `(v0, v1, v2)`, 0 if it does.
///
/// # Safety
/// `rel` must point to a valid PackedStorage.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn check_not_packed_3(
    rel: *const PackedStorage,
    v0: u32,
    v1: u32,
    v2: u32,
) -> u8 {
    let rel = unsafe { &*rel };
    !rel.contains_packed_raw(&[v0, v1, v2]) as u8
}

/// Returns 1 if `rel` does NOT contain the 4-tuple `(v0, v1, v2, v3)`, 0 if it does.
///
/// Arity 4 is the last arity that fits entirely in SysV integer argument
/// registers alongside `rel` (rdi, rsi, rdx, rcx, r8 — 5 of the 6 available).
///
/// # Safety
/// `rel` must point to a valid PackedStorage.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn check_not_packed_4(
    rel: *const PackedStorage,
    v0: u32,
    v1: u32,
    v2: u32,
    v3: u32,
) -> u8 {
    let rel = unsafe { &*rel };
    !rel.contains_packed_raw(&[v0, v1, v2, v3]) as u8
}

/// Returns 1 if `rel` does NOT contain the 5-tuple `(v0, v1, v2, v3, v4)`, 0 if it does.
///
/// Arity 5 is the largest arity supported by the asm backend's negation probe:
/// with `rel` in rdi, the five values exactly fill the remaining SysV integer
/// argument registers (rsi, rdx, rcx, r8, r9). Arity 6+ would need
/// stack-passed arguments, which `emit_not_probes` does not currently emit —
/// see the `arity > 5` rejection in `emit_not_probes` and
/// `packed_eligible_reason_inner` in `mod.rs`, and TODO.md.
///
/// # Safety
/// `rel` must point to a valid PackedStorage.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn check_not_packed_5(
    rel: *const PackedStorage,
    v0: u32,
    v1: u32,
    v2: u32,
    v3: u32,
    v4: u32,
) -> u8 {
    let rel = unsafe { &*rel };
    !rel.contains_packed_raw(&[v0, v1, v2, v3, v4]) as u8
}

// ─── Aggregation helpers ──────────────────────────────────────────────────

/// Sentinel returned by sum/min/max helpers when the relation is empty.
pub const AGG_EMPTY: i64 = i64::MIN;

/// Returns the total tuple count of `rel` (full relation, never empty).
///
/// # Safety
/// `rel` must point to a valid PackedStorage.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn packed_agg_count(rel: *const PackedStorage) -> u32 {
    let rel = unsafe { &*rel };
    rel.count as u32
}

/// Returns the sum of column `col` (interpreted as i32) over all tuples in `rel`.
/// Returns `AGG_EMPTY` if the relation is empty.
///
/// # Safety
/// `rel` must point to a valid PackedStorage with arity > col.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn packed_agg_sum_i32(rel: *const PackedStorage, col: u32) -> i64 {
    let rel = unsafe { &*rel };
    if rel.count == 0 {
        return AGG_EMPTY;
    }
    let col = col as usize;
    let arity = rel.arity;
    let mut acc: i64 = 0;
    for i in 0..rel.count {
        acc += rel.packed_data[i * arity + col] as i32 as i64;
    }
    acc
}

/// Returns the max of column `col` (interpreted as i32) over all tuples in `rel`.
/// Returns `AGG_EMPTY` if the relation is empty.
///
/// # Safety
/// `rel` must point to a valid PackedStorage with arity > col.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn packed_agg_max_i32(rel: *const PackedStorage, col: u32) -> i64 {
    let rel = unsafe { &*rel };
    if rel.count == 0 {
        return AGG_EMPTY;
    }
    let col = col as usize;
    let arity = rel.arity;
    let mut best = rel.packed_data[col] as i32;
    for i in 1..rel.count {
        let v = rel.packed_data[i * arity + col] as i32;
        if v > best {
            best = v;
        }
    }
    best as i64
}

/// Returns the min of column `col` (interpreted as i32) over all tuples in `rel`.
/// Returns `AGG_EMPTY` if the relation is empty.
///
/// # Safety
/// `rel` must point to a valid PackedStorage with arity > col.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn packed_agg_min_i32(rel: *const PackedStorage, col: u32) -> i64 {
    let rel = unsafe { &*rel };
    if rel.count == 0 {
        return AGG_EMPTY;
    }
    let col = col as usize;
    let arity = rel.arity;
    let mut best = rel.packed_data[col] as i32;
    for i in 1..rel.count {
        let v = rel.packed_data[i * arity + col] as i32;
        if v < best {
            best = v;
        }
    }
    best as i64
}

/// Push a packed tuple into the results accumulator.
///
/// Copies `arity` u32 words from `tuple` into a new Vec<u32> and pushes
/// `(head_idx, tuple_vec)` onto results.
///
/// # Safety
/// `results` must point to a valid Vec. `tuple` must point to `arity` valid u32s.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn packed_push_result(
    results: *mut Vec<(usize, Vec<u32>)>,
    head_idx: usize,
    tuple: *const u32,
    arity: u32,
) {
    let results = unsafe { &mut *results };
    let slice = unsafe { std::slice::from_raw_parts(tuple, arity as usize) };
    results.push((head_idx, slice.to_vec()));
}

// ─── Stratum meta-function flush+advance helper ──────────────────────

/// Per-rule info needed to flush JIT results into relations.
pub struct RuleFlushInfo {
    /// Pointer to the rule's results buffer (`Vec<(usize, Vec<u32>)>`).
    pub results: *mut Vec<(usize, Vec<u32>)>,
    /// Backing storage for head_rels slice.
    /// head_rels[i] = *mut PackedStorage for rule.heads[i].
    pub head_rels: Vec<*mut PackedStorage>,
}

/// Runtime state for the stratum meta-function flush+advance operation.
pub struct StratumFlusher {
    /// Per-rule flush info (one entry per rule in the stratum).
    pub rules: Vec<RuleFlushInfo>,
    /// All packed relations to advance each iteration.
    pub all_packed_rels: Vec<*mut PackedStorage>,
}

/// Flush all pending rule results into their target relations, then advance
/// all packed relations in the stratum.
///
/// Returns 1 if any relation gained new tuples this iteration, 0 otherwise.
///
/// # Safety
/// All pointers in `flusher` must be valid for the duration of the call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn jit_stratum_flush_advance(flusher: *mut StratumFlusher) -> u8 {
    let flusher = unsafe { &mut *flusher };

    for rule_info in &mut flusher.rules {
        let results = unsafe { &mut *rule_info.results };
        for (head_idx, packed_vals) in results.drain(..) {
            if let Some(&rel_ptr) = rule_info.head_rels.get(head_idx) {
                let rel = unsafe { &mut *rel_ptr };
                rel.insert_packed_raw(&packed_vals);
            }
        }
    }

    let mut changed = false;
    for &rel_ptr in &flusher.all_packed_rels {
        let rel = unsafe { &mut *rel_ptr };
        if rel.advance() {
            changed = true;
        }
    }

    changed as u8
}

/// Context struct passed to the stratum meta-function.
///
/// Layout (repr C, 64-bit):
///   offset  0: full_fns    *const PackedJitFn           (8 bytes)
///   offset  8: full_ctxs   *const *mut PackedJitContext  (8 bytes)
///   offset 16: num_full    u32                           (4 bytes)
///   offset 20: num_recent  u32                           (4 bytes)
///   offset 24: recent_fns  *const PackedJitFn            (8 bytes)
///   offset 32: recent_ctxs *const *mut PackedJitContext  (8 bytes)
///   offset 40: flusher     *mut StratumFlusher            (8 bytes)
#[repr(C)]
pub struct StratumMetaCtx {
    pub full_fns: *const PackedJitFn,
    pub full_ctxs: *const *mut PackedJitContext,
    pub num_full: u32,
    pub num_recent: u32,
    pub recent_fns: *const PackedJitFn,
    pub recent_ctxs: *const *mut PackedJitContext,
    pub flusher: *mut StratumFlusher,
}

#[cfg(target_pointer_width = "64")]
const _: () = {
    assert!(std::mem::offset_of!(StratumMetaCtx, full_fns) == 0);
    assert!(std::mem::offset_of!(StratumMetaCtx, full_ctxs) == 8);
    assert!(std::mem::offset_of!(StratumMetaCtx, num_full) == 16);
    assert!(std::mem::offset_of!(StratumMetaCtx, num_recent) == 20);
    assert!(std::mem::offset_of!(StratumMetaCtx, recent_fns) == 24);
    assert!(std::mem::offset_of!(StratumMetaCtx, recent_ctxs) == 32);
    assert!(std::mem::offset_of!(StratumMetaCtx, flusher) == 40);
};

/// Type alias for the stratum meta-function pointer.
#[allow(dead_code)]
pub type StratumMetaFn = unsafe extern "C" fn(*mut StratumMetaCtx);

// ─── Stage 4: direct-insert rule variants ───────────────────────────

/// Runtime context for Stage 4 packed JIT rule variants.
///
/// Head relations are written to directly — no results buffer needed.
/// Bindings are held in asm local registers / stack slots.
///
/// repr(C) layout on 64-bit:
///   rels               (ptr)  @ offset  0
///   rels_len           (u32)  @ offset  8
///   _pad               (u32)  @ offset 12
///   head_rels          (ptr)  @ offset 16
///   lookup_handles     (ptr)  @ offset 24  ← flat array of JitLookupHandle
///   head_dedup_handles (ptr)  @ offset 32  ← one *mut JitDedupHandle per head
///   jit_rels           (ptr)  @ offset 40  ← flat array of *const JitRelData,
///                                             indexed by clause_offset * 2 + use_recent
#[repr(C)]
pub struct PackedJitContextV3 {
    /// Array of PackedStorage pointers, one per clause relation.
    pub rels: *const *const PackedStorage,
    pub rels_len: u32,
    pub _pad: u32,
    /// Array of *mut PackedStorage, one per head relation (direct insert target).
    pub head_rels: *const *mut PackedStorage,
    /// Pointer to flat array of JitLookupHandle, indexed by `clause_offset * 2 + use_recent`.
    pub lookup_handles: *const JitLookupHandle,
    /// Array of *mut JitDedupHandle, one per head relation.
    /// Points into the `jit_dedup.handle` field of each head's PackedStorage.
    /// Used by the JIT to probe the dedup snapshot before calling packed_try_insert.
    pub head_dedup_handles: *const *mut JitDedupHandle,
    /// Flat array of `*const JitRelData`, indexed by `clause_offset * 2 + use_recent`.
    /// Points into `jit_native.total` (use_recent=0) or `jit_native.recent` (use_recent=1)
    /// for each clause's relation.  Refreshed by `jit_stratum_advance_s4` after each advance.
    /// Null for non-native asm rules (no jit_native).
    pub jit_rels: *const *const storage::JitRelData,
}

pub type PackedJitFnV3 = unsafe extern "C" fn(*mut PackedJitContextV3);

#[cfg(target_pointer_width = "64")]
const _: () = {
    assert!(std::mem::offset_of!(PackedJitContextV3, rels) == 0);
    assert!(std::mem::offset_of!(PackedJitContextV3, rels_len) == 8);
    assert!(std::mem::offset_of!(PackedJitContextV3, head_rels) == 16);
    assert!(std::mem::offset_of!(PackedJitContextV3, lookup_handles) == 24);
    assert!(std::mem::offset_of!(PackedJitContextV3, head_dedup_handles) == 32);
    assert!(std::mem::offset_of!(PackedJitContextV3, jit_rels) == 40);
};

/// Context for Stage 4 stratum function (direct-insert variant).
///
/// Layout (repr C, 64-bit):
///   offset  0: full_fns    *const PackedJitFnV3           (8 bytes)
///   offset  8: full_ctxs   *const *mut PackedJitContextV3 (8 bytes)
///   offset 16: num_full    u32                            (4 bytes)
///   offset 20: num_recent  u32                            (4 bytes)
///   offset 24: recent_fns  *const PackedJitFnV3           (8 bytes)
///   offset 32: recent_ctxs *const *mut PackedJitContextV3 (8 bytes)
///   offset 40: all_rels    *const *mut PackedStorage       (8 bytes)
///   offset 48: n_all_rels  u32                            (4 bytes)
///   offset 52: _pad        u32                            (4 bytes)
#[repr(C)]
pub struct StratumStage3Ctx {
    pub full_fns: *const PackedJitFnV3,
    pub full_ctxs: *const *mut PackedJitContextV3,
    pub num_full: u32,
    pub num_recent: u32,
    pub recent_fns: *const PackedJitFnV3,
    pub recent_ctxs: *const *mut PackedJitContextV3,
    pub all_rels: *const *mut PackedStorage,
    pub n_all_rels: u32,
    pub _pad: u32,
}

#[allow(dead_code)]
pub type StratumStage3Fn = unsafe extern "C" fn(*mut StratumStage3Ctx);

#[cfg(target_pointer_width = "64")]
const _: () = {
    assert!(std::mem::offset_of!(StratumStage3Ctx, full_fns) == 0);
    assert!(std::mem::offset_of!(StratumStage3Ctx, full_ctxs) == 8);
    assert!(std::mem::offset_of!(StratumStage3Ctx, num_full) == 16);
    assert!(std::mem::offset_of!(StratumStage3Ctx, num_recent) == 20);
    assert!(std::mem::offset_of!(StratumStage3Ctx, recent_fns) == 24);
    assert!(std::mem::offset_of!(StratumStage3Ctx, recent_ctxs) == 32);
    assert!(std::mem::offset_of!(StratumStage3Ctx, all_rels) == 40);
    assert!(std::mem::offset_of!(StratumStage3Ctx, n_all_rels) == 48);
};

/// Specifies how to refresh one `JitLookupHandle` after an advance.
///
/// Layout (repr C, 16 bytes):
///   offset  0: rel        *const PackedStorage  (8 bytes)
///   offset  8: col        u32                   (4 bytes)
///   offset 12: use_recent u32                   (4 bytes — non-zero means recent)
#[repr(C)]
pub struct LookupSpec {
    pub rel: *const PackedStorage,
    pub col: u32,
    pub use_recent: u32,
}

// SAFETY: LookupSpec contains raw pointers that are owned (not aliased) and only
// accessed from the JIT execution thread within a single Engine::run() call.
unsafe impl Send for LookupSpec {}
unsafe impl Sync for LookupSpec {}

const _: () = {
    assert!(std::mem::size_of::<LookupSpec>() == 16);
    assert!(std::mem::offset_of!(LookupSpec, rel) == 0);
    assert!(std::mem::offset_of!(LookupSpec, col) == 8);
    assert!(std::mem::offset_of!(LookupSpec, use_recent) == 12);
};

/// Spec for refreshing one `*const JitRelData` slot in a `PackedJitContextV3.jit_rels` buffer.
///
/// Parallel to `handles_buf`/`lookup_specs`: indexed by `clause_offset * 2 + use_recent`.
///
/// repr(C) layout (16 bytes on 64-bit):
///   offset  0: rel        *mut PackedStorage  (8 bytes)
///   offset  8: use_recent u32                 (4 bytes; non-zero = recent)
///   offset 12: _pad       u32
#[repr(C)]
pub struct JitRelSpec {
    pub rel: *mut PackedStorage,
    pub use_recent: u32,
    pub _pad: u32,
}

// SAFETY: JitRelSpec contains raw pointers that are owned (not aliased) and only
// accessed from the JIT execution thread within a single Engine::run() call.
unsafe impl Send for JitRelSpec {}
unsafe impl Sync for JitRelSpec {}

const _: () = {
    assert!(std::mem::size_of::<JitRelSpec>() == 16);
    assert!(std::mem::offset_of!(JitRelSpec, rel) == 0);
    assert!(std::mem::offset_of!(JitRelSpec, use_recent) == 8);
};

/// Context for Stage 4 stratum function: rule bodies inlined, no fn-ptr arrays.
///
/// Layout (repr C, 64-bit):
///   offset  0: rule_ctxs       *const *mut PackedJitContextV3 (8 bytes)
///   offset  8: num_rules       u32                            (4 bytes)
///   offset 12: _pad            u32                            (4 bytes)
///   offset 16: all_rels        *const *mut PackedStorage       (8 bytes)
///   offset 24: n_all_rels      u32                            (4 bytes)
///   offset 28: _pad2           u32                            (4 bytes)
///   offset 32: handles_buf     *mut JitLookupHandle            (8 bytes)
///   offset 40: lookup_specs    *const LookupSpec              (8 bytes)
///   offset 48: total_handles   u32                            (4 bytes)
///   offset 52: _pad3           u32                            (4 bytes)
///   offset 56: tuple_sets_buf  *const *const JitTupleSet      (8 bytes)
///   offset 64: jit_rel_specs   *const JitRelSpec              (8 bytes)
///             flat array parallel to handles_buf; tells jit_stratum_advance_s4
///             which PackedStorage and use_recent maps to each jit_rels slot.
///   offset 72: jit_rel_ptrs    *mut *const JitRelData         (8 bytes)
///             flat mutable array of *const JitRelData, refreshed each iteration.
///             PackedJitContextV3.jit_rels for rule_i points into this flat buffer.
///   offset 80: total_jit_rels u32                             (4 bytes)
///   offset 84: _pad5          u32                             (4 bytes)
#[repr(C)]
pub struct StratumStage4Ctx {
    /// Pointer to array of *mut PackedJitContextV3, one per rule.
    pub rule_ctxs: *const *mut PackedJitContextV3,
    pub num_rules: u32,
    pub _pad: u32,
    /// All packed relations for advance().
    pub all_rels: *const *mut PackedStorage,
    pub n_all_rels: u32,
    pub _pad2: u32,
    /// Flat array of all lookup handles (all rules concatenated).
    pub handles_buf: *mut JitLookupHandle,
    /// One spec per handle, parallel to handles_buf.
    pub lookup_specs: *const LookupSpec,
    /// Total number of handles (= sum of num_clauses * 2 over all rules).
    pub total_handles: u32,
    pub _pad3: u32,
    /// Flat array parallel to handles_buf; each entry is a *const JitTupleSet
    /// for the total relation of that clause, or null if not applicable.
    pub tuple_sets_buf: *const *const storage::JitTupleSet,
    /// Flat array of `JitRelSpec`, parallel to the flat `jit_rel_ptrs` buffer.
    /// Tells `jit_stratum_advance_s4` which PackedStorage + use_recent maps to each slot.
    pub jit_rel_specs: *const JitRelSpec,
    /// Flat mutable array of `*const JitRelData`, one entry per `clause_offset * 2 + use_recent`
    /// per rule (concatenated across all rules).  Each `PackedJitContextV3.jit_rels` points into
    /// the rule's slice of this buffer.  Refreshed by `jit_stratum_advance_s4` after each advance.
    pub jit_rel_ptrs: *mut *const storage::JitRelData,
    /// Total number of entries in `jit_rel_ptrs` / `jit_rel_specs`.
    pub total_jit_rels: u32,
    pub _pad5: u32,
}

// SAFETY: StratumStage4Ctx contains raw pointers that are owned (not aliased) and only
// accessed from the JIT execution thread within a single Engine::run() call.
unsafe impl Send for StratumStage4Ctx {}
unsafe impl Sync for StratumStage4Ctx {}

pub type StratumStage4Fn = unsafe extern "C" fn(*mut StratumStage4Ctx);

#[cfg(target_pointer_width = "64")]
const _: () = {
    assert!(std::mem::offset_of!(StratumStage4Ctx, rule_ctxs) == 0);
    assert!(std::mem::offset_of!(StratumStage4Ctx, num_rules) == 8);
    assert!(std::mem::offset_of!(StratumStage4Ctx, all_rels) == 16);
    assert!(std::mem::offset_of!(StratumStage4Ctx, n_all_rels) == 24);
    assert!(std::mem::offset_of!(StratumStage4Ctx, handles_buf) == 32);
    assert!(std::mem::offset_of!(StratumStage4Ctx, lookup_specs) == 40);
    assert!(std::mem::offset_of!(StratumStage4Ctx, total_handles) == 48);
    assert!(std::mem::offset_of!(StratumStage4Ctx, tuple_sets_buf) == 56);
    assert!(std::mem::offset_of!(StratumStage4Ctx, jit_rel_specs) == 64);
    assert!(std::mem::offset_of!(StratumStage4Ctx, jit_rel_ptrs) == 72);
    assert!(std::mem::offset_of!(StratumStage4Ctx, total_jit_rels) == 80);
};

/// Insert a packed u32 tuple directly into a relation.
///
/// Returns 1 if new, 0 if duplicate. Equivalent to `insert_packed_raw` but
/// callable from JIT-generated code.
///
/// # Safety
/// `rel` must point to a valid `PackedStorage`. `tuple` must point to `arity` valid u32s.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn packed_try_insert(
    rel: *mut PackedStorage,
    tuple: *const u32,
    arity: u32,
) -> u8 {
    let rel = unsafe { &mut *rel };
    let slice = unsafe { std::slice::from_raw_parts(tuple, arity as usize) };
    rel.insert_packed_raw(slice) as u8
}

/// Advance all packed relations and return 1 if any gained new tuples.
///
/// Called once per semi-naive iteration in Stage 4 (no flush step needed).
///
/// # Safety
/// `rels` must point to `n_rels` valid `*mut PackedStorage` pointers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn jit_stratum_advance(rels: *const *mut PackedStorage, n_rels: u32) -> u8 {
    let mut changed = false;
    for i in 0..n_rels as usize {
        let rel = unsafe { &mut **rels.add(i) };
        if rel.advance() {
            changed = true;
        }
    }
    changed as u8
}

// ─── Stage 4 native: JitRelData-direct hot path ──────────────────────────────

/// Spec for one slot in the `scan_rels` / `total_rels` buffer.
///
/// Used by `jit_advance_native` to refresh stale `*mut JitRelData` pointers
/// after `advance_jit()` rebuilds `PackedStorage::jit_native`.
///
/// repr(C) layout (16 bytes on 64-bit):
///   offset  0: rel        *mut PackedStorage  (8 bytes)
///   offset  8: use_recent u32                 (4 bytes; non-zero = recent)
///   offset 12: _pad       u32
#[repr(C)]
pub struct NativeScanSpec {
    pub rel: *mut PackedStorage,
    pub use_recent: u32,
    pub _pad: u32,
}

// SAFETY: NativeScanSpec contains raw pointers that are owned (not aliased) and only
// accessed from the JIT execution thread within a single Engine::run() call.
unsafe impl Send for NativeScanSpec {}
unsafe impl Sync for NativeScanSpec {}

/// Spec for one slot in the `head_rels` buffer.
///
/// repr(C) layout (8 bytes on 64-bit):
///   offset 0: rel *mut PackedStorage  (8 bytes)
#[repr(C)]
pub struct NativeHeadSpec {
    pub rel: *mut PackedStorage,
}

// SAFETY: NativeHeadSpec contains raw pointers that are owned (not aliased) and only
// accessed from the JIT execution thread within a single Engine::run() call.
unsafe impl Send for NativeHeadSpec {}
unsafe impl Sync for NativeHeadSpec {}

/// Context for the JIT-native Stage 4 hot path.
///
/// All clause scan sources and head write targets are `JitRelData` pointers.
/// The `scan_rels` and `head_rels` buffers are refreshed by `jit_advance_native`
/// after each `advance_jit()` call.
///
/// The C-visible region ends at offset 56. Fields beyond that are private
/// bookkeeping used by `jit_advance_native` and are NOT accessed by JIT code.
///
/// repr(C) layout (64-bit):
///   offset  0: scan_rels      *mut *mut JitRelData    (8 bytes) — mutable buffer, refreshed each iter
///   offset  8: total_rels     *mut *mut JitRelData    (8 bytes) — mutable buffer, refreshed each iter
///   offset 16: n_scan_rels    u32                     (4 bytes)
///   offset 20: _pad0          u32
///   offset 24: head_rels      *mut *mut JitRelData    (8 bytes) — mutable buffer, refreshed each iter
///   offset 32: n_head_rels    u32                     (4 bytes)
///   offset 36: _pad1          u32
///   offset 40: advance_rels   *const *mut PackedStorage (8 bytes)
///   offset 48: n_advance_rels u32                     (4 bytes)
///   offset 52: _pad2          u32
///   -- private (not JIT-visible) --
///   scan_specs  *const NativeScanSpec  (n_scan_rels entries)
///   head_specs  *const NativeHeadSpec  (n_head_rels entries)
#[repr(C)]
pub struct StratumStage4NativeCtx {
    /// Mutable flat array: `scan_rels[rule_handle_start + clause_i * 2 + use_recent]`
    /// = `*mut JitRelData` to scan. Refreshed by `jit_advance_native` each iteration.
    pub scan_rels: *mut *mut JitRelData, // @ 0
    /// Parallel to scan_rels: total-version `JitRelData` for existence probes.
    pub total_rels: *mut *mut JitRelData, // @ 8
    /// Number of entries in scan_rels / total_rels.
    pub n_scan_rels: u32, // @ 16
    pub _pad0: u32, // @ 20
    /// Mutable flat array: `head_rels[rule_head_start + head_i]` = `*mut JitRelData` to write.
    /// Refreshed by `jit_advance_native` each iteration.
    pub head_rels: *mut *mut JitRelData, // @ 24
    /// Total number of head slots.
    pub n_head_rels: u32, // @ 32
    pub _pad1: u32, // @ 36
    /// All relations for advance: `advance_rels[i]` = `*mut PackedStorage`.
    pub advance_rels: *const *mut PackedStorage, // @ 40
    pub n_advance_rels: u32, // @ 48
    pub _pad2: u32, // @ 52
    /// Parallel to head_rels: total-version `*mut JitRelData` for cross-iteration dedup.
    /// `head_total_rels[i]` = the total JitRelData for the same relation as `head_rels[i]`.
    /// Refreshed by `jit_advance_native` each iteration.
    pub head_total_rels: *mut *mut JitRelData, // @ 56
    // ── private: not JIT-visible ────────────────────────────────────────────
    /// Parallel to scan_rels / total_rels: tells `jit_advance_native` which
    /// `PackedStorage` and `use_recent` flag maps to each slot so the buffer
    /// can be refreshed after `advance_jit()` rebuilds `jit_native`.
    pub scan_specs: *const NativeScanSpec,
    /// Parallel to head_rels: tells `jit_advance_native` which `PackedStorage`
    /// maps to each head slot so `head_rels[i]` can be refreshed.
    pub head_specs: *const NativeHeadSpec,
}

// SAFETY: StratumStage4NativeCtx contains raw pointers that are owned (not aliased)
// and only accessed from the JIT execution thread within a single Engine::run() call.
unsafe impl Send for StratumStage4NativeCtx {}
unsafe impl Sync for StratumStage4NativeCtx {}

/// Type alias for the JIT-native Stage 4 function pointer.
#[allow(dead_code)]
pub type StratumStage4NativeFn = unsafe extern "C" fn(*mut StratumStage4NativeCtx);

#[cfg(target_pointer_width = "64")]
const _: () = {
    use std::mem::offset_of;
    assert!(offset_of!(StratumStage4NativeCtx, scan_rels) == 0);
    assert!(offset_of!(StratumStage4NativeCtx, total_rels) == 8);
    assert!(offset_of!(StratumStage4NativeCtx, n_scan_rels) == 16);
    assert!(offset_of!(StratumStage4NativeCtx, head_rels) == 24);
    assert!(offset_of!(StratumStage4NativeCtx, n_head_rels) == 32);
    assert!(offset_of!(StratumStage4NativeCtx, advance_rels) == 40);
    assert!(offset_of!(StratumStage4NativeCtx, n_advance_rels) == 48);
    assert!(offset_of!(StratumStage4NativeCtx, head_total_rels) == 56);
};

/// Pinned runtime data keeping all backing allocations alive for a native Stage 4 context.
#[allow(dead_code)]
pub struct StratumStage4NativeRuntime {
    pub ctx: Box<StratumStage4NativeCtx>,
    // Keep all the Boxes alive so pointers remain valid:
    pub(crate) _scan_rels_buf: Box<[*mut JitRelData]>,
    pub(crate) _total_rels_buf: Box<[*mut JitRelData]>,
    pub(crate) _head_rels_buf: Box<[*mut JitRelData]>,
    pub(crate) _head_total_rels_buf: Box<[*mut JitRelData]>,
    pub(crate) _advance_rels_buf: Box<[*mut PackedStorage]>,
    pub(crate) _scan_specs_buf: Box<[NativeScanSpec]>,
    pub(crate) _head_specs_buf: Box<[NativeHeadSpec]>,
}

/// Called from JIT once per fixpoint iteration.
///
/// Advances all `PackedStorage` relations via `advance_jit()`, then refreshes the
/// `scan_rels`, `total_rels`, and `head_rels` pointer buffers so JIT code on the
/// next iteration sees valid `JitRelData` pointers.
///
/// Also handles the post-clone case: after `Engine::clone()` resets `jit_native` to
/// `None`, the first `jit_advance_native` call re-initializes it so pointer refreshes
/// below work correctly.
///
/// Returns 1 if any relation changed, 0 otherwise.
///
/// # Safety
/// `ctx` must point to a valid `StratumStage4NativeCtx` with all sub-pointers valid.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn jit_advance_native(ctx: *mut StratumStage4NativeCtx) -> u8 {
    let ctx = unsafe { &mut *ctx };

    let advance_slice =
        unsafe { std::slice::from_raw_parts(ctx.advance_rels, ctx.n_advance_rels as usize) };
    let mut changed = false;
    for &rel_ptr in advance_slice {
        let rel = unsafe { &mut *rel_ptr };
        // Skip JitHashIndex rebuild: the asm native path reads JitColIndex directly
        // via jit_native and never consults jit_indices. Hash indices are never needed.
        if rel.advance_jit_skip_hash_indices() {
            changed = true;
        }
        // Re-initialize jit_native if it was cleared (e.g., by Engine::clone()).
        // advance_jit_skip_hash_indices() only refreshes an existing jit_native; it never builds from None.
        // This is a cold path: runs at most once per engine clone, not every iteration.
        if rel.jit_native.is_none() {
            rel.jit_native = Some(rel.build_native_projection());
        }
    }

    // Refresh scan_rels and total_rels: jit_native was just rebuilt.
    let scan_specs =
        unsafe { std::slice::from_raw_parts(ctx.scan_specs, ctx.n_scan_rels as usize) };
    for (i, spec) in scan_specs.iter().enumerate() {
        let ps = unsafe { &*spec.rel };
        if let Some(native) = ps.jit_native.as_ref() {
            let jit_rel_ptr = if spec.use_recent != 0 {
                native.recent.as_ref() as *const JitRelData as *mut JitRelData
            } else {
                native.total.as_ref() as *const JitRelData as *mut JitRelData
            };
            unsafe { *ctx.scan_rels.add(i) = jit_rel_ptr };
            // total_rels always points at the total version.
            let total_ptr = native.total.as_ref() as *const JitRelData as *mut JitRelData;
            unsafe { *ctx.total_rels.add(i) = total_ptr };
        }
    }

    // Refresh head_rels and head_total_rels: advance_jit() rebuilt jit_native.
    let head_specs =
        unsafe { std::slice::from_raw_parts(ctx.head_specs, ctx.n_head_rels as usize) };
    for (i, spec) in head_specs.iter().enumerate() {
        let ps = unsafe { &*spec.rel };
        if let Some(native) = ps.jit_native.as_ref() {
            let new_ptr = native.new.as_ref() as *const JitRelData as *mut JitRelData;
            let total_ptr = native.total.as_ref() as *const JitRelData as *mut JitRelData;
            unsafe { *ctx.head_rels.add(i) = new_ptr };
            unsafe { *ctx.head_total_rels.add(i) = total_ptr };
        }
    }

    u8::from(changed)
}

/// Advance all packed relations and refresh all JIT lookup handles.
///
/// Replaces `jit_stratum_advance` in Stage 4: after `advance()`, `PackedStorage`
/// rebuilds its JIT indices — this function copies the new pointers into the
/// handle array so JIT code sees fresh data on the next iteration.
///
/// Returns 1 if any relation gained new tuples, 0 otherwise.
///
/// # Safety
/// `ctx` must point to a valid `StratumStage4Ctx` with all sub-pointers valid.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn jit_stratum_advance_s4(ctx: *mut StratumStage4Ctx) -> u8 {
    unsafe { jit_stratum_advance_s4_inner(ctx) }
}

unsafe fn jit_stratum_advance_s4_inner(ctx: *mut StratumStage4Ctx) -> u8 {
    let ctx = unsafe { &*ctx };
    // Stage 4 uses advance_jit() which skips recent_col_indices rebuild.
    // recent_col_indices is interpreter-only; Stage 4 uses jit_recent_indices instead.
    let mut changed = false;
    for i in 0..ctx.n_all_rels as usize {
        let rel = unsafe { &mut **ctx.all_rels.add(i) };
        // Non-native asm reads packed_data_ptr + JitHashIndex, never jit_native.
        // Skip jit_native rebuild to avoid O(n³) JitColIndex full-rebuild each step.
        if rel.advance_jit_no_native_rebuild() {
            changed = true;
        }
    }
    let changed = changed as u8;
    // Refresh handles — advance_jit() rebuilt jit_indices / jit_recent_indices; copy fresh pointers.
    for i in 0..ctx.total_handles as usize {
        let spec = unsafe { &*ctx.lookup_specs.add(i) };
        let ps = unsafe { &*spec.rel };
        let idx: &crate::eval::jit_index::JitHashIndex = if spec.use_recent != 0 {
            &ps.jit_recent_indices[spec.col as usize]
        } else {
            &ps.jit_indices[spec.col as usize]
        };
        let handle = unsafe { &mut *ctx.handles_buf.add(i) };
        handle.entries = idx.entries_ptr;
        handle.values = idx.values_ptr;
        handle.mask = idx.mask;
        handle._pad = 0;
    }
    // Refresh jit_rel_ptrs — advance_jit() rebuilt jit_native; copy fresh JitRelData pointers.
    // These are used by the asm backend to read count and data pointer inline.
    if !ctx.jit_rel_specs.is_null() && !ctx.jit_rel_ptrs.is_null() {
        for i in 0..ctx.total_jit_rels as usize {
            let spec = unsafe { &*ctx.jit_rel_specs.add(i) };
            let ps = unsafe { &*spec.rel };
            if let Some(native) = ps.jit_native.as_ref() {
                let jrel: *const storage::JitRelData = if spec.use_recent != 0 {
                    native.recent.as_ref() as *const storage::JitRelData
                } else {
                    native.total.as_ref() as *const storage::JitRelData
                };
                unsafe { *ctx.jit_rel_ptrs.add(i) = jrel };
            }
        }
    }
    changed
}
