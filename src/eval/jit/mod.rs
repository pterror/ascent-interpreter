//! JIT compiler for rule bodies (asm backend only).
//!
//! Cranelift has been removed. Stage 4 (asm backend) is the sole JIT execution path.

#[cfg(all(feature = "jit-asm", target_arch = "x86_64"))]
pub(crate) mod asm_codegen;
pub(crate) mod layout;
#[cfg(feature = "specialized")]
pub(crate) mod packed_helpers;
pub mod storage;
#[cfg(test)]
#[allow(unused_must_use)]
mod tests;

#[cfg(all(feature = "jit-asm", target_arch = "x86_64"))]
use rustc_hash::FxHashMap;

#[cfg(all(feature = "jit-asm", target_arch = "x86_64"))]
use crate::eval::compiled::{CAggArg, CAggregation, CBodyItem, CCondition, CRule};
#[cfg(all(feature = "specialized", target_arch = "x86_64"))]
use crate::eval::compiled::{CBinOp, CClauseArg, CExpr, CUnOp};

#[cfg(all(feature = "jit-asm", target_arch = "x86_64"))]
impl std::fmt::Debug for JitCompiler {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("JitCompiler")
            .field("asm_buffers", &self.asm_buffers.len())
            .field(
                "stratum_stage4_fn_cache",
                &self.stratum_stage4_fn_cache.len(),
            )
            .finish()
    }
}

/// The JIT compiler (asm backend only).
#[cfg(all(feature = "jit-asm", target_arch = "x86_64"))]
pub struct JitCompiler {
    /// Cache of Stage 4 stratum functions (non-native asm).
    ///
    /// Key is `(stratum_idx, stratum_fingerprint)` — the fingerprint encodes the structure
    /// of the stratum (rule count, per-rule clause/head counts, relation names, and head arities).
    /// Including the fingerprint in the key prevents functions compiled for one program's stratum N
    /// from being reused for a structurally different stratum N in a different program, which
    /// would cause arity mismatches when `packed_try_insert` receives the wrong relation pointer.
    pub(crate) stratum_stage4_fn_cache:
        FxHashMap<(usize, u64), Option<packed_helpers::StratumStage4Fn>>,
    /// Cache of Stage 4 native stratum functions (JitRelData direct read path).
    pub(crate) stratum_stage4_native_fn_cache:
        FxHashMap<(usize, u64), Option<packed_helpers::StratumStage4Fn>>,
    /// Asm-backend stratum buffers: kept alive so the fn_ptr remains valid.
    pub(crate) asm_buffers: Vec<asm_codegen::AsmStratum>,
    /// Total number of interned variables (set by Engine before each compilation batch).
    pub(crate) var_count: usize,
    /// Peak dedup-table capacity observed per relation (relation name → cap).
    pub(crate) dedup_cap_hints: rustc_hash::FxHashMap<String, u32>,
    /// Peak tuple count observed per IDB head relation (relation name → count).
    pub(crate) tuple_count_hints: rustc_hash::FxHashMap<String, u32>,
    /// Pool of reusable Stage 4 runtimes (one per (stratum_idx, fingerprint), non-native only).
    /// Avoids the ~9 Box allocations in build_stratum_stage4_runtime on every fresh-engine
    /// hot-bench iteration; repopulate_runtime writes new engine pointers without allocating.
    #[cfg(feature = "specialized")]
    pub(crate) stratum_runtime_pool:
        rustc_hash::FxHashMap<(usize, u64), crate::eval::engine::StratumStage4Runtime>,
    /// Cache of pre-sorted EDB `total` JitRelData projections across Engine instances.
    ///
    /// Keyed by (relation_name). Value is (tuple_count, data_hash, Box<JitRelData>) where
    /// data_hash is a FxHasher hash of the raw packed_data buffer. On a cache hit
    /// (count+hash match), the cached JitRelData is O(n) memcpy-cloned instead of
    /// rebuilding via O(n log n) sort + JitColIndex construction.
    ///
    /// Shared across Engine instances via Arc<Mutex<JitCompiler>>, so the cache survives
    /// Engine::new() calls in hot-bench iterations that reuse a compiled JitCompiler.
    #[cfg(all(feature = "jit-asm", feature = "specialized", target_arch = "x86_64"))]
    pub(crate) edb_native_total_cache: FxHashMap<String, (usize, u64, Box<storage::JitRelData>)>,
    /// Per-stratum JIT engagement outcome (compiled vs. fell back, with reason).
    ///
    /// Keyed the same way as `stratum_stage4_fn_cache` (`(stratum_key, fingerprint)`).
    /// This exists so callers (notably tests) can assert that a program actually
    /// exercised the JIT path instead of silently comparing the interpreter against
    /// itself — see `Engine::jit_stats()`.
    pub(crate) engagement: FxHashMap<(usize, u64), JitStratumOutcome>,
}

/// Outcome of attempting to JIT-compile one stratum.
#[cfg(all(feature = "jit-asm", target_arch = "x86_64"))]
#[derive(Debug, Clone)]
pub enum JitStratumOutcome {
    /// The stratum was successfully compiled to native code.
    Compiled,
    /// The stratum fell back to interpreted evaluation, with the rejection reason.
    Fallback(String),
}

/// Aggregate JIT engagement stats, exposed via `Engine::jit_stats()`.
///
/// This answers "did the JIT actually engage?" — as opposed to just comparing
/// outputs, which passes trivially when every stratum silently falls back to
/// interpretation (interpreter compared against itself).
#[cfg(all(feature = "jit-asm", target_arch = "x86_64"))]
#[derive(Debug, Clone, Default)]
pub struct JitEngagementStats {
    /// Number of distinct strata that compiled to JIT.
    pub compiled_strata: usize,
    /// Strata that fell back to interpretation: `(stratum_key, rejection reason)`.
    pub fallback_strata: Vec<(usize, String)>,
}

#[cfg(all(feature = "jit-asm", target_arch = "x86_64"))]
impl JitEngagementStats {
    /// True if at least one stratum was actually JIT-compiled.
    pub fn jit_engaged(&self) -> bool {
        self.compiled_strata > 0
    }
}

// Safety: JitCompiler is only accessed from one thread at a time (guarded by Mutex).
#[cfg(all(feature = "jit-asm", target_arch = "x86_64"))]
unsafe impl Send for JitCompiler {}
#[cfg(all(feature = "jit-asm", target_arch = "x86_64"))]
unsafe impl Sync for JitCompiler {}

/// Compute a stable fingerprint for a stratum's rule structure.
///
/// The fingerprint encodes the number of rules and, for each rule: the clause count,
/// head count, head relation names, and head arities in declaration order. This ensures
/// that JIT-compiled functions (cached by `(stratum_idx, fingerprint)`) are never
/// reused across structurally different strata — even when two programs happen to have
/// the same stratum index.
///
/// Without this, sharing a `JitCompiler` across engines with different programs can
/// cause the JIT function compiled for program A's stratum N to run with program B's
/// stratum N runtime, yielding arity mismatches in `packed_try_insert`.
///
/// Also used by `engine.rs` for `stratum_runtime_pool` keying.
pub(crate) fn stratum_fingerprint(rules: &[&crate::eval::compiled::CRule]) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut h = rustc_hash::FxHasher::default();
    rules.len().hash(&mut h);
    for rule in rules {
        let clause_count = rule
            .body
            .iter()
            .filter(|i| matches!(i, crate::eval::compiled::CBodyItem::Clause(_)))
            .count();
        clause_count.hash(&mut h);
        rule.heads.len().hash(&mut h);
        for head in &rule.heads {
            head.relation.hash(&mut h);
            head.args.len().hash(&mut h);
        }
    }
    h.finish()
}

#[cfg(all(feature = "jit-asm", target_arch = "x86_64"))]
impl JitCompiler {
    /// Create a new JIT compiler.
    pub fn new() -> Result<Self, String> {
        Ok(JitCompiler {
            stratum_stage4_fn_cache: FxHashMap::default(),
            stratum_stage4_native_fn_cache: FxHashMap::default(),
            asm_buffers: Vec::new(),
            var_count: 0,
            dedup_cap_hints: FxHashMap::default(),
            tuple_count_hints: FxHashMap::default(),
            #[cfg(feature = "specialized")]
            stratum_runtime_pool: FxHashMap::default(),
            #[cfg(all(feature = "jit-asm", feature = "specialized", target_arch = "x86_64"))]
            edb_native_total_cache: FxHashMap::default(),
            engagement: FxHashMap::default(),
        })
    }

    /// Snapshot of JIT engagement across all strata compiled (or attempted) so far
    /// by this compiler instance.
    pub fn engagement_stats(&self) -> JitEngagementStats {
        let mut compiled_strata = 0;
        let mut fallback_strata = Vec::new();
        for (&(stratum_key, _fingerprint), outcome) in &self.engagement {
            match outcome {
                JitStratumOutcome::Compiled => compiled_strata += 1,
                JitStratumOutcome::Fallback(reason) => {
                    fallback_strata.push((stratum_key, reason.clone()));
                }
            }
        }
        JitEngagementStats {
            compiled_strata,
            fallback_strata,
        }
    }

    /// Record that a stratum failed to engage the JIT after already reaching a
    /// later stage (e.g. runtime construction failed after compilation succeeded).
    /// Used for post-compile failure paths that occur outside
    /// `compile_stratum_stage4`/`compile_stratum_stage4_native`.
    pub(crate) fn record_stratum_fallback(
        &mut self,
        cache_key: (usize, u64),
        reason: impl Into<String>,
    ) {
        self.engagement
            .insert(cache_key, JitStratumOutcome::Fallback(reason.into()));
    }

    /// Eligibility check for Stage 4 asm path.
    ///
    /// Accepts `!rel(var...)` negation clauses (arity ≤ 3, all args must be plain variables).
    fn packed_eligible_reason_stage4(rule: &CRule) -> Result<(), &'static str> {
        Self::packed_eligible_reason_inner(rule, true)
    }

    fn packed_eligible_reason_inner(rule: &CRule, allow_not: bool) -> Result<(), &'static str> {
        let clause_count = rule
            .body
            .iter()
            .filter(|item| matches!(item, CBodyItem::Clause(_)))
            .count();
        if clause_count == 0 {
            if !allow_not {
                return Err("no clause body items");
            }
            // Pure-aggregation rule: allow if all non-condition body items are count/sum/min/max.
            let has_valid_agg = rule.body.iter().any(|item| {
                matches!(item, CBodyItem::Aggregation(a) if matches!(a.aggregator_name.as_str(), "count" | "sum" | "min" | "max"))
            });
            if !has_valid_agg {
                return Err("no clause body items and no supported aggregation");
            }
            for item in &rule.body {
                match item {
                    CBodyItem::Aggregation(a) => match a.aggregator_name.as_str() {
                        "count" => {
                            if a.result_vars.len() != 1 {
                                return Err("count aggregation must have exactly 1 result var");
                            }
                        }
                        "sum" | "min" | "max" => {
                            if a.result_vars.len() != 1 {
                                return Err("sum/min/max must have exactly 1 result var");
                            }
                            if a.bound_vars.len() != 1 {
                                return Err("sum/min/max must have exactly 1 bound var");
                            }
                            for arg in &a.args {
                                if !matches!(arg, CAggArg::Var(_)) {
                                    return Err("aggregation args must be plain variables");
                                }
                            }
                        }
                        _ => return Err("unsupported aggregator in asm backend"),
                    },
                    CBodyItem::Condition(CCondition::If(_)) => {}
                    _ => return Err("unsupported body item in pure-aggregation rule"),
                }
            }
            for head in &rule.heads {
                for arg in &head.args {
                    if !is_supported_packed_expr(arg) {
                        return Err("head arg uses unsupported expression");
                    }
                }
            }
            return Ok(());
        }
        if clause_count > 4 {
            return Err("more than 4 clause body items");
        }
        for item in &rule.body {
            match item {
                CBodyItem::Clause(clause) => {
                    for arg in &clause.args {
                        match arg {
                            CClauseArg::Var(_) => {}
                            CClauseArg::Expr(expr) => {
                                if !is_supported_packed_expr(expr) {
                                    return Err("unsupported clause arg expression");
                                }
                            }
                        }
                    }
                    for cond in &clause.conditions {
                        match cond {
                            CCondition::If(expr) => {
                                if !is_supported_packed_expr(expr) {
                                    return Err("unsupported clause condition expression");
                                }
                            }
                            _ => return Err("clause has IfLet/Let condition (not supported)"),
                        }
                    }
                }
                CBodyItem::Condition(CCondition::If(expr)) => {
                    if !is_supported_packed_expr(expr) {
                        return Err("unsupported condition expression");
                    }
                }
                CBodyItem::Aggregation(a) if allow_not && a.aggregator_name == "not" => {
                    // Capped at 5: `emit_not_probes` passes args in registers
                    // alongside the relation pointer (rdi), and SysV has 6 integer
                    // argument registers total. Arity 6+ needs stack-passed
                    // arguments, not implemented — see TODO.md.
                    if a.args.len() > 5 {
                        return Err("not-clause arity > 5 not supported by asm backend \
                             (requires stack-passed arguments beyond the 5 register-passable args)");
                    }
                    for arg in &a.args {
                        if !matches!(arg, CAggArg::Var(_)) {
                            return Err("not-clause has non-variable argument");
                        }
                    }
                }
                _ => return Err("unsupported body item (aggregation or other)"),
            }
        }
        for head in &rule.heads {
            for arg in &head.args {
                if !is_supported_packed_expr(arg) {
                    return Err("head arg uses unsupported expression");
                }
            }
        }
        Ok(())
    }

    /// Compile or retrieve a Stage 4 stratum function for the given rules (non-native asm).
    ///
    /// Returns `None` if any rule is not packed-JIT eligible.
    pub fn compile_stratum_stage4(
        &mut self,
        stratum_key: usize,
        rules: &[&CRule],
        intern_cmps: &[asm_codegen::InternCmp],
    ) -> Option<packed_helpers::StratumStage4Fn> {
        let cache_key = (stratum_key, stratum_fingerprint(rules));
        if let Some(cached) = self.stratum_stage4_fn_cache.get(&cache_key) {
            return *cached;
        }

        for (i, rule) in rules.iter().enumerate() {
            if let Err(reason) = Self::packed_eligible_reason_stage4(rule) {
                if std::env::var("ASCENT_DUMP_JIT").is_ok() {
                    eprintln!(
                        "JIT: stratum {stratum_key} rule {i} not eligible for stage4: {reason}"
                    );
                }
                self.engagement
                    .insert(cache_key, JitStratumOutcome::Fallback(reason.to_string()));
                self.stratum_stage4_fn_cache.insert(cache_key, None);
                return None;
            }
        }

        #[allow(clippy::type_complexity)]
        let rule_data: Vec<(
            Vec<crate::eval::compiled::CClause>,
            Vec<crate::eval::compiled::CHeadClause>,
            Vec<crate::eval::compiled::CExpr>,
            Vec<CAggregation>,
            Vec<CAggregation>,
        )> = rules
            .iter()
            .map(|rule| {
                let clauses: Vec<crate::eval::compiled::CClause> = rule
                    .body
                    .iter()
                    .filter_map(|item| match item {
                        CBodyItem::Clause(c) => Some(c.clone()),
                        _ => None,
                    })
                    .collect();
                let conditions: Vec<crate::eval::compiled::CExpr> = rule
                    .body
                    .iter()
                    .filter_map(|item| match item {
                        CBodyItem::Condition(CCondition::If(expr)) => Some(expr.clone()),
                        _ => None,
                    })
                    .collect();
                let not_clauses: Vec<CAggregation> = rule
                    .body
                    .iter()
                    .filter_map(|item| match item {
                        CBodyItem::Aggregation(a) if a.aggregator_name == "not" => Some(a.clone()),
                        _ => None,
                    })
                    .collect();
                let agg_clauses: Vec<CAggregation> = rule
                    .body
                    .iter()
                    .filter_map(|item| match item {
                        CBodyItem::Aggregation(a) if a.aggregator_name != "not" => Some(a.clone()),
                        _ => None,
                    })
                    .collect();
                (
                    clauses,
                    rule.heads.clone(),
                    conditions,
                    not_clauses,
                    agg_clauses,
                )
            })
            .collect();
        let rules_refs: Vec<asm_codegen::AsmRuleRef<'_>> = rule_data
            .iter()
            .map(|(c, h, conds, nots, aggs)| {
                (
                    c.as_slice(),
                    h.as_slice(),
                    conds.as_slice(),
                    nots.as_slice(),
                    aggs.as_slice(),
                )
            })
            .collect();

        match asm_codegen::codegen_stratum_asm(
            &rules_refs,
            self.var_count,
            packed_helpers::jit_stratum_advance_s4 as usize,
            packed_helpers::packed_try_insert as usize,
            packed_helpers::packed_count as usize,
            packed_helpers::packed_data_ptr as usize,
            packed_helpers::packed_recent_ptr as usize,
            intern_cmps,
        ) {
            Ok(asm_stratum) => {
                let fn_ptr = asm_stratum.fn_ptr;
                self.asm_buffers.push(asm_stratum);
                self.stratum_stage4_fn_cache.insert(cache_key, Some(fn_ptr));
                self.engagement
                    .insert(cache_key, JitStratumOutcome::Compiled);
                Some(fn_ptr)
            }
            Err(reason) => {
                if std::env::var("ASCENT_DUMP_JIT").is_ok() {
                    eprintln!("asm backend skipped stratum {stratum_key}: {reason}");
                }
                self.engagement
                    .insert(cache_key, JitStratumOutcome::Fallback(reason.clone()));
                self.stratum_stage4_fn_cache.insert(cache_key, None);
                None
            }
        }
    }

    /// Compile or retrieve the native Stage 4 stratum function (direct JitRelData reads).
    ///
    /// Returns `None` if the asm backend returns an error or the stratum has negation/aggregation.
    pub fn compile_stratum_stage4_native(
        &mut self,
        stratum_key: usize,
        rules: &[&CRule],
        intern_cmps: &[asm_codegen::InternCmp],
    ) -> Option<packed_helpers::StratumStage4Fn> {
        let cache_key = (stratum_key, stratum_fingerprint(rules));
        if let Some(cached) = self.stratum_stage4_native_fn_cache.get(&cache_key) {
            return *cached;
        }

        // Native path does not support negation or aggregation.
        let has_negation_or_agg = rules.iter().any(|rule| {
            rule.body
                .iter()
                .any(|item| matches!(item, CBodyItem::Aggregation(_)))
        });
        if has_negation_or_agg {
            self.stratum_stage4_native_fn_cache.insert(cache_key, None);
            return None;
        }

        let rule_data: Vec<(
            Vec<crate::eval::compiled::CClause>,
            Vec<crate::eval::compiled::CHeadClause>,
            Vec<crate::eval::compiled::CExpr>,
        )> = rules
            .iter()
            .map(|rule| {
                let clauses: Vec<crate::eval::compiled::CClause> = rule
                    .body
                    .iter()
                    .filter_map(|item| match item {
                        CBodyItem::Clause(c) => Some(c.clone()),
                        _ => None,
                    })
                    .collect();
                let conditions: Vec<crate::eval::compiled::CExpr> = rule
                    .body
                    .iter()
                    .filter_map(|item| match item {
                        CBodyItem::Condition(CCondition::If(expr)) => Some(expr.clone()),
                        _ => None,
                    })
                    .collect();
                (clauses, rule.heads.clone(), conditions)
            })
            .collect();
        let rules_refs: Vec<(
            &[crate::eval::compiled::CClause],
            &[crate::eval::compiled::CHeadClause],
            &[crate::eval::compiled::CExpr],
        )> = rule_data
            .iter()
            .map(|(c, h, conds)| (c.as_slice(), h.as_slice(), conds.as_slice()))
            .collect();

        match asm_codegen::codegen_stratum_asm_native(
            &rules_refs,
            self.var_count,
            packed_helpers::jit_advance_native as usize,
            intern_cmps,
        ) {
            Ok(asm_stratum) => {
                let fn_ptr = asm_stratum.fn_ptr;
                self.asm_buffers.push(asm_stratum);
                self.stratum_stage4_native_fn_cache
                    .insert(cache_key, Some(fn_ptr));
                Some(fn_ptr)
            }
            Err(reason) => {
                if std::env::var("ASCENT_DUMP_JIT").is_ok() {
                    eprintln!("asm native backend skipped stratum {stratum_key}: {reason}");
                }
                self.stratum_stage4_native_fn_cache.insert(cache_key, None);
                None
            }
        }
    }
}

/// Is `op` an ordering comparison (Lt/Le/Gt/Ge)?
#[cfg(all(feature = "specialized", target_arch = "x86_64"))]
fn is_ordering_binop(op: CBinOp) -> bool {
    matches!(op, CBinOp::Lt | CBinOp::Le | CBinOp::Gt | CBinOp::Ge)
}

/// Check whether a CExpr can be compiled by the packed JIT condition emitter.
///
/// Literal types accepted: `I32`, `Bool`, `U32` (raw-value immediate), and
/// `Interned` (raw intern-ID immediate — sound for Eq/Ne since equal IDs mean
/// equal values, but NOT sound for ordering since intern IDs reflect insertion
/// order, not semantic order). Ordering against an interned literal is
/// therefore rejected here rather than routed through a (currently unwired)
/// literal-operand `jit_cmp_interned` path — see `asm_codegen::check_literal_binop`.
#[cfg(all(feature = "specialized", target_arch = "x86_64"))]
fn is_supported_packed_expr(expr: &CExpr) -> bool {
    use asm_codegen::{is_interned_literal, literal_i32_imm};
    match expr {
        CExpr::Var(_) | CExpr::DerefVar(_) => true,
        CExpr::Literal(v) => literal_i32_imm(v).is_some(),
        CExpr::VarBinVar(op, _, _) => is_supported_packed_binop(*op),
        CExpr::VarBinLit(op, _, lit) | CExpr::LitBinVar(op, lit, _) => {
            is_supported_packed_binop(*op)
                && literal_i32_imm(lit).is_some()
                && !(is_ordering_binop(*op)
                    && matches!(lit, crate::eval::value::Value::Interned(..)))
        }
        CExpr::Binary(op, a, b) => {
            is_supported_packed_binop(*op)
                && is_supported_packed_expr(a)
                && is_supported_packed_expr(b)
                && !(is_ordering_binop(*op) && (is_interned_literal(a) || is_interned_literal(b)))
        }
        CExpr::Unary(op, inner) => {
            matches!(op, CUnOp::Not | CUnOp::Neg | CUnOp::Deref) && is_supported_packed_expr(inner)
        }
        _ => false,
    }
}

#[cfg(all(feature = "specialized", target_arch = "x86_64"))]
fn is_supported_packed_binop(op: CBinOp) -> bool {
    matches!(
        op,
        CBinOp::Eq
            | CBinOp::Ne
            | CBinOp::Lt
            | CBinOp::Le
            | CBinOp::Gt
            | CBinOp::Ge
            | CBinOp::Add
            | CBinOp::Sub
            | CBinOp::Mul
            | CBinOp::Div
            | CBinOp::Rem
            | CBinOp::BitAnd
            | CBinOp::BitOr
            | CBinOp::BitXor
            | CBinOp::Shl
            | CBinOp::Shr
            | CBinOp::And
            | CBinOp::Or
    )
}
