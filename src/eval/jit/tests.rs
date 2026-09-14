//! Tests for the JIT compiler.

use crate::eval::Engine;
use crate::eval::value::Value;
use crate::ir::Program;
use crate::syntax::AscentProgram;

/// Run a program with JIT and without, assert same results.
fn assert_jit_equivalence(input: &str, facts: &[(&str, Vec<Vec<Value>>)], query_rel: &str) {
    let ast: AscentProgram = syn::parse_str(input).expect("parse");
    let program = Program::from_ast(ast).expect("lowering should succeed");

    // Run without JIT
    let mut engine_interp = Engine::new(program.clone());
    for (rel, tuples) in facts {
        for tuple in tuples {
            engine_interp.insert(rel, tuple.clone());
        }
    }
    engine_interp.run();
    let mut interp_results: Vec<Vec<Value>> = engine_interp
        .relation(query_rel)
        .unwrap()
        .iter()
        .map(|t| t.to_vec())
        .collect();
    interp_results.sort_by(|a, b| format!("{a:?}").cmp(&format!("{b:?}")));

    // Run with JIT
    let mut engine_jit = Engine::new(program);
    engine_jit.enable_jit().expect("JIT init should succeed");
    for (rel, tuples) in facts {
        for tuple in tuples {
            engine_jit.insert(rel, tuple.clone());
        }
    }
    engine_jit.run();

    // Assert the JIT actually engaged for this program: at least one stratum
    // must have compiled to native code. Without this, a JIT-ineligible program
    // silently falls back to interpretation for every stratum and this test
    // compares the interpreter against itself, proving nothing about the JIT.
    #[cfg(feature = "specialized")]
    {
        let stats = engine_jit.jit_stats();
        assert!(
            stats.jit_engaged(),
            "expected at least one stratum to JIT-compile for relation '{query_rel}', \
             but every stratum fell back to interpretation: {:?}",
            stats.fallback_strata
        );
    }

    engine_jit.materialize();
    let mut jit_results: Vec<Vec<Value>> = engine_jit
        .relation(query_rel)
        .unwrap()
        .iter()
        .map(|t| t.to_vec())
        .collect();
    jit_results.sort_by(|a, b| format!("{a:?}").cmp(&format!("{b:?}")));

    assert_eq!(
        interp_results, jit_results,
        "JIT results differ from interpreted for relation '{query_rel}'"
    );
}

/// Run a program with JIT+specialized enabled, assert same results as interpreter
/// AND that the relations under test actually landed in `Packed` storage — i.e.
/// that the packed-storage JIT path (not just "JIT enabled, but everything fell
/// back to Generic/interpreted") was actually exercised.
#[cfg(feature = "specialized")]
fn assert_packed_jit_equivalence(input: &str, facts: &[(&str, Vec<Vec<Value>>)], query_rel: &str) {
    assert_jit_equivalence(input, facts, query_rel);

    let ast: AscentProgram = syn::parse_str(input).expect("parse");
    let program = Program::from_ast(ast).expect("lowering should succeed");
    let mut engine = Engine::new(program);
    engine.enable_jit().expect("JIT init should succeed");
    for (rel, tuples) in facts {
        for tuple in tuples {
            engine.insert(rel, tuple.clone());
        }
    }
    engine.run();
    engine.materialize();

    for (rel, _) in facts {
        let is_packed = engine.relation(rel).map(|r| r.is_packed()).unwrap_or(false);
        assert!(
            is_packed,
            "relation '{rel}' expected Packed storage for a packed-JIT test, but got Generic"
        );
    }
    let query_packed = engine
        .relation(query_rel)
        .map(|r| r.is_packed())
        .unwrap_or(false);
    assert!(
        query_packed,
        "query relation '{query_rel}' expected Packed storage for a packed-JIT test, but got Generic"
    );
}

#[test]
fn test_jit_compiler_creation() {
    let compiler = super::JitCompiler::new();
    assert!(
        compiler.is_ok(),
        "JIT compiler creation failed: {:?}",
        compiler.err()
    );
}

#[test]
fn test_jit_single_clause_copy() {
    assert_jit_equivalence(
        r#"
            relation edge(i32, i32);
            relation path(i32, i32);
            path(x, y) <-- edge(x, y);
        "#,
        &[(
            "edge",
            vec![
                vec![Value::I32(1), Value::I32(2)],
                vec![Value::I32(2), Value::I32(3)],
                vec![Value::I32(3), Value::I32(4)],
            ],
        )],
        "path",
    );
}

#[test]
fn test_jit_transitive_closure() {
    assert_jit_equivalence(
        r#"
            relation edge(i32, i32);
            relation path(i32, i32);
            path(x, y) <-- edge(x, y);
            path(x, z) <-- edge(x, y), path(y, z);
        "#,
        &[(
            "edge",
            vec![
                vec![Value::I32(1), Value::I32(2)],
                vec![Value::I32(2), Value::I32(3)],
                vec![Value::I32(3), Value::I32(4)],
            ],
        )],
        "path",
    );
}

#[test]
fn test_jit_with_condition() {
    assert_jit_equivalence(
        r#"
            relation r(i32, i32);
            relation s(i32, i32);
            s(x, y) <-- r(x, y), if x > 0;
        "#,
        &[(
            "r",
            vec![
                vec![Value::I32(-1), Value::I32(10)],
                vec![Value::I32(1), Value::I32(20)],
                vec![Value::I32(2), Value::I32(30)],
            ],
        )],
        "s",
    );
}

#[test]
fn test_jit_multi_clause_join() {
    assert_jit_equivalence(
        r#"
            relation a(i32, i32);
            relation b(i32, i32);
            relation c(i32, i32);
            c(x, z) <-- a(x, y), b(y, z);
        "#,
        &[
            (
                "a",
                vec![
                    vec![Value::I32(1), Value::I32(2)],
                    vec![Value::I32(2), Value::I32(3)],
                ],
            ),
            (
                "b",
                vec![
                    vec![Value::I32(2), Value::I32(20)],
                    vec![Value::I32(3), Value::I32(30)],
                ],
            ),
        ],
        "c",
    );
}

#[test]
fn test_jit_self_join() {
    assert_jit_equivalence(
        r#"
            relation edge(i32, i32);
            relation triangle(i32, i32, i32);
            triangle(a, b, c) <-- edge(a, b), edge(b, c), edge(c, a);
        "#,
        &[(
            "edge",
            vec![
                vec![Value::I32(1), Value::I32(2)],
                vec![Value::I32(2), Value::I32(3)],
                vec![Value::I32(3), Value::I32(1)],
            ],
        )],
        "triangle",
    );
}

// ─── Packed JIT tests ───────────────────────────────────────────────

/// These test the typed packed JIT path, which requires the `specialized` feature.
/// The packed JIT reads u32 directly from PackedStorage, bypassing Value enum.
#[cfg(feature = "specialized")]
#[test]
fn test_packed_jit_single_clause_copy() {
    assert_packed_jit_equivalence(
        r#"
            relation edge(i32, i32);
            relation path(i32, i32);
            path(x, y) <-- edge(x, y);
        "#,
        &[(
            "edge",
            vec![
                vec![Value::I32(1), Value::I32(2)],
                vec![Value::I32(2), Value::I32(3)],
            ],
        )],
        "path",
    );
}

#[cfg(feature = "specialized")]
#[test]
fn test_packed_jit_transitive_closure() {
    assert_packed_jit_equivalence(
        r#"
            relation edge(i32, i32);
            relation path(i32, i32);
            path(x, y) <-- edge(x, y);
            path(x, z) <-- edge(x, y), path(y, z);
        "#,
        &[(
            "edge",
            vec![
                vec![Value::I32(1), Value::I32(2)],
                vec![Value::I32(2), Value::I32(3)],
                vec![Value::I32(3), Value::I32(4)],
            ],
        )],
        "path",
    );
}

#[cfg(feature = "specialized")]
#[test]
fn test_packed_jit_triangle_detection() {
    assert_packed_jit_equivalence(
        r#"
            relation edge(i32, i32);
            relation triangle(i32, i32, i32);
            triangle(a, b, c) <-- edge(a, b), edge(b, c), edge(c, a);
        "#,
        &[(
            "edge",
            vec![
                vec![Value::I32(1), Value::I32(2)],
                vec![Value::I32(2), Value::I32(3)],
                vec![Value::I32(3), Value::I32(1)],
                vec![Value::I32(4), Value::I32(5)], // not part of a triangle
            ],
        )],
        "triangle",
    );
}

#[cfg(feature = "specialized")]
#[test]
fn test_packed_jit_string_relations() {
    let hello = Value::string("hello");
    let world = Value::string("world");
    let foo = Value::string("foo");
    let bar = Value::string("bar");
    assert_packed_jit_equivalence(
        r#"
            relation src(String, String);
            relation dst(String, String);
            dst(x, y) <-- src(x, y);
        "#,
        &[(
            "src",
            vec![
                vec![hello.clone(), world.clone()],
                vec![foo.clone(), bar.clone()],
            ],
        )],
        "dst",
    );
}

#[cfg(feature = "specialized")]
#[test]
fn test_packed_jit_two_clause_join() {
    assert_packed_jit_equivalence(
        r#"
            relation a(i32, i32);
            relation b(i32, i32);
            relation c(i32, i32);
            c(x, z) <-- a(x, y), b(y, z);
        "#,
        &[
            (
                "a",
                vec![
                    vec![Value::I32(1), Value::I32(10)],
                    vec![Value::I32(2), Value::I32(20)],
                ],
            ),
            (
                "b",
                vec![
                    vec![Value::I32(10), Value::I32(100)],
                    vec![Value::I32(20), Value::I32(200)],
                ],
            ),
        ],
        "c",
    );
}

#[cfg(feature = "specialized")]
#[test]
fn test_packed_jit_multi_bound_columns() {
    // Tests the secondary-column icmp check path
    assert_packed_jit_equivalence(
        r#"
            relation r(i32, i32, i32);
            relation s(i32, i32, i32);
            s(x, y, z) <-- r(x, y, z), r(y, x, z);
        "#,
        &[(
            "r",
            vec![
                vec![Value::I32(1), Value::I32(2), Value::I32(99)],
                vec![Value::I32(2), Value::I32(1), Value::I32(99)], // forms a pair
                vec![Value::I32(3), Value::I32(4), Value::I32(77)], // no match
            ],
        )],
        "s",
    );
}

#[cfg(feature = "specialized")]
#[test]
fn test_packed_jit_condition_comparison() {
    // Rule with if x > y condition on packed i32 columns
    assert_packed_jit_equivalence(
        r#"
            relation r(i32, i32);
            relation s(i32, i32);
            s(x, y) <-- r(x, y), if x > y;
        "#,
        &[(
            "r",
            vec![
                vec![Value::I32(5), Value::I32(3)], // 5 > 3: included
                vec![Value::I32(1), Value::I32(2)], // 1 > 2: excluded
                vec![Value::I32(4), Value::I32(4)], // 4 > 4: excluded
            ],
        )],
        "s",
    );
}

#[cfg(feature = "specialized")]
#[test]
fn test_packed_jit_literal_clause_arg() {
    // Rule with literal constant in clause arg: edge(0, y)
    assert_packed_jit_equivalence(
        r#"
            relation edge(i32, i32);
            relation reachable(i32);
            reachable(y) <-- edge(0, y);
        "#,
        &[(
            "edge",
            vec![
                vec![Value::I32(0), Value::I32(10)], // matches literal 0
                vec![Value::I32(1), Value::I32(20)], // doesn't match
                vec![Value::I32(0), Value::I32(30)], // matches literal 0
            ],
        )],
        "reachable",
    );
}

#[cfg(feature = "specialized")]
#[test]
fn test_packed_jit_arithmetic_condition() {
    // Rule with arithmetic condition: if x + 1 == y
    assert_packed_jit_equivalence(
        r#"
            relation r(i32, i32);
            relation s(i32, i32);
            s(x, y) <-- r(x, y), if x + 1 == y;
        "#,
        &[(
            "r",
            vec![
                vec![Value::I32(1), Value::I32(2)], // 1+1==2: included
                vec![Value::I32(3), Value::I32(4)], // 3+1==4: included
                vec![Value::I32(5), Value::I32(7)], // 5+1!=7: excluded
            ],
        )],
        "s",
    );
}

#[cfg(all(feature = "specialized", feature = "field-access"))]
#[test]
fn test_field_access_falls_back_to_interpretation() {
    // Field access in a head arg is not JIT-eligible (see `is_supported_packed_expr`'s
    // catch-all in `src/eval/jit/mod.rs` and `check_expr`'s catch-all in
    // `src/eval/jit/asm_codegen.rs`). This must be a clean fallback to interpretation
    // — not a panic, and not silent (incorrect) JIT eligibility.
    let ast: AscentProgram = syn::parse_str(
        r#"
            relation pairs(i32, (i32, i32));
            relation firsts(i32, i32);
            firsts(x, t.0) <-- pairs(x, t);
        "#,
    )
    .expect("parse");
    let program = Program::from_ast(ast).expect("lowering should succeed");
    let mut engine = Engine::new(program);
    engine.enable_jit().expect("JIT init should succeed");
    engine.insert(
        "pairs",
        vec![
            Value::I32(1),
            Value::tuple(vec![Value::I32(10), Value::I32(20)]),
        ],
    );
    engine.run();

    let results: Vec<Vec<Value>> = engine
        .relation("firsts")
        .unwrap()
        .iter()
        .map(|t| t.to_vec())
        .collect();
    assert_eq!(
        results,
        vec![vec![Value::I32(1), Value::I32(10)]],
        "interpreter fallback must still produce correct results for field access"
    );

    let stats = engine.jit_stats();
    assert!(
        !stats.jit_engaged(),
        "field access is not yet JIT-eligible and must fall back to interpretation, \
         but the JIT reported engagement: {:?}",
        stats.fallback_strata
    );
}

// ─── Stratum meta-function tests ────────────────────────────────────

/// These tests exercise the stratum-level JIT path, which compiles
/// a whole fixpoint loop per stratum into a single asm function.
#[cfg(feature = "specialized")]
#[test]
fn test_stratum_meta_tc() {
    // Classic transitive closure: two rules in the same SCC, exercises the
    // full+recent loop in the meta-function.
    assert_packed_jit_equivalence(
        r#"
            relation edge(i32, i32);
            relation path(i32, i32);
            path(x, y) <-- edge(x, y);
            path(x, z) <-- path(x, y), edge(y, z);
        "#,
        &[(
            "edge",
            vec![
                vec![Value::I32(1), Value::I32(2)],
                vec![Value::I32(2), Value::I32(3)],
                vec![Value::I32(3), Value::I32(4)],
                vec![Value::I32(4), Value::I32(5)],
            ],
        )],
        "path",
    );
}

#[cfg(feature = "specialized")]
#[test]
fn test_stratum_meta_multi_rule_stratum() {
    // Multiple rules writing to the same output relation in the same SCC.
    assert_packed_jit_equivalence(
        r#"
            relation a(i32, i32);
            relation b(i32, i32);
            relation reach(i32, i32);
            reach(x, y) <-- a(x, y);
            reach(x, y) <-- b(x, y);
            reach(x, z) <-- reach(x, y), a(y, z);
            reach(x, z) <-- reach(x, y), b(y, z);
        "#,
        &[
            (
                "a",
                vec![
                    vec![Value::I32(1), Value::I32(2)],
                    vec![Value::I32(3), Value::I32(4)],
                ],
            ),
            (
                "b",
                vec![
                    vec![Value::I32(2), Value::I32(3)],
                    vec![Value::I32(4), Value::I32(5)],
                ],
            ),
        ],
        "reach",
    );
}

// ─── Stage 4 direct-insert tests ────────────────────────────────────

/// These tests specifically exercise the Stage 4 (direct-insert) path and verify
/// correctness across recursive, multi-rule, and conditional scenarios.
#[cfg(feature = "specialized")]
#[test]
fn test_stage3_recursive_triangle() {
    // Recursive rule where head relation appears in body — exercises the
    // re-fetch-packed_data_ptr fix for reallocation safety.
    assert_packed_jit_equivalence(
        r#"
            relation edge(i32, i32);
            relation path(i32, i32);
            path(x, y) <-- edge(x, y);
            path(x, z) <-- path(x, y), path(y, z);
        "#,
        &[(
            "edge",
            vec![
                vec![Value::I32(1), Value::I32(2)],
                vec![Value::I32(2), Value::I32(3)],
                vec![Value::I32(3), Value::I32(1)],
            ],
        )],
        "path",
    );
}

#[cfg(feature = "specialized")]
#[test]
fn test_stage3_multi_hop_tc() {
    // 5-node chain — verifies correct multi-iteration convergence with direct inserts.
    assert_packed_jit_equivalence(
        r#"
            relation edge(i32, i32);
            relation path(i32, i32);
            path(x, y) <-- edge(x, y);
            path(x, z) <-- path(x, y), edge(y, z);
        "#,
        &[(
            "edge",
            vec![
                vec![Value::I32(1), Value::I32(2)],
                vec![Value::I32(2), Value::I32(3)],
                vec![Value::I32(3), Value::I32(4)],
                vec![Value::I32(4), Value::I32(5)],
            ],
        )],
        "path",
    );
}

#[cfg(feature = "specialized")]
#[test]
fn test_stage3_condition_in_recursive_rule() {
    // Recursive rule with condition — verifies conditions work under direct insert.
    assert_packed_jit_equivalence(
        r#"
            relation edge(i32, i32);
            relation path(i32, i32);
            path(x, y) <-- edge(x, y), if x < y;
            path(x, z) <-- path(x, y), edge(y, z), if x < z;
        "#,
        &[(
            "edge",
            vec![
                vec![Value::I32(1), Value::I32(2)],
                vec![Value::I32(2), Value::I32(3)],
                vec![Value::I32(3), Value::I32(2)], // back edge — filtered by condition
                vec![Value::I32(3), Value::I32(4)],
            ],
        )],
        "path",
    );
}

#[cfg(feature = "specialized")]
#[test]
fn test_stratum_meta_single_rule_fixpoint() {
    // Single rule with self-join — exercises fixpoint convergence.
    assert_packed_jit_equivalence(
        r#"
            relation edge(i32, i32);
            relation path(i32, i32);
            path(x, y) <-- edge(x, y);
            path(x, z) <-- edge(x, y), path(y, z);
        "#,
        &[(
            "edge",
            vec![
                vec![Value::I32(10), Value::I32(20)],
                vec![Value::I32(20), Value::I32(30)],
                vec![Value::I32(30), Value::I32(10)], // cycle
            ],
        )],
        "path",
    );
}

// ─── Stage 4 inlined-body tests ─────────────────────────────────────

/// These tests specifically exercise the Stage 4 (inlined rule bodies) path,
/// which compiles all rule bodies directly into a single asm function,
/// eliminating per-rule call overhead.
#[cfg(feature = "specialized")]
#[test]
fn test_stage4_transitive_closure() {
    // Classic TC — same as test_stratum_meta_tc; Stage 4 must produce identical results.
    assert_packed_jit_equivalence(
        r#"
            relation edge(i32, i32);
            relation path(i32, i32);
            path(x, y) <-- edge(x, y);
            path(x, z) <-- path(x, y), edge(y, z);
        "#,
        &[(
            "edge",
            vec![
                vec![Value::I32(1), Value::I32(2)],
                vec![Value::I32(2), Value::I32(3)],
                vec![Value::I32(3), Value::I32(4)],
                vec![Value::I32(4), Value::I32(5)],
            ],
        )],
        "path",
    );
}

#[cfg(feature = "specialized")]
#[test]
fn test_stage4_tc_edge_first() {
    // TC with edge first, path second — exercises linked-list index scan (is_recursive=true).
    assert_packed_jit_equivalence(
        r#"
            relation edge(i32, i32);
            relation path(i32, i32);
            path(x, y) <-- edge(x, y);
            path(x, z) <-- edge(x, y), path(y, z);
        "#,
        &[(
            "edge",
            vec![
                vec![Value::I32(1), Value::I32(2)],
                vec![Value::I32(2), Value::I32(3)],
                vec![Value::I32(3), Value::I32(4)],
            ],
        )],
        "path",
    );
}

#[cfg(feature = "specialized")]
#[test]
fn test_stage4_triangle() {
    // Triangle detection: 3-clause body rule.
    assert_packed_jit_equivalence(
        r#"
            relation edge(i32, i32);
            relation tri(i32, i32, i32);
            tri(x, y, z) <-- edge(x, y), edge(y, z), edge(z, x);
        "#,
        &[(
            "edge",
            vec![
                vec![Value::I32(1), Value::I32(2)],
                vec![Value::I32(2), Value::I32(3)],
                vec![Value::I32(3), Value::I32(1)],
                vec![Value::I32(4), Value::I32(5)], // not in a triangle
            ],
        )],
        "tri",
    );
}

/// Test triangle detection with enough edges to trigger the adaptive col-scan path
/// (JitRelData.len > 2048 triggers JitColIndex scan instead of JitTupleSet probe).
#[cfg(feature = "specialized")]
#[test]
fn test_stage4_triangle_large() {
    // n=65 gives 65*64/2 = 2080 edges, exceeding the 2048 threshold.
    let n = 65i32;
    let edges: Vec<Vec<Value>> = (0..n)
        .flat_map(|i| ((i + 1)..n).map(move |j| vec![Value::I32(i), Value::I32(j)]))
        .collect();
    assert_packed_jit_equivalence(
        r#"
            relation edge(i32, i32);
            relation tri(i32, i32, i32);
            tri(a, b, c) <-- edge(a, b), edge(b, c), edge(a, c);
        "#,
        &[("edge", edges)],
        "tri",
    );
}

#[cfg(feature = "specialized")]
#[test]
fn test_stage4_multi_rule() {
    // Multiple rules writing to the same relation — exercises inlining of N rules.
    assert_packed_jit_equivalence(
        r#"
            relation a(i32, i32);
            relation b(i32, i32);
            relation reach(i32, i32);
            reach(x, y) <-- a(x, y);
            reach(x, y) <-- b(x, y);
            reach(x, z) <-- reach(x, y), a(y, z);
            reach(x, z) <-- reach(x, y), b(y, z);
        "#,
        &[
            (
                "a",
                vec![
                    vec![Value::I32(1), Value::I32(2)],
                    vec![Value::I32(3), Value::I32(4)],
                ],
            ),
            (
                "b",
                vec![
                    vec![Value::I32(2), Value::I32(3)],
                    vec![Value::I32(4), Value::I32(5)],
                ],
            ),
        ],
        "reach",
    );
}

/// Test the AVX2 SIMD filter path for an `is_col_value` scan with a `<` condition.
///
/// `reach(x, z) <-- edge(x, y), edge(y, z) if z < x` — after optimize_body
/// `if z < x` is pushed to clause 1's conditions (inner col-value scan where z is fresh).
/// detect_simd_filter should find it and emit the SIMD prefix.
/// Correctness is verified by comparing against the interpreter.
#[cfg(feature = "specialized")]
#[test]
fn test_stage4_simd_filter_lt() {
    assert_packed_jit_equivalence(
        r#"
            relation edge(i32, i32);
            relation reach(i32, i32);
            reach(x, z) <-- edge(x, y), edge(y, z) if z < x;
        "#,
        &[(
            "edge",
            vec![
                vec![Value::I32(1), Value::I32(2)],
                vec![Value::I32(2), Value::I32(3)],
                vec![Value::I32(3), Value::I32(1)],
                vec![Value::I32(2), Value::I32(1)],
                vec![Value::I32(1), Value::I32(3)],
                vec![Value::I32(3), Value::I32(2)],
                // Add more to potentially exceed 8 elements in one range
                vec![Value::I32(4), Value::I32(5)],
                vec![Value::I32(4), Value::I32(6)],
                vec![Value::I32(4), Value::I32(7)],
                vec![Value::I32(4), Value::I32(8)],
                vec![Value::I32(4), Value::I32(9)],
            ],
        )],
        "reach",
    );
}

/// Test that the JitTupleSet fast path for fully-bound arity-3 clauses works correctly.
///
/// The rule `result(x) <-- triple(x, y, z), triple(y, z, x)` has:
///   clause 0: `triple(x, y, z)` — full scan, binds x, y, z
///   clause 1: `triple(y, z, x)` — all args bound (fresh_cols empty), arity=3
/// The last clause triggers the JitTupleSet probe path.
#[cfg(feature = "specialized")]
#[test]
fn test_stage4_tuple_set_probe_arity3() {
    assert_packed_jit_equivalence(
        r#"
            relation triple(i32, i32, i32);
            relation result(i32);
            result(x) <-- triple(x, y, z), triple(y, z, x);
        "#,
        &[(
            "triple",
            vec![
                vec![Value::I32(1), Value::I32(2), Value::I32(3)],
                vec![Value::I32(2), Value::I32(3), Value::I32(1)], // forms cycle with first
                vec![Value::I32(4), Value::I32(5), Value::I32(6)], // no cycle partner
            ],
        )],
        "result",
    );
}

/// Regression test for packed-tuple arity mismatch when a JIT compiler is shared across
/// engines with structurally different programs.
///
/// Before the fix, sharing a `JitCompiler` between engines A and B caused the JIT function
/// compiled for A's stratum N (with head arity=2) to be reused for B's stratum N (with
/// head arity=5 at rule_ctxs[0]). The JIT passed `arity=2` to `packed_try_insert` but the
/// PackedStorage had `arity=5` → `debug_assert_eq!` panic in `insert_packed_raw`.
///
/// The fix: include a structural fingerprint (rule count, head relation names, arities) in
/// the JIT function cache key so functions are never reused across programs with different
/// stratum structures.
#[cfg(feature = "specialized")]
#[test]
fn test_shared_jit_different_arity_heads() {
    // Program A: rule with arity-2 head
    let src_a = r#"
        relation edge(i32, i32);
        relation pair(i32, i32);
        pair(x, y) <-- edge(x, y);
    "#;

    // Program B: rule with arity-5 head (different structure, same stratum index 0)
    let src_b = r#"
        relation edge(i32, i32);
        relation quint(i32, i32, i32, i32, i32);
        quint(x, y, x, y, x) <-- edge(x, y);
    "#;

    let ast_a: AscentProgram = syn::parse_str(src_a).expect("parse A");
    let program_a = Program::from_ast(ast_a).expect("lower A");
    let ast_b: AscentProgram = syn::parse_str(src_b).expect("parse B");
    let program_b = Program::from_ast(ast_b).expect("lower B");

    let edges = [
        vec![Value::I32(1), Value::I32(2)],
        vec![Value::I32(2), Value::I32(3)],
    ];

    // Run A with JIT, compile the stratum function into the cache.
    let mut engine_a = Engine::new(program_a);
    engine_a.enable_jit().expect("JIT init");
    engine_a.insert("edge", edges[0].clone());
    engine_a.insert("edge", edges[1].clone());
    engine_a.run();
    engine_a.materialize();

    let pair_results: Vec<Vec<Value>> = engine_a
        .relation("pair")
        .unwrap()
        .iter()
        .map(|t| t.to_vec())
        .collect();
    assert_eq!(pair_results.len(), 2, "A: expected 2 pair tuples");

    // Share JIT with engine B. Before the fix, B would hit the cache for stratum 0
    // but its runtime has rule_ctxs[0] pointing to `quint` (arity=5), while the cached
    // JIT function was compiled to insert tuples of arity=2 → arity mismatch panic.
    #[cfg(all(target_arch = "x86_64", feature = "jit"))]
    let shared = engine_a.share_jit_compiler().expect("share JIT");

    let mut engine_b = Engine::new(program_b);
    #[cfg(all(target_arch = "x86_64", feature = "jit"))]
    engine_b.set_jit_compiler(shared);
    #[cfg(not(all(target_arch = "x86_64", feature = "jit")))]
    engine_b.enable_jit().expect("JIT init");

    engine_b.insert("edge", edges[0].clone());
    engine_b.insert("edge", edges[1].clone());
    // This run would have panicked before the fix.
    engine_b.run();
    engine_b.materialize();

    let quint_results: Vec<Vec<Value>> = engine_b
        .relation("quint")
        .unwrap()
        .iter()
        .map(|t| t.to_vec())
        .collect();
    assert_eq!(quint_results.len(), 2, "B: expected 2 quint tuples");
    // Verify structure: quint(x, y, x, y, x)
    for t in &quint_results {
        assert_eq!(t.len(), 5, "quint tuple must have arity 5");
        assert_eq!(t[0], t[2], "quint[0] == quint[2]");
        assert_eq!(t[0], t[4], "quint[0] == quint[4]");
        assert_eq!(t[1], t[3], "quint[1] == quint[3]");
    }
}

#[cfg(feature = "specialized")]
#[test]
fn test_stage4_conditional_recursive() {
    // Recursive rule with an `if` condition — verifies conditions are handled inline.
    assert_packed_jit_equivalence(
        r#"
            relation edge(i32, i32);
            relation path(i32, i32);
            path(x, y) <-- edge(x, y), if x < y;
            path(x, z) <-- path(x, y), edge(y, z), if x < z;
        "#,
        &[(
            "edge",
            vec![
                vec![Value::I32(1), Value::I32(2)],
                vec![Value::I32(2), Value::I32(3)],
                vec![Value::I32(3), Value::I32(2)], // back edge — filtered by condition
                vec![Value::I32(3), Value::I32(4)],
            ],
        )],
        "path",
    );
}

#[cfg(feature = "specialized")]
#[test]
fn test_stage4_fibonacci() {
    // Fibonacci — exercises col-value linked-list for arity-2 recursive inner clauses
    // (two inner fib clauses, both recursive, both arity-2).
    assert_packed_jit_equivalence(
        r#"
            relation fib(i32, i32);
            fib(0, 0);
            fib(1, 1);
            fib(n + 1, a + b) <-- fib(n, a), fib(n - 1, b), if n < 8;
        "#,
        &[],
        "fib",
    );
}

#[cfg(feature = "specialized")]
#[test]
fn test_packed_jit_div_rem_bitops() {
    // Exercises Div, Rem, BitAnd, BitOr in asm backend conditions and head expressions.
    assert_packed_jit_equivalence(
        r#"
            relation r(i32);
            relation div2(i32, i32);   // (x, x/2)
            relation mod3(i32, i32);   // (x, x%3)
            relation band(i32, i32);   // (x, x & 6)
            relation bor(i32, i32);    // (x, x | 1)
            div2(x, x / 2) <-- r(x);
            mod3(x, x % 3) <-- r(x);
            band(x, x & 6) <-- r(x);
            bor(x,  x | 1) <-- r(x);
        "#,
        &[(
            "r",
            vec![
                vec![Value::I32(0)],
                vec![Value::I32(1)],
                vec![Value::I32(6)],
                vec![Value::I32(7)],
                vec![Value::I32(10)],
            ],
        )],
        "div2",
    );
}

#[cfg(feature = "specialized")]
#[test]
fn test_packed_jit_negation() {
    // Exercises negation (anti-join) in the asm backend.
    // `filtered(x)` = base(x) that is not in `excluded`.
    assert_packed_jit_equivalence(
        r#"
            relation base(i32);
            relation excluded(i32);
            relation filtered(i32);
            filtered(x) <-- base(x), !excluded(x);
        "#,
        &[
            (
                "base",
                vec![
                    vec![Value::I32(1)],
                    vec![Value::I32(2)],
                    vec![Value::I32(3)],
                    vec![Value::I32(4)],
                    vec![Value::I32(5)],
                ],
            ),
            ("excluded", vec![vec![Value::I32(2)], vec![Value::I32(4)]]),
        ],
        "filtered",
    );
}

#[cfg(feature = "specialized")]
#[test]
fn test_packed_jit_negation_2tuple() {
    // Exercises negation with a 2-tuple negated relation.
    // `noedge(x, y)` = pair(x, y) where edge(x, y) does NOT exist.
    assert_packed_jit_equivalence(
        r#"
            relation pair(i32, i32);
            relation edge(i32, i32);
            relation noedge(i32, i32);
            noedge(x, y) <-- pair(x, y), !edge(x, y);
        "#,
        &[
            (
                "pair",
                vec![
                    vec![Value::I32(1), Value::I32(2)],
                    vec![Value::I32(1), Value::I32(3)],
                    vec![Value::I32(2), Value::I32(3)],
                    vec![Value::I32(3), Value::I32(4)],
                ],
            ),
            (
                "edge",
                vec![
                    vec![Value::I32(1), Value::I32(2)],
                    vec![Value::I32(3), Value::I32(4)],
                ],
            ),
        ],
        "noedge",
    );
}

#[cfg(feature = "specialized")]
#[test]
fn test_packed_jit_negation_arity5() {
    // Negation arity 5 — beyond the old asm-backend cap of 3. Arity 1-5 fits
    // exactly in SysV integer argument registers alongside the relation
    // pointer (rdi + rsi/rdx/rcx/r8/r9), so this is expected to JIT-compile.
    // `filtered5(...)` = quintuple(...) that is not in `excluded5`.
    assert_packed_jit_equivalence(
        r#"
            relation quintuple(i32, i32, i32, i32, i32);
            relation excluded5(i32, i32, i32, i32, i32);
            relation filtered5(i32, i32, i32, i32, i32);
            filtered5(a, b, c, d, e) <-- quintuple(a, b, c, d, e), !excluded5(a, b, c, d, e);
        "#,
        &[
            (
                "quintuple",
                vec![
                    vec![
                        Value::I32(1),
                        Value::I32(2),
                        Value::I32(3),
                        Value::I32(4),
                        Value::I32(5),
                    ],
                    vec![
                        Value::I32(6),
                        Value::I32(7),
                        Value::I32(8),
                        Value::I32(9),
                        Value::I32(10),
                    ],
                ],
            ),
            (
                "excluded5",
                vec![vec![
                    Value::I32(1),
                    Value::I32(2),
                    Value::I32(3),
                    Value::I32(4),
                    Value::I32(5),
                ]],
            ),
        ],
        "filtered5",
    );
}

#[cfg(feature = "specialized")]
#[test]
fn test_packed_jit_negation_arity6_documented_limitation() {
    // Negation arity 6 exceeds the asm backend's register-passing capacity
    // (rel + 6 values = 7 args > 6 SysV integer argument registers) and is
    // not supported. This locks in the *documented* fallback behavior: the
    // program must still run correctly via interpreter fallback (never panic
    // or miscompile), and the fallback reason must name the actual
    // structural cause rather than a generic failure.
    let ast: AscentProgram = syn::parse_str(
        r#"
            relation sextuple(i32, i32, i32, i32, i32, i32);
            relation excluded6(i32, i32, i32, i32, i32, i32);
            relation filtered6(i32, i32, i32, i32, i32, i32);
            filtered6(a, b, c, d, e, f) <-- sextuple(a, b, c, d, e, f), !excluded6(a, b, c, d, e, f);
        "#,
    )
    .expect("parse");
    let program = Program::from_ast(ast).expect("lowering should succeed");
    let mut engine = Engine::new(program);
    engine.enable_jit().expect("JIT init should succeed");
    engine.insert(
        "sextuple",
        vec![
            Value::I32(1),
            Value::I32(2),
            Value::I32(3),
            Value::I32(4),
            Value::I32(5),
            Value::I32(6),
        ],
    );
    engine.run();

    let results: Vec<Vec<Value>> = engine
        .relation("filtered6")
        .unwrap()
        .iter()
        .map(|t| t.to_vec())
        .collect();
    assert_eq!(
        results,
        vec![vec![
            Value::I32(1),
            Value::I32(2),
            Value::I32(3),
            Value::I32(4),
            Value::I32(5),
            Value::I32(6),
        ]],
        "interpreter fallback must still produce correct results for arity-6 negation"
    );

    let stats = engine.jit_stats();
    assert!(
        !stats.jit_engaged(),
        "arity-6 negation is expected to fall back to interpretation (not yet supported)"
    );
    assert!(
        stats
            .fallback_strata
            .iter()
            .any(|(_, reason)| reason.contains("arity") && reason.contains('5')),
        "fallback reason should name the arity-5 register-passing cap, got: {:?}",
        stats.fallback_strata
    );
}

#[cfg(feature = "specialized")]
#[test]
fn test_packed_jit_string_literal_clause_arg() {
    // A clause arg matched against a string literal (interned Value, not I32/Bool)
    // must both JIT-engage (via literal_i32_imm's raw-intern-ID equality compare)
    // and produce correct results — the pattern used by e.g. `if kind == "function"`
    // style equality checks on string columns.
    assert_packed_jit_equivalence(
        r#"
            relation item(String, i32);
            relation matched(i32);
            matched(y) <-- item("target", y);
        "#,
        &[(
            "item",
            vec![
                vec![Value::string("target"), Value::I32(10)],
                vec![Value::string("other"), Value::I32(20)],
                vec![Value::string("target"), Value::I32(30)],
            ],
        )],
        "matched",
    );
}

#[cfg(feature = "specialized")]
#[test]
fn test_packed_jit_agg_count() {
    // Pure count() aggregation: count all tuples in `data`.
    assert_packed_jit_equivalence(
        r#"
            relation data(i32);
            relation total(i32);
            total(n) <-- agg n = count() in data(_x);
        "#,
        &[(
            "data",
            vec![
                vec![Value::I32(10)],
                vec![Value::I32(20)],
                vec![Value::I32(30)],
            ],
        )],
        "total",
    );
}

#[cfg(feature = "specialized")]
#[test]
fn test_packed_jit_agg_sum() {
    // Pure sum() aggregation: sum all values in `data`.
    assert_packed_jit_equivalence(
        r#"
            relation data(i32);
            relation total(i32);
            total(s) <-- agg s = sum(x) in data(x);
        "#,
        &[(
            "data",
            vec![
                vec![Value::I32(10)],
                vec![Value::I32(20)],
                vec![Value::I32(30)],
            ],
        )],
        "total",
    );
}

#[cfg(feature = "specialized")]
#[test]
fn test_packed_jit_agg_max() {
    // Pure max() aggregation: max value in `data`.
    assert_packed_jit_equivalence(
        r#"
            relation data(i32);
            relation result(i32);
            result(m) <-- agg m = max(x) in data(x);
        "#,
        &[(
            "data",
            vec![
                vec![Value::I32(5)],
                vec![Value::I32(1)],
                vec![Value::I32(9)],
                vec![Value::I32(3)],
            ],
        )],
        "result",
    );
}

#[cfg(feature = "specialized")]
#[test]
fn test_packed_jit_agg_min() {
    // Pure min() aggregation: min value in `data`.
    assert_packed_jit_equivalence(
        r#"
            relation data(i32);
            relation result(i32);
            result(m) <-- agg m = min(x) in data(x);
        "#,
        &[(
            "data",
            vec![
                vec![Value::I32(5)],
                vec![Value::I32(1)],
                vec![Value::I32(9)],
                vec![Value::I32(3)],
            ],
        )],
        "result",
    );
}

/// Regression test: ordering comparisons on interned string columns must compare
/// string content (lexicographic), not raw intern IDs (insertion order).
#[cfg(feature = "specialized")]
#[test]
fn test_packed_jit_string_ordering_comparison() {
    // Insert strings in non-alphabetical order so intern IDs don't match
    // lexicographic order: "cherry"=0, "apple"=1, "banana"=2.
    // If the JIT compared intern IDs, `a < b` would give wrong results.
    let cherry = Value::string("cherry");
    let apple = Value::string("apple");
    let banana = Value::string("banana");
    assert_packed_jit_equivalence(
        r#"
            relation edge(String, String);
            relation sorted(String, String);
            sorted(a, b) <-- edge(a, b), edge(b, a), if a < b;
        "#,
        &[(
            "edge",
            vec![
                vec![cherry.clone(), apple.clone()],
                vec![apple.clone(), cherry.clone()],
                vec![banana.clone(), apple.clone()],
                vec![apple.clone(), banana.clone()],
                vec![cherry.clone(), banana.clone()],
                vec![banana.clone(), cherry.clone()],
            ],
        )],
        "sorted",
    );
}

// ─── HashInternTable / registered-custom-type packed storage wiring ──────────
//
// These tests exercise `Engine::register_type` participating in `PackedStorage`/JIT
// packed evaluation via `HashInternTable` (see `specialized::custom_intern_table`).

/// A registered custom type used by the tests below. Implements the traits
/// `DynValue`'s blanket impl requires (`Clone + Eq + Hash + Ord + Debug + Display`).
#[derive(Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
struct Pt {
    x: i32,
    y: i32,
}

impl std::fmt::Display for Pt {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Pt({}, {})", self.x, self.y)
    }
}

fn register_pt(engine: &mut Engine) {
    engine.register_type(
        "Pt",
        |args| {
            let x = args.first()?.as_i32()?;
            let y = args.get(1)?.as_i32()?;
            Some(Value::custom(Pt { x, y }))
        },
        |val| {
            let p = val.downcast_custom::<Pt>()?;
            Some(vec![Value::I32(p.x), Value::I32(p.y)])
        },
    );
}

/// Test 1: `assert_packed_jit_equivalence`-shaped check for a relation whose column
/// is a registered custom type — asserts both packed storage AND JIT engagement.
/// Unlike `assert_packed_jit_equivalence`, `register_type` must run on each engine
/// before facts are inserted, so this reimplements the comparison inline.
#[cfg(feature = "specialized")]
#[test]
fn test_custom_type_packed_jit_equivalence() {
    let src = r#"
        relation data(i32, Pt);
        relation same_x(i32, i32);
        same_x(a, b) <-- data(a, p), data(b, p);
    "#;
    let ast: AscentProgram = syn::parse_str(src).expect("parse");
    let program = Program::from_ast(ast).expect("lowering should succeed");

    let facts = [
        (0i32, Pt { x: 1, y: 2 }),
        (1i32, Pt { x: 1, y: 2 }),
        (2i32, Pt { x: 3, y: 4 }),
    ];

    // Interpreted baseline.
    let mut engine_interp = Engine::new(program.clone());
    register_pt(&mut engine_interp);
    for (a, p) in &facts {
        engine_interp
            .insert("data", vec![Value::I32(*a), Value::custom(p.clone())])
            .unwrap();
    }
    engine_interp.run().unwrap();
    let mut interp_results: Vec<Vec<Value>> = engine_interp
        .relation("same_x")
        .unwrap()
        .iter()
        .map(|t| t.to_vec())
        .collect();
    interp_results.sort_by(|a, b| format!("{a:?}").cmp(&format!("{b:?}")));

    // JIT run.
    let mut engine_jit = Engine::new(program);
    register_pt(&mut engine_jit);
    engine_jit.enable_jit().expect("JIT init should succeed");
    for (a, p) in &facts {
        engine_jit
            .insert("data", vec![Value::I32(*a), Value::custom(p.clone())])
            .unwrap();
    }
    engine_jit.run().unwrap();

    let stats = engine_jit.jit_stats();
    assert!(
        stats.jit_engaged(),
        "expected JIT engagement for a registered-custom-type relation, but every \
         stratum fell back to interpretation: {:?}",
        stats.fallback_strata
    );

    engine_jit.materialize();

    assert!(
        engine_jit.relation("data").unwrap().is_packed(),
        "relation 'data' (declared with registered custom type `Pt`) expected Packed \
         storage now that HashInternTable is wired up"
    );

    let mut jit_results: Vec<Vec<Value>> = engine_jit
        .relation("same_x")
        .unwrap()
        .iter()
        .map(|t| t.to_vec())
        .collect();
    jit_results.sort_by(|a, b| format!("{a:?}").cmp(&format!("{b:?}")));

    assert_eq!(
        interp_results, jit_results,
        "JIT results differ from interpreted for relation 'same_x'"
    );
}

/// Test 2 (Bug 1 regression): pattern-matching a value read back from packed storage
/// against the registered type's `TupleStruct` destructor must actually succeed.
/// Before the fix, `unpack` produced `Value::Interned` for custom types, so
/// `downcast_custom` returned `None` and the match silently returned `false`.
#[test]
fn test_custom_type_readback_pattern_match_succeeds() {
    let src = r#"
        relation data(i32, Pt);
        relation matched(i32);
        matched(a) <-- data(a, p), if let Pt(x, y) = p, if x == y;
    "#;
    let ast: AscentProgram = syn::parse_str(src).expect("parse");
    let program = Program::from_ast(ast).expect("lowering should succeed");

    let mut engine = Engine::new(program);
    register_pt(&mut engine);
    engine
        .insert(
            "data",
            vec![Value::I32(0), Value::custom(Pt { x: 5, y: 5 })],
        )
        .unwrap();
    engine
        .insert(
            "data",
            vec![Value::I32(1), Value::custom(Pt { x: 1, y: 2 })],
        )
        .unwrap();
    engine.run().unwrap();

    let results: Vec<Vec<Value>> = engine
        .relation("matched")
        .unwrap()
        .iter()
        .map(|t| t.to_vec())
        .collect();
    assert_eq!(
        results,
        vec![vec![Value::I32(0)]],
        "expected the TupleStruct destructor match on a packed-storage-read-back \
         custom value to succeed for x == y and fail for x != y"
    );
}

/// Test 3 (Bug 1 regression): re-inserting a value read back from packed storage
/// (into the same or another relation) must not downgrade the relation to generic
/// storage. Before the fix, the read-back `Value::Interned` failed `pack_tuple`'s
/// type check against the `HashInternTable`-backed column, triggering a downgrade.
#[cfg(feature = "specialized")]
#[test]
fn test_custom_type_readback_reinsert_stays_packed() {
    let src = r#"
        relation data(i32, Pt);
        relation copy(i32, Pt);
        copy(a, p) <-- data(a, p);
    "#;
    let ast: AscentProgram = syn::parse_str(src).expect("parse");
    let program = Program::from_ast(ast).expect("lowering should succeed");

    let mut engine = Engine::new(program);
    register_pt(&mut engine);
    engine
        .insert(
            "data",
            vec![Value::I32(0), Value::custom(Pt { x: 7, y: 8 })],
        )
        .unwrap();
    engine.run().unwrap();
    engine.materialize();

    assert!(
        engine.relation("data").unwrap().is_packed(),
        "source relation 'data' should be packed"
    );
    assert!(
        engine.relation("copy").unwrap().is_packed(),
        "'copy' should stay Packed after the rule re-inserts a value read back from \
         'data' packed storage — a downgrade to Generic here is exactly Bug 1's \
         re-insertion failure mode"
    );

    let copy_results: Vec<Vec<Value>> = engine
        .relation("copy")
        .unwrap()
        .iter()
        .map(|t| t.to_vec())
        .collect();
    assert_eq!(copy_results.len(), 1);
    assert_eq!(copy_results[0][0], Value::I32(0));
    assert_eq!(
        copy_results[0][1].downcast_custom::<Pt>(),
        Some(&Pt { x: 7, y: 8 })
    );
}

/// Test 4 (Bug 2): two engines share one JIT compiler (`share_jit_compiler`) and each
/// registers the same-named custom type with different underlying data. Proves the
/// chosen fix (process-global `HashInternTable` keyed by type name — option (a) in the
/// plan) actually prevents cross-engine pointer contamination: both engines resolve
/// the same intern table `Arc` for `"Pt"`, so JIT code compiled while sharing the
/// compiler bakes an address that is valid (and correct) for both engines.
///
/// Note on semantics: with option (a), engine A and engine B do *not* have isolated
/// per-engine tables for "Pt" — they share one process-global id space, matching how
/// the existing global `StringTable` already behaves. This test therefore proves
/// "no dangling/mismatched pointer, and both engines still get correct per-value
/// results" rather than "table isolation across engines" (option (b) would have
/// provided the latter, at the cost of plumbing the table pointer through the JIT
/// runtime context and into `stratum_fingerprint`).
#[cfg(all(feature = "specialized", feature = "jit", target_arch = "x86_64"))]
#[test]
fn test_custom_type_shared_jit_compiler_two_engines() {
    let src = r#"
        relation data(i32, Pt);
        relation same_x(i32, i32);
        same_x(a, b) <-- data(a, p), data(b, p);
    "#;

    let ast_a: AscentProgram = syn::parse_str(src).expect("parse A");
    let program_a = Program::from_ast(ast_a).expect("lower A");
    let ast_b: AscentProgram = syn::parse_str(src).expect("parse B");
    let program_b = Program::from_ast(ast_b).expect("lower B");

    // Engine A's data.
    let mut engine_a = Engine::new(program_a);
    register_pt(&mut engine_a);
    engine_a.enable_jit().expect("JIT init");
    engine_a
        .insert(
            "data",
            vec![Value::I32(0), Value::custom(Pt { x: 1, y: 1 })],
        )
        .unwrap();
    engine_a
        .insert(
            "data",
            vec![Value::I32(1), Value::custom(Pt { x: 1, y: 1 })],
        )
        .unwrap();
    engine_a.run().unwrap();
    engine_a.materialize();

    let a_results: Vec<Vec<Value>> = engine_a
        .relation("same_x")
        .unwrap()
        .iter()
        .map(|t| t.to_vec())
        .collect();
    assert!(
        !a_results.is_empty(),
        "A: expected at least one same_x pair"
    );

    // Share the compiled JIT with engine B, which registers "Pt" independently with
    // DIFFERENT underlying data than A used.
    let shared = engine_a.share_jit_compiler().expect("share JIT");
    let mut engine_b = Engine::new(program_b);
    register_pt(&mut engine_b);
    engine_b.set_jit_compiler(shared);
    engine_b
        .insert(
            "data",
            vec![Value::I32(10), Value::custom(Pt { x: 9, y: 9 })],
        )
        .unwrap();
    engine_b
        .insert(
            "data",
            vec![Value::I32(11), Value::custom(Pt { x: 2, y: 2 })],
        )
        .unwrap();
    engine_b.run().unwrap();
    engine_b.materialize();

    // B's two Pt values are distinct from each other, so same_x should contain only
    // the trivial reflexive pairs (10,10) and (11,11) — no cross pair between B's two
    // ids (since B's Pts differ), and critically no pair involving A's ids (0, 1) or
    // A's shared Pt{1,1}, which would indicate cross-engine intern table
    // contamination (B reading A's ids back out of a shared-but-mismatched table).
    let mut b_results: Vec<Vec<Value>> = engine_b
        .relation("same_x")
        .unwrap()
        .iter()
        .map(|t| t.to_vec())
        .collect();
    b_results.sort_by(|a, b| format!("{a:?}").cmp(&format!("{b:?}")));
    assert_eq!(
        b_results,
        vec![
            vec![Value::I32(10), Value::I32(10)],
            vec![Value::I32(11), Value::I32(11)],
        ],
        "B: expected only reflexive same_x pairs for its own distinct Pt values — \
         cross-engine intern table contamination would show extra/missing pairs"
    );

    let stats_b = engine_b.jit_stats();
    assert!(
        stats_b.jit_engaged(),
        "expected engine B to actually JIT-compile (sharing A's compiler), but every \
         stratum fell back to interpretation: {:?}",
        stats_b.fallback_strata
    );
}
