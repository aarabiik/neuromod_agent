//! Pure-Rust Emotion-Driven Neuro-Symbolic Python Program Inventor (Mini-AlphaEvolve + DreamCoder).
//! Synthesizes brand-new Python 3.12 functions strictly from input->output examples (ZERO memorization!),
//! driven by SomaticAffectCore (frustration widens search, curiosity refines, Eureka rewards discovery),
//! verified by real Python 3.12 execution, and saved as reusable library primitives in RustBrain.

use crate::memory::{BrainBridge, SomaticAffectCore};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use rayon::prelude::*;
use std::process::{Command, Stdio};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

const MAX_VAL: i128 = 1_000_000_000_000;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Expr {
    Var(usize), // 0 = x (or arr elem), 1 = y (or index i / acc)
    LoopVar,    // loop variable `k` inside SumRange / ProdRange
    Const(i64),
    Add(Box<Expr>, Box<Expr>),
    Sub(Box<Expr>, Box<Expr>),
    Mul(Box<Expr>, Box<Expr>),
    FloorDiv(Box<Expr>, Box<Expr>),
    Mod(Box<Expr>, Box<Expr>),
    Abs(Box<Expr>),
    Neg(Box<Expr>),
    Max(Box<Expr>, Box<Expr>),
    Min(Box<Expr>, Box<Expr>),
    BitXor(Box<Expr>, Box<Expr>),
    /// `then_e if (cond % 2 == 0) else else_e`
    IfEven(Box<Expr>, Box<Expr>, Box<Expr>),
    /// `then_e if (a > b) else else_e`
    IfGt(Box<Expr>, Box<Expr>, Box<Expr>, Box<Expr>),
    /// `sum(body(k) for k in range(1, bound + 1))`
    SumRange(Box<Expr>, Box<Expr>),
    /// `math.prod(body(k) for k in range(1, bound + 1))`
    ProdRange(Box<Expr>, Box<Expr>),
    /// Call a previously invented helper function from the agent's learned library!
    LibCall(usize, Box<Expr>),
}

#[derive(Debug, Clone)]
pub struct LearnedPrimitive {
    pub name: String,
    pub expr: Expr,
    pub python_def: String,
}

#[derive(Debug, Clone)]
pub enum ListProg {
    /// `[expr(x, i) for i, x in enumerate(arr)]`
    Map(Expr),
    /// Running accumulator: `acc = init; for x in arr: acc = step(x, acc); out.append(acc)`
    PrefixScan(i64, Expr),
    /// `[out_expr(x, i) for i, x in enumerate(arr) if pred_expr(x, i) > 0]`
    FilterGtZero(Expr, Expr),
    /// `[out_expr(x, i) for i, x in enumerate(arr) if pred_expr(x, i) % 2 == 0]`
    FilterEven(Expr, Expr),
}

#[derive(Debug, Clone)]
pub enum TaskSpec {
    Scalar { arity: usize, examples: Vec<(Vec<i64>, i64)> },
    ListToList { examples: Vec<(Vec<i64>, Vec<i64>)> },
    ListToScalar { examples: Vec<(Vec<i64>, i64)> },
}

#[derive(Debug, Clone)]
pub struct CodeInventionReport {
    pub solved: bool,
    pub python_code: String,
    pub verified_by_python: bool,
    pub python_stdout: String,
    pub generations: usize,
    pub candidates_evaluated: usize,
    pub elapsed_ms: f64,
    pub best_error: f64,
    pub ast_size: usize,
    pub used_library_helpers: Vec<String>,
    pub frustration_peaks: usize,
    pub eureka_dopamine_delta: f32,
    pub extrapolations: Vec<(String, String)>,
}

impl Expr {
    pub fn size(&self) -> usize {
        match self {
            Expr::Var(_) | Expr::LoopVar | Expr::Const(_) => 1,
            Expr::Abs(a) | Expr::Neg(a) | Expr::LibCall(_, a) => 1 + a.size(),
            Expr::Add(a, b)
            | Expr::Sub(a, b)
            | Expr::Mul(a, b)
            | Expr::FloorDiv(a, b)
            | Expr::Mod(a, b)
            | Expr::Max(a, b)
            | Expr::Min(a, b)
            | Expr::BitXor(a, b)
            | Expr::SumRange(a, b)
            | Expr::ProdRange(a, b) => 1 + a.size() + b.size(),
            Expr::IfEven(c, t, e) => 1 + c.size() + t.size() + e.size(),
            Expr::IfGt(a, b, t, e) => 1 + a.size() + b.size() + t.size() + e.size(),
        }
    }

    pub fn uses_var(&self, idx: usize) -> bool {
        match self {
            Expr::Var(v) => *v == idx,
            Expr::LoopVar | Expr::Const(_) => false,
            Expr::Abs(a) | Expr::Neg(a) | Expr::LibCall(_, a) => a.uses_var(idx),
            Expr::Add(a, b) | Expr::Sub(a, b) | Expr::Mul(a, b) | Expr::FloorDiv(a, b)
            | Expr::Mod(a, b) | Expr::Max(a, b) | Expr::Min(a, b) | Expr::BitXor(a, b)
            | Expr::SumRange(a, b) | Expr::ProdRange(a, b) => a.uses_var(idx) || b.uses_var(idx),
            Expr::IfEven(c, t, e) => c.uses_var(idx) || t.uses_var(idx) || e.uses_var(idx),
            Expr::IfGt(a, b, t, e) => a.uses_var(idx) || b.uses_var(idx) || t.uses_var(idx) || e.uses_var(idx),
        }
    }

    pub fn collect_libs(&self, out: &mut Vec<usize>) {
        match self {
            Expr::LibCall(id, a) => {
                if !out.contains(id) { out.push(*id); }
                a.collect_libs(out);
            }
            Expr::Abs(a) | Expr::Neg(a) => a.collect_libs(out),
            Expr::Add(a, b) | Expr::Sub(a, b) | Expr::Mul(a, b) | Expr::FloorDiv(a, b)
            | Expr::Mod(a, b) | Expr::Max(a, b) | Expr::Min(a, b) | Expr::BitXor(a, b)
            | Expr::SumRange(a, b) | Expr::ProdRange(a, b) => { a.collect_libs(out); b.collect_libs(out); }
            Expr::IfEven(c, t, e) => { c.collect_libs(out); t.collect_libs(out); e.collect_libs(out); }
            Expr::IfGt(a, b, t, e) => { a.collect_libs(out); b.collect_libs(out); t.collect_libs(out); e.collect_libs(out); }
            _ => {}
        }
    }

    /// Safe, overflow-guarded native Rust evaluation (exact Python `//` and `%` semantics!).
    pub fn eval(&self, vars: &[i64], loop_k: Option<i64>, lib: &[LearnedPrimitive], depth: usize) -> Option<i64> {
        if depth > 14 { return None; }
        let res: i128 = match self {
            Expr::Var(i) => *vars.get(*i)? as i128,
            Expr::LoopVar => loop_k? as i128,
            Expr::Const(c) => *c as i128,
            Expr::Abs(a) => (a.eval(vars, loop_k, lib, depth + 1)? as i128).abs(),
            Expr::Neg(a) => -(a.eval(vars, loop_k, lib, depth + 1)? as i128),
            Expr::Add(a, b) => (a.eval(vars, loop_k, lib, depth + 1)? as i128) + (b.eval(vars, loop_k, lib, depth + 1)? as i128),
            Expr::Sub(a, b) => (a.eval(vars, loop_k, lib, depth + 1)? as i128) - (b.eval(vars, loop_k, lib, depth + 1)? as i128),
            Expr::Mul(a, b) => (a.eval(vars, loop_k, lib, depth + 1)? as i128).checked_mul(b.eval(vars, loop_k, lib, depth + 1)? as i128)?,
            Expr::FloorDiv(a, b) => {
                let x = a.eval(vars, loop_k, lib, depth + 1)?;
                let y = b.eval(vars, loop_k, lib, depth + 1)?;
                if y == 0 { return None; }
                x.div_euclid(y) as i128
            }
            Expr::Mod(a, b) => {
                let x = a.eval(vars, loop_k, lib, depth + 1)?;
                let y = b.eval(vars, loop_k, lib, depth + 1)?;
                if y <= 0 { return None; }
                x.rem_euclid(y) as i128
            }
            Expr::Max(a, b) => (a.eval(vars, loop_k, lib, depth + 1)? as i128).max(b.eval(vars, loop_k, lib, depth + 1)? as i128),
            Expr::Min(a, b) => (a.eval(vars, loop_k, lib, depth + 1)? as i128).min(b.eval(vars, loop_k, lib, depth + 1)? as i128),
            Expr::BitXor(a, b) => ((a.eval(vars, loop_k, lib, depth + 1)?) ^ (b.eval(vars, loop_k, lib, depth + 1)?)) as i128,
            Expr::IfEven(c, t, e) => {
                let cv = c.eval(vars, loop_k, lib, depth + 1)?;
                if cv.rem_euclid(2) == 0 {
                    t.eval(vars, loop_k, lib, depth + 1)? as i128
                } else {
                    e.eval(vars, loop_k, lib, depth + 1)? as i128
                }
            }
            Expr::IfGt(a, b, t, e) => {
                let av = a.eval(vars, loop_k, lib, depth + 1)?;
                let bv = b.eval(vars, loop_k, lib, depth + 1)?;
                if av > bv {
                    t.eval(vars, loop_k, lib, depth + 1)? as i128
                } else {
                    e.eval(vars, loop_k, lib, depth + 1)? as i128
                }
            }
            Expr::SumRange(bound_e, body) => {
                let n = bound_e.eval(vars, loop_k, lib, depth + 1)?;
                if !(0..=64).contains(&n) { return None; }
                let mut acc: i128 = 0;
                for k in 1..=n {
                    acc += body.eval(vars, Some(k), lib, depth + 1)? as i128;
                    if acc.abs() > MAX_VAL { return None; }
                }
                acc
            }
            Expr::ProdRange(bound_e, body) => {
                let n = bound_e.eval(vars, loop_k, lib, depth + 1)?;
                if !(0..=16).contains(&n) { return None; }
                let mut acc: i128 = 1;
                for k in 1..=n {
                    acc = acc.checked_mul(body.eval(vars, Some(k), lib, depth + 1)? as i128)?;
                    if acc.abs() > MAX_VAL { return None; }
                }
                acc
            }
            Expr::LibCall(idx, arg) => {
                let prim = lib.get(*idx)?;
                let av = arg.eval(vars, loop_k, lib, depth + 1)?;
                prim.expr.eval(&[av], None, lib, depth + 1)? as i128
            }
        };
        if res.abs() > MAX_VAL { return None; }
        Some(res as i64)
    }

    pub fn simplify(&self) -> Expr {
        match self {
            Expr::Add(a, b) => {
                let (sa, sb) = (a.simplify(), b.simplify());
                match (&sa, &sb) {
                    (Expr::Const(0), _) => sb,
                    (_, Expr::Const(0)) => sa,
                    (Expr::Const(x), Expr::Const(y)) => Expr::Const(x.saturating_add(*y)),
                    _ => Expr::Add(Box::new(sa), Box::new(sb)),
                }
            }
            Expr::Sub(a, b) => {
                let (sa, sb) = (a.simplify(), b.simplify());
                if sa == sb { return Expr::Const(0); }
                match (&sa, &sb) {
                    (_, Expr::Const(0)) => sa,
                    (Expr::Const(x), Expr::Const(y)) => Expr::Const(x.saturating_sub(*y)),
                    _ => Expr::Sub(Box::new(sa), Box::new(sb)),
                }
            }
            Expr::Mul(a, b) => {
                let (sa, sb) = (a.simplify(), b.simplify());
                match (&sa, &sb) {
                    (Expr::Const(0), _) | (_, Expr::Const(0)) => Expr::Const(0),
                    (Expr::Const(1), _) => sb,
                    (_, Expr::Const(1)) => sa,
                    (Expr::Const(x), Expr::Const(y)) => Expr::Const(x.saturating_mul(*y)),
                    _ => Expr::Mul(Box::new(sa), Box::new(sb)),
                }
            }
            Expr::FloorDiv(a, b) => {
                let (sa, sb) = (a.simplify(), b.simplify());
                if matches!(sb, Expr::Const(1)) { return sa; }
                Expr::FloorDiv(Box::new(sa), Box::new(sb))
            }
            Expr::Abs(a) => {
                let sa = a.simplify();
                if let Expr::Const(x) = sa { Expr::Const(x.abs()) } else { Expr::Abs(Box::new(sa)) }
            }
            Expr::Neg(a) => {
                let sa = a.simplify();
                match sa {
                    Expr::Const(x) => Expr::Const(-x),
                    Expr::Neg(inner) => *inner,
                    other => Expr::Neg(Box::new(other)),
                }
            }
            Expr::IfEven(c, t, e) => {
                let (sc, st, se) = (c.simplify(), t.simplify(), e.simplify());
                if st == se { st } else { Expr::IfEven(Box::new(sc), Box::new(st), Box::new(se)) }
            }
            Expr::IfGt(a, b, t, e) => {
                let (sa, sb, st, se) = (a.simplify(), b.simplify(), t.simplify(), e.simplify());
                if st == se { st } else { Expr::IfGt(Box::new(sa), Box::new(sb), Box::new(st), Box::new(se)) }
            }
            Expr::SumRange(b, body) => Expr::SumRange(Box::new(b.simplify()), Box::new(body.simplify())),
            Expr::ProdRange(b, body) => Expr::ProdRange(Box::new(b.simplify()), Box::new(body.simplify())),
            Expr::Mod(a, b) => Expr::Mod(Box::new(a.simplify()), Box::new(b.simplify())),
            Expr::Max(a, b) => Expr::Max(Box::new(a.simplify()), Box::new(b.simplify())),
            Expr::Min(a, b) => Expr::Min(Box::new(a.simplify()), Box::new(b.simplify())),
            Expr::BitXor(a, b) => Expr::BitXor(Box::new(a.simplify()), Box::new(b.simplify())),
            Expr::LibCall(id, a) => Expr::LibCall(*id, Box::new(a.simplify())),
            other => other.clone(),
        }
    }

    pub fn to_python(&self, var_names: &[&str], lib: &[LearnedPrimitive]) -> String {
        match self {
            Expr::Var(i) => var_names.get(*i).copied().unwrap_or("x").to_string(),
            Expr::LoopVar => "k".to_string(),
            Expr::Const(c) => c.to_string(),
            Expr::Abs(a) => format!("abs({})", a.to_python(var_names, lib)),
            Expr::Neg(a) => format!("(-{})", a.to_python(var_names, lib)),
            Expr::Add(a, b) => format!("({} + {})", a.to_python(var_names, lib), b.to_python(var_names, lib)),
            Expr::Sub(a, b) => format!("({} - {})", a.to_python(var_names, lib), b.to_python(var_names, lib)),
            Expr::Mul(a, b) => format!("({} * {})", a.to_python(var_names, lib), b.to_python(var_names, lib)),
            Expr::FloorDiv(a, b) => format!("({} // {})", a.to_python(var_names, lib), b.to_python(var_names, lib)),
            Expr::Mod(a, b) => format!("({} % {})", a.to_python(var_names, lib), b.to_python(var_names, lib)),
            Expr::Max(a, b) => format!("max({}, {})", a.to_python(var_names, lib), b.to_python(var_names, lib)),
            Expr::Min(a, b) => format!("min({}, {})", a.to_python(var_names, lib), b.to_python(var_names, lib)),
            Expr::BitXor(a, b) => format!("({} ^ {})", a.to_python(var_names, lib), b.to_python(var_names, lib)),
            Expr::IfEven(c, t, e) => format!(
                "({} if ({} % 2 == 0) else {})",
                t.to_python(var_names, lib),
                c.to_python(var_names, lib),
                e.to_python(var_names, lib)
            ),
            Expr::IfGt(a, b, t, e) => format!(
                "({} if ({} > {}) else {})",
                t.to_python(var_names, lib),
                a.to_python(var_names, lib),
                b.to_python(var_names, lib),
                e.to_python(var_names, lib)
            ),
            Expr::SumRange(bound, body) => format!(
                "sum({} for k in range(1, {} + 1))",
                body.to_python(var_names, lib),
                bound.to_python(var_names, lib)
            ),
            Expr::ProdRange(bound, body) => format!(
                "math.prod({} for k in range(1, {} + 1))",
                body.to_python(var_names, lib),
                bound.to_python(var_names, lib)
            ),
            Expr::LibCall(id, a) => {
                let name = lib.get(*id).map(|p| p.name.as_str()).unwrap_or("helper");
                format!("{name}({})", a.to_python(var_names, lib))
            }
        }
    }
}
fn random_leaf<R: Rng>(rng: &mut R, arity: usize, in_loop: bool) -> Expr {
    if in_loop && rng.gen_bool(0.55) {
        return Expr::LoopVar;
    }
    if rng.gen_bool(0.62) {
        Expr::Var(rng.gen_range(0..arity.max(1)))
    } else {
        let cs = [-2, -1, 0, 1, 2, 3, 4, 5, 10];
        Expr::Const(cs[rng.gen_range(0..cs.len())])
    }
}

fn random_expr<R: Rng>(
    rng: &mut R,
    arity: usize,
    in_loop: bool,
    depth: usize,
    lib_len: usize,
    allow_advanced: bool,
) -> Expr {
    if depth == 0 || rng.gen_bool(0.28) {
        return random_leaf(rng, arity, in_loop);
    }
    let roll: f32 = rng.gen();
    if allow_advanced && !in_loop && depth >= 2 && roll < 0.16 {
        let bound = random_expr(rng, arity, false, 1, lib_len, false);
        let body = random_expr(rng, arity, true, depth - 1, lib_len, false);
        return if rng.gen_bool(0.75) {
            Expr::SumRange(Box::new(bound), Box::new(body))
        } else {
            Expr::ProdRange(Box::new(bound), Box::new(body))
        };
    }
    if allow_advanced && depth >= 2 && roll < 0.30 {
        if rng.gen_bool(0.55) {
            return Expr::IfEven(
                Box::new(random_expr(rng, arity, in_loop, 1, lib_len, false)),
                Box::new(random_expr(rng, arity, in_loop, depth - 1, lib_len, false)),
                Box::new(random_expr(rng, arity, in_loop, depth - 1, lib_len, false)),
            );
        } else {
            return Expr::IfGt(
                Box::new(random_expr(rng, arity, in_loop, 1, lib_len, false)),
                Box::new(random_expr(rng, arity, in_loop, 1, lib_len, false)),
                Box::new(random_expr(rng, arity, in_loop, depth - 1, lib_len, false)),
                Box::new(random_expr(rng, arity, in_loop, depth - 1, lib_len, false)),
            );
        }
    }
    if lib_len > 0 && roll < 0.40 {
        let id = rng.gen_range(0..lib_len);
        return Expr::LibCall(id, Box::new(random_expr(rng, arity, in_loop, depth - 1, 0, false)));
    }

    let op = rng.gen_range(0..10);
    let a = Box::new(random_expr(rng, arity, in_loop, depth - 1, lib_len, false));
    match op {
        0 => Expr::Add(a, Box::new(random_expr(rng, arity, in_loop, depth - 1, lib_len, false))),
        1 => Expr::Sub(a, Box::new(random_expr(rng, arity, in_loop, depth - 1, lib_len, false))),
        2 | 3 => Expr::Mul(a, Box::new(random_expr(rng, arity, in_loop, depth - 1, lib_len, false))),
        4 => Expr::FloorDiv(a, Box::new(random_expr(rng, arity, in_loop, 0, 0, false))),
        5 => Expr::Mod(a, Box::new(Expr::Const([2, 3, 4, 5, 10][rng.gen_range(0..5)]))),
        6 => Expr::Abs(a),
        7 => Expr::Max(a, Box::new(random_expr(rng, arity, in_loop, depth - 1, lib_len, false))),
        8 => Expr::Min(a, Box::new(random_expr(rng, arity, in_loop, depth - 1, lib_len, false))),
        _ => Expr::BitXor(a, Box::new(random_expr(rng, arity, in_loop, depth - 1, lib_len, false))),
    }
}

fn mutate_expr<R: Rng>(e: &Expr, rng: &mut R, arity: usize, in_loop: bool, lib_len: usize, boldness: f32) -> Expr {
    let r: f32 = rng.gen();
    // Wrap-mutation: e -> e + 1, e - 1, e + x, e * 2, or unwrap child (crucial for escaping local minima like 3*x -> 3*x + 1!)
    if r < 0.18 {
        let leaf = random_leaf(rng, arity, in_loop);
        return match rng.gen_range(0..5) {
            0 => Expr::Add(Box::new(e.clone()), Box::new(Expr::Const(1))),
            1 => Expr::Sub(Box::new(e.clone()), Box::new(Expr::Const(1))),
            2 => Expr::Add(Box::new(e.clone()), Box::new(leaf)),
            3 => Expr::Sub(Box::new(e.clone()), Box::new(leaf)),
            _ => Expr::Mul(Box::new(e.clone()), Box::new(leaf)),
        };
    }
    if r < (0.34 + 0.22 * boldness) {
        return random_expr(rng, arity, in_loop, if boldness > 0.5 { 3 } else { 2 }, lib_len, true);
    }
    match e {
        Expr::Const(c) => Expr::Const((*c + rng.gen_range(-3..=3)).clamp(-20, 50)),
        Expr::Var(_) | Expr::LoopVar => random_leaf(rng, arity, in_loop),
        Expr::Abs(a) => Expr::Abs(Box::new(mutate_expr(a, rng, arity, in_loop, lib_len, boldness))),
        Expr::Neg(a) => Expr::Neg(Box::new(mutate_expr(a, rng, arity, in_loop, lib_len, boldness))),
        Expr::LibCall(id, a) => Expr::LibCall(*id, Box::new(mutate_expr(a, rng, arity, in_loop, lib_len, boldness))),
        Expr::Add(a, b) => mutate_bin(a, b, 0, rng, arity, in_loop, lib_len, boldness),
        Expr::Sub(a, b) => mutate_bin(a, b, 1, rng, arity, in_loop, lib_len, boldness),
        Expr::Mul(a, b) => mutate_bin(a, b, 2, rng, arity, in_loop, lib_len, boldness),
        Expr::FloorDiv(a, b) => mutate_bin(a, b, 3, rng, arity, in_loop, lib_len, boldness),
        Expr::Mod(a, b) => mutate_bin(a, b, 4, rng, arity, in_loop, lib_len, boldness),
        Expr::Max(a, b) => mutate_bin(a, b, 5, rng, arity, in_loop, lib_len, boldness),
        Expr::Min(a, b) => mutate_bin(a, b, 6, rng, arity, in_loop, lib_len, boldness),
        Expr::BitXor(a, b) => mutate_bin(a, b, 7, rng, arity, in_loop, lib_len, boldness),
        Expr::IfEven(c, t, el) => match rng.gen_range(0..3) {
            0 => Expr::IfEven(Box::new(mutate_expr(c, rng, arity, in_loop, lib_len, boldness)), t.clone(), el.clone()),
            1 => Expr::IfEven(c.clone(), Box::new(mutate_expr(t, rng, arity, in_loop, lib_len, boldness)), el.clone()),
            _ => Expr::IfEven(c.clone(), t.clone(), Box::new(mutate_expr(el, rng, arity, in_loop, lib_len, boldness))),
        },
        Expr::IfGt(a, b, t, el) => match rng.gen_range(0..4) {
            0 => Expr::IfGt(Box::new(mutate_expr(a, rng, arity, in_loop, lib_len, boldness)), b.clone(), t.clone(), el.clone()),
            1 => Expr::IfGt(a.clone(), Box::new(mutate_expr(b, rng, arity, in_loop, lib_len, boldness)), t.clone(), el.clone()),
            2 => Expr::IfGt(a.clone(), b.clone(), Box::new(mutate_expr(t, rng, arity, in_loop, lib_len, boldness)), el.clone()),
            _ => Expr::IfGt(a.clone(), b.clone(), t.clone(), Box::new(mutate_expr(el, rng, arity, in_loop, lib_len, boldness))),
        },
        Expr::SumRange(b, body) => if rng.gen_bool(0.35) {
            Expr::SumRange(Box::new(mutate_expr(b, rng, arity, false, lib_len, boldness)), body.clone())
        } else {
            Expr::SumRange(b.clone(), Box::new(mutate_expr(body, rng, arity, true, lib_len, boldness)))
        },
        Expr::ProdRange(b, body) => if rng.gen_bool(0.35) {
            Expr::ProdRange(Box::new(mutate_expr(b, rng, arity, false, lib_len, boldness)), body.clone())
        } else {
            Expr::ProdRange(b.clone(), Box::new(mutate_expr(body, rng, arity, true, lib_len, boldness)))
        },
    }
}

#[allow(clippy::too_many_arguments)]
fn mutate_bin<R: Rng>(a: &Expr, b: &Expr, op_kind: usize, rng: &mut R, arity: usize, in_loop: bool, lib_len: usize, boldness: f32) -> Expr {
    let kind = if rng.gen_bool(0.22) { rng.gen_range(0..8) } else { op_kind };
    let (na, nb) = if rng.gen_bool(0.5) {
        (Box::new(mutate_expr(a, rng, arity, in_loop, lib_len, boldness)), Box::new(b.clone()))
    } else {
        (Box::new(a.clone()), Box::new(mutate_expr(b, rng, arity, in_loop, lib_len, boldness)))
    };
    match kind {
        0 => Expr::Add(na, nb), 1 => Expr::Sub(na, nb), 2 => Expr::Mul(na, nb),
        3 => Expr::FloorDiv(na, nb), 4 => Expr::Mod(na, nb),
        5 => Expr::Max(na, nb), 6 => Expr::Min(na, nb), _ => Expr::BitXor(na, nb),
    }
}

fn crossover_expr<R: Rng>(a: &Expr, b: &Expr, rng: &mut R) -> Expr {
    let donor = match b {
        Expr::Add(x, y) | Expr::Sub(x, y) | Expr::Mul(x, y) | Expr::Max(x, y) | Expr::Min(x, y) => {
            if rng.gen_bool(0.5) { x.as_ref() } else { y.as_ref() }
        }
        Expr::IfEven(_, t, e) | Expr::IfGt(_, _, t, e) => if rng.gen_bool(0.5) { t.as_ref() } else { e.as_ref() },
        _ => b,
    };
    match a {
        Expr::Add(x, y) => if rng.gen_bool(0.5) { Expr::Add(Box::new(donor.clone()), y.clone()) } else { Expr::Add(x.clone(), Box::new(donor.clone())) },
        Expr::Sub(x, y) => if rng.gen_bool(0.5) { Expr::Sub(Box::new(donor.clone()), y.clone()) } else { Expr::Sub(x.clone(), Box::new(donor.clone())) },
        Expr::Mul(x, y) => if rng.gen_bool(0.5) { Expr::Mul(Box::new(donor.clone()), y.clone()) } else { Expr::Mul(x.clone(), Box::new(donor.clone())) },
        Expr::IfEven(c, t, e) => if rng.gen_bool(0.5) { Expr::IfEven(c.clone(), Box::new(donor.clone()), e.clone()) } else { Expr::IfEven(c.clone(), t.clone(), Box::new(donor.clone())) },
        Expr::IfGt(p, q, t, e) => if rng.gen_bool(0.5) { Expr::IfGt(p.clone(), q.clone(), Box::new(donor.clone()), e.clone()) } else { Expr::IfGt(p.clone(), q.clone(), t.clone(), Box::new(donor.clone())) },
        _ => Expr::Add(Box::new(a.clone()), Box::new(donor.clone())),
    }
}

fn eval_scalar_loss(expr: &Expr, examples: &[(Vec<i64>, i64)], lib: &[LearnedPrimitive]) -> f64 {
    let mut err_sum = 0.0f64;
    for (inp, target) in examples {
        let Some(got) = expr.eval(inp, None, lib, 0) else { return 1e12; };
        err_sum += (got as i128 - *target as i128).abs() as f64;
    }
    err_sum / (examples.len().max(1) as f64)
}

impl ListProg {
    fn eval(&self, arr: &[i64], lib: &[LearnedPrimitive]) -> Option<Vec<i64>> {
        match self {
            ListProg::Map(e) => {
                let mut out = Vec::with_capacity(arr.len());
                for (i, &x) in arr.iter().enumerate() { out.push(e.eval(&[x, i as i64], None, lib, 0)?); }
                Some(out)
            }
            ListProg::PrefixScan(init, step) => {
                let mut acc = *init;
                let mut out = Vec::with_capacity(arr.len());
                for &x in arr { acc = step.eval(&[x, acc], None, lib, 0)?; out.push(acc); }
                Some(out)
            }
            ListProg::FilterGtZero(pred, out_e) => {
                let mut out = Vec::new();
                for (i, &x) in arr.iter().enumerate() {
                    if pred.eval(&[x, i as i64], None, lib, 0)? > 0 { out.push(out_e.eval(&[x, i as i64], None, lib, 0)?); }
                }
                Some(out)
            }
            ListProg::FilterEven(pred, out_e) => {
                let mut out = Vec::new();
                for (i, &x) in arr.iter().enumerate() {
                    if pred.eval(&[x, i as i64], None, lib, 0)?.rem_euclid(2) == 0 { out.push(out_e.eval(&[x, i as i64], None, lib, 0)?); }
                }
                Some(out)
            }
        }
    }

    fn size(&self) -> usize {
        match self {
            ListProg::Map(e) => 1 + e.size(),
            ListProg::PrefixScan(_, e) => 2 + e.size(),
            ListProg::FilterGtZero(p, o) | ListProg::FilterEven(p, o) => 2 + p.size() + o.size(),
        }
    }

    fn to_python(&self, lib: &[LearnedPrimitive]) -> String {
        match self {
            ListProg::Map(e) => {
                let se = e.simplify();
                if se.uses_var(1) {
                    format!("def solve(arr):\n    return [{} for i, x in enumerate(arr)]", se.to_python(&["x", "i"], lib))
                } else {
                    format!("def solve(arr):\n    return [{} for x in arr]", se.to_python(&["x", "i"], lib))
                }
            }
            ListProg::PrefixScan(init, step) => {
                let ss = step.simplify();
                format!(
                    "def solve(arr):\n    acc = {init}\n    out = []\n    for x in arr:\n        acc = {}\n        out.append(acc)\n    return out",
                    ss.to_python(&["x", "acc"], lib)
                )
            }
            ListProg::FilterGtZero(p, o) => {
                let (sp, so) = (p.simplify(), o.simplify());
                if sp.uses_var(1) || so.uses_var(1) {
                    format!("def solve(arr):\n    return [{} for i, x in enumerate(arr) if ({}) > 0]", so.to_python(&["x", "i"], lib), sp.to_python(&["x", "i"], lib))
                } else {
                    format!("def solve(arr):\n    return [{} for x in arr if ({}) > 0]", so.to_python(&["x", "i"], lib), sp.to_python(&["x", "i"], lib))
                }
            }
            ListProg::FilterEven(p, o) => {
                let (sp, so) = (p.simplify(), o.simplify());
                if sp.uses_var(1) || so.uses_var(1) {
                    format!("def solve(arr):\n    return [{} for i, x in enumerate(arr) if ({}) % 2 == 0]", so.to_python(&["x", "i"], lib), sp.to_python(&["x", "i"], lib))
                } else {
                    format!("def solve(arr):\n    return [{} for x in arr if ({}) % 2 == 0]", so.to_python(&["x", "i"], lib), sp.to_python(&["x", "i"], lib))
                }
            }
        }
    }
}

fn eval_list_loss(prog: &ListProg, examples: &[(Vec<i64>, Vec<i64>)], lib: &[LearnedPrimitive]) -> f64 {
    let mut err = 0.0f64;
    for (inp, tgt) in examples {
        let Some(got) = prog.eval(inp, lib) else { return 1e12; };
        let len_diff = (got.len() as isize - tgt.len() as isize).unsigned_abs() as f64;
        err += len_diff * 50.0;
        let common = got.len().min(tgt.len());
        for i in 0..common { err += (got[i] as i128 - tgt[i] as i128).abs() as f64; }
    }
    err / (examples.len().max(1) as f64)
}

fn eval_list_to_scalar_loss(expr: &Expr, examples: &[(Vec<i64>, i64)], lib: &[LearnedPrimitive]) -> f64 {
    let mut err = 0.0f64;
    for (inp, tgt) in examples {
        let mut acc: i128 = 0;
        for (i, &x) in inp.iter().enumerate() {
            let Some(v) = expr.eval(&[x, i as i64], None, lib, 0) else { return 1e12; };
            acc += v as i128;
            if acc.abs() > MAX_VAL { return 1e12; }
        }
        err += (acc - *tgt as i128).abs() as f64;
    }
    err / (examples.len().max(1) as f64)
}
/// Execute invented Python 3.12 code in isolated mode (`python -I -S`) against all examples + unseen extrapolation inputs.
fn verify_in_real_python(code: &str, spec: &TaskSpec) -> (bool, String, Vec<(String, String)>) {
    let mut script = String::from("import math\n");
    script.push_str(code);
    script.push_str("\n\n");

    let mut extrap_exprs: Vec<String> = Vec::new();
    match spec {
        TaskSpec::Scalar { arity, examples } => {
            for (inp, tgt) in examples {
                let args = inp.iter().map(|v| v.to_string()).collect::<Vec<_>>().join(", ");
                script.push_str(&format!("assert solve({args}) == {tgt}, f'Expected {tgt}, got {{solve({args})}}'\n"));
            }
            if *arity == 1 {
                let max_x = examples.iter().map(|(v, _)| v[0]).max().unwrap_or(4);
                for nx in [max_x + 1, max_x + 2, max_x + 3] {
                    extrap_exprs.push(format!("solve({nx})"));
                }
            } else if *arity == 2 {
                let (mx, my) = examples.last().map(|(v, _)| (v[0], v[1])).unwrap_or((3, 4));
                extrap_exprs.push(format!("solve({}, {})", mx + 1, my + 1));
                extrap_exprs.push(format!("solve({}, {})", mx + 2, my + 2));
            }
        }
        TaskSpec::ListToList { examples } => {
            for (inp, tgt) in examples {
                script.push_str(&format!("assert solve({inp:?}) == {tgt:?}\n"));
            }
            extrap_exprs.push("solve([1, 2, 3, 4, 5])".to_string());
            extrap_exprs.push("solve([2, 3, 6, 7])".to_string());
        }
        TaskSpec::ListToScalar { examples } => {
            for (inp, tgt) in examples {
                script.push_str(&format!("assert solve({inp:?}) == {tgt}\n"));
            }
            extrap_exprs.push("solve([1, 2, 3, 4, 5])".to_string());
        }
    }
    script.push_str("print('PYTHON_VERIFY_OK')\n");
    for ex in &extrap_exprs {
        script.push_str(&format!("print('EXTRAP|{ex}|' + str({ex}))\n"));
    }

    let mut child = match Command::new("python")
        .args(["-I", "-S", "-c", &script])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
    {
        Ok(c) => c,
        Err(e) => return (false, format!("python exec error: {e}"), Vec::new()),
    };

    let deadline = Instant::now() + Duration::from_secs(4);
    loop {
        match child.try_wait() {
            Ok(Some(_)) => break,
            Ok(None) => {
                if Instant::now() > deadline {
                    let _ = child.kill();
                    return (false, "Python verification timeout".to_string(), Vec::new());
                }
                std::thread::sleep(Duration::from_millis(15));
            }
            Err(e) => return (false, e.to_string(), Vec::new()),
        }
    }
    let output = match child.wait_with_output() {
        Ok(o) => o,
        Err(e) => return (false, e.to_string(), Vec::new()),
    };
    let stdout = String::from_utf8_lossy(&output.stdout).to_string();
    let stderr = String::from_utf8_lossy(&output.stderr).to_string();
    let ok = output.status.success() && stdout.contains("PYTHON_VERIFY_OK");
    let mut extraps = Vec::new();
    for line in stdout.lines() {
        if let Some(rest) = line.strip_prefix("EXTRAP|") {
            if let Some((call, val)) = rest.split_once('|') {
                extraps.push((call.to_string(), val.to_string()));
            }
        }
    }
    (ok, if ok { stdout } else { format!("{stdout}\n{stderr}") }, extraps)
}

fn parse_int_list(s: &str) -> Result<Vec<i64>, String> {
    let inner = s.trim().trim_start_matches(&['[', '('][..]).trim_end_matches(&[']', ')'][..]).trim();
    if inner.is_empty() { return Ok(Vec::new()); }
    inner.split(',').map(|p| p.trim().parse::<i64>().map_err(|e| format!("Invalid int '{p}': {e}"))).collect()
}

/// Parse natural examples: `1->1, 2->5, 3->14, 4->30` | `(1,2)->5, (2,3)->13` | `[1,2,3]->[1,4,9]`
pub fn parse_io_spec(raw: &str) -> Result<TaskSpec, String> {
    let s = raw.trim().trim_start_matches("/invent-py").trim_start_matches("/invent_py").trim();
    let mut pairs: Vec<String> = Vec::new();
    let mut cur = String::new();
    let mut depth = 0i32;
    for ch in s.chars() {
        match ch {
            '[' | '(' => { depth += 1; cur.push(ch); }
            ']' | ')' => { depth -= 1; cur.push(ch); }
            ';' if depth == 0 => { if !cur.trim().is_empty() { pairs.push(std::mem::take(&mut cur)); } }
            ',' if depth == 0 => {
                if cur.contains("->") { pairs.push(std::mem::take(&mut cur)); } else { cur.push(ch); }
            }
            _ => cur.push(ch),
        }
    }
    if !cur.trim().is_empty() { pairs.push(cur); }
    if pairs.len() < 2 {
        return Err("Нужно минимум 2 примера вход->выход, например: 1->1, 2->5, 3->14, 4->30".to_string());
    }
    let first_lhs = pairs[0].split("->").next().unwrap_or("").trim();
    let first_rhs = pairs[0].split("->").nth(1).unwrap_or("").trim();
    let lhs_is_list = first_lhs.starts_with('[');
    let rhs_is_list = first_rhs.starts_with('[');

    if lhs_is_list && rhs_is_list {
        let mut ex = Vec::new();
        for p in &pairs {
            let (l, r) = p.split_once("->").ok_or_else(|| format!("Ожидалось 'вход->выход' в '{p}'"))?;
            ex.push((parse_int_list(l)?, parse_int_list(r)?));
        }
        Ok(TaskSpec::ListToList { examples: ex })
    } else if lhs_is_list {
        let mut ex = Vec::new();
        for p in &pairs {
            let (l, r) = p.split_once("->").ok_or_else(|| format!("Ожидалось 'вход->выход' в '{p}'"))?;
            let out: i64 = r.trim().parse().map_err(|e| format!("Invalid output '{r}': {e}"))?;
            ex.push((parse_int_list(l)?, out));
        }
        Ok(TaskSpec::ListToScalar { examples: ex })
    } else {
        let mut ex = Vec::new();
        let mut arity = 0usize;
        for p in &pairs {
            let (l, r) = p.split_once("->").ok_or_else(|| format!("Ожидалось 'вход->выход' в '{p}'"))?;
            let inp = parse_int_list(l)?;
            if arity == 0 { arity = inp.len(); }
            if inp.len() != arity || !(1..=2).contains(&arity) {
                return Err("Поддерживаются 1 или 2 скалярных аргумента: x->y или (x,y)->z".to_string());
            }
            let out: i64 = r.trim().parse().map_err(|e| format!("Invalid output '{r}': {e}"))?;
            ex.push((inp, out));
        }
        Ok(TaskSpec::Scalar { arity, examples: ex })
    }
}

#[derive(Default)]
pub struct PythonInventor {
    pub library: Vec<LearnedPrimitive>,
}

impl PythonInventor {
    pub fn invent(
        &mut self,
        spec: &TaskSpec,
        somatic: &mut SomaticAffectCore,
        brain: &Arc<Mutex<BrainBridge>>,
        max_generations: usize,
        seed: u64,
    ) -> CodeInventionReport {
        let t0 = Instant::now();
        let lib = self.library.clone();
        let mut total_evals = 0usize;
        let mut frustration_peaks = 0usize;
        let mut best_err = f64::INFINITY;
        let mut stale_gens = 0usize;

        match spec {
            TaskSpec::Scalar { arity, examples } => {
                let n_islands = 4usize;
                let pop_per_island = 180usize;
                let mut islands: Vec<Vec<(Expr, f64)>> = (0..n_islands)
                    .map(|isl| {
                        let mut rng = StdRng::seed_from_u64(seed ^ ((isl as u64 + 1) * 0x9e37_79b9));
                        (0..pop_per_island)
                            .map(|_| {
                                let e = random_expr(&mut rng, *arity, false, 3, lib.len(), true).simplify();
                                let err = eval_scalar_loss(&e, examples, &lib);
                                (e, err)
                            })
                            .collect()
                    })
                    .collect();
                total_evals += n_islands * pop_per_island;
                let mut best_expr = islands[0][0].0.clone();
                let mut gens_done = 0usize;

                for g in 0..max_generations {
                    gens_done = g + 1;
                    let mut improved = false;
                    for isl in &islands {
                        for (e, err) in isl {
                            let pen = *err + 0.0005 * (e.size() as f64);
                            let cur_pen = best_err + 0.0005 * (best_expr.size() as f64);
                            if *err < best_err || (*err == 0.0 && best_err == 0.0 && pen < cur_pen) {
                                if *err + 1e-6 < best_err { improved = true; }
                                best_err = *err;
                                best_expr = e.clone();
                            }
                        }
                    }
                    if best_err == 0.0 && g >= 12 && best_expr.size() <= 9 { break; }
                    if improved {
                        stale_gens = 0;
                        somatic.chem.dopamine = (somatic.chem.dopamine + 0.04).min(0.95);
                        somatic.chem.cortisol = (somatic.chem.cortisol - 0.03).max(0.08);
                    } else {
                        stale_gens += 1;
                    }
                    let mut boldness = (0.25 + somatic.chem.cortisol * 0.5).clamp(0.20, 0.90);
                    if stale_gens >= 8 {
                        frustration_peaks += 1;
                        somatic.chem.cortisol = (somatic.chem.cortisol + 0.08).min(0.85);
                        somatic.chem.noradrenaline = (somatic.chem.noradrenaline + 0.10).min(0.85);
                        boldness = 0.92;
                        stale_gens = 0;
                    }

                    let lib_ref = &lib;
                    let ex_ref = examples;
                    let ar = *arity;
                    let elitist = best_expr.clone();
                    islands.par_iter_mut().enumerate().for_each(|(isl_idx, pop)| {
                        let mut rng = StdRng::seed_from_u64(seed.wrapping_add((g as u64) * 1009 + (isl_idx as u64) * 97));
                        pop.sort_by(|a, b| (a.1 + 0.0005 * a.0.size() as f64).partial_cmp(&(b.1 + 0.0005 * b.0.size() as f64)).unwrap_or(std::cmp::Ordering::Equal));
                        let mut next_pop = Vec::with_capacity(pop_per_island);
                        for item in pop.iter().take(12) { next_pop.push(item.clone()); }
                        next_pop.push((elitist.clone(), eval_scalar_loss(&elitist, ex_ref, lib_ref)));
                        let n_fresh = if boldness > 0.8 { 55 } else { 25 };
                        for _ in 0..n_fresh {
                            let e = random_expr(&mut rng, ar, false, 3, lib_ref.len(), true).simplify();
                            let err = eval_scalar_loss(&e, ex_ref, lib_ref);
                            next_pop.push((e, err));
                        }
                        while next_pop.len() < pop_per_island {
                            let p1 = &pop[rng.gen_range(0..40).min(pop.len() - 1)].0;
                            let p2 = &pop[rng.gen_range(0..60).min(pop.len() - 1)].0;
                            let child = if rng.gen_bool(0.45) {
                                mutate_expr(&crossover_expr(p1, p2, &mut rng), &mut rng, ar, false, lib_ref.len(), boldness)
                            } else {
                                mutate_expr(p1, &mut rng, ar, false, lib_ref.len(), boldness)
                            }.simplify();
                            let err = if child.size() > 26 { 1e11 } else { eval_scalar_loss(&child, ex_ref, lib_ref) };
                            next_pop.push((child, err));
                        }
                        *pop = next_pop;
                    });
                    total_evals += n_islands * (pop_per_island - 12);
                }

                let simplified = best_expr.simplify();
                let mut used_ids = Vec::new();
                simplified.collect_libs(&mut used_ids);
                let mut code = String::new();
                let mut used_names = Vec::new();
                for id in &used_ids {
                    if let Some(prim) = self.library.get(*id) {
                        code.push_str(&prim.python_def);
                        code.push_str("\n\n");
                        used_names.push(prim.name.clone());
                    }
                }
                let var_names: &[&str] = if *arity == 1 { &["x"] } else { &["x", "y"] };
                let sig = if *arity == 1 { "def solve(x):" } else { "def solve(x, y):" };
                code.push_str(&format!("{sig}\n    return {}", simplified.to_python(var_names, &self.library)));

                let solved = best_err == 0.0;
                let (py_ok, py_out, extraps) = if solved {
                    verify_in_real_python(&code, spec)
                } else {
                    (false, "Exact solution not found within generation budget".into(), Vec::new())
                };
                let mut eureka = 0.0f32;
                if solved && py_ok {
                    eureka = somatic.apply_eureka(1.0);
                    if *arity == 1 && used_ids.is_empty() {
                        let fn_name = format!("helper_{}", self.library.len());
                        let helper_def = format!("def {fn_name}(x):\n    return {}", simplified.to_python(&["x"], &self.library));
                        self.library.push(LearnedPrimitive { name: fn_name, expr: simplified.clone(), python_def: helper_def });
                    }
                    if let Ok(mut b) = brain.lock() {
                        b.ingest(&format!("py_invention_{seed}"), &format!("Изобретенная Python-функция:\n{code}"));
                    }
                }
                CodeInventionReport {
                    solved: solved && py_ok, python_code: code, verified_by_python: py_ok, python_stdout: py_out,
                    generations: gens_done, candidates_evaluated: total_evals, elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
                    best_error: best_err, ast_size: simplified.size(), used_library_helpers: used_names,
                    frustration_peaks, eureka_dopamine_delta: eureka, extrapolations: extraps,
                }
            }
            TaskSpec::ListToList { examples } => {
                let mut rng = StdRng::seed_from_u64(seed ^ 0xA5A5_1234);
                let pop_size = 360usize;
                let make_lp = |r: &mut StdRng| -> ListProg {
                    match r.gen_range(0..4) {
                        0 => ListProg::Map(random_expr(r, 2, false, 3, lib.len(), true).simplify()),
                        1 => ListProg::PrefixScan([0, 1][r.gen_range(0..2)], random_expr(r, 2, false, 2, lib.len(), false).simplify()),
                        2 => ListProg::FilterGtZero(random_expr(r, 2, false, 2, 0, false).simplify(), random_expr(r, 2, false, 2, lib.len(), false).simplify()),
                        _ => ListProg::FilterEven(random_expr(r, 2, false, 1, 0, false).simplify(), random_expr(r, 2, false, 2, lib.len(), false).simplify()),
                    }
                };
                let mut pop: Vec<(ListProg, f64)> = (0..pop_size).map(|_| { let p = make_lp(&mut rng); let e = eval_list_loss(&p, examples, &lib); (p, e) }).collect();
                total_evals += pop_size;
                let mut best_prog = pop[0].0.clone();
                let mut gens_done = 0usize;
                for g in 0..max_generations {
                    gens_done = g + 1;
                    pop.sort_by(|a, b| (a.1 + 0.001 * a.0.size() as f64).partial_cmp(&(b.1 + 0.001 * b.0.size() as f64)).unwrap_or(std::cmp::Ordering::Equal));
                    if pop[0].1 < best_err || (pop[0].1 == 0.0 && pop[0].0.size() < best_prog.size()) {
                        best_err = pop[0].1; best_prog = pop[0].0.clone(); stale_gens = 0;
                    } else { stale_gens += 1; }
                    if best_err == 0.0 && g >= 4 { break; }
                    let boldness = if stale_gens >= 8 { frustration_peaks += 1; stale_gens = 0; 0.9 } else { 0.35 };
                    let mut next = Vec::with_capacity(pop_size);
                    for item in pop.iter().take(24) { next.push(item.clone()); }
                    for _ in 0..80 { let p = make_lp(&mut rng); let e = eval_list_loss(&p, examples, &lib); next.push((p, e)); }
                    while next.len() < pop_size {
                        let parent = &pop[rng.gen_range(0..40)].0;
                        let child = match parent {
                            ListProg::Map(e) => ListProg::Map(mutate_expr(e, &mut rng, 2, false, lib.len(), boldness).simplify()),
                            ListProg::PrefixScan(init, s) => ListProg::PrefixScan(*init, mutate_expr(s, &mut rng, 2, false, lib.len(), boldness).simplify()),
                            ListProg::FilterGtZero(pr, o) => ListProg::FilterGtZero(mutate_expr(pr, &mut rng, 2, false, 0, boldness).simplify(), mutate_expr(o, &mut rng, 2, false, lib.len(), boldness).simplify()),
                            ListProg::FilterEven(pr, o) => ListProg::FilterEven(mutate_expr(pr, &mut rng, 2, false, 0, boldness).simplify(), mutate_expr(o, &mut rng, 2, false, lib.len(), boldness).simplify()),
                        };
                        let err = eval_list_loss(&child, examples, &lib);
                        next.push((child, err));
                    }
                    pop = next;
                    total_evals += pop_size - 24;
                }
                let code = best_prog.to_python(&self.library);
                let solved = best_err == 0.0;
                let (py_ok, py_out, extraps) = if solved { verify_in_real_python(&code, spec) } else { (false, "No exact list transform found".into(), Vec::new()) };
                let eureka = if solved && py_ok {
                    if let Ok(mut b) = brain.lock() { b.ingest(&format!("py_list_inv_{seed}"), &format!("Изобретенная Python-функция:\n{code}")); }
                    somatic.apply_eureka(1.0)
                } else { 0.0 };
                CodeInventionReport {
                    solved: solved && py_ok, python_code: code, verified_by_python: py_ok, python_stdout: py_out,
                    generations: gens_done, candidates_evaluated: total_evals, elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
                    best_error: best_err, ast_size: best_prog.size(), used_library_helpers: Vec::new(),
                    frustration_peaks, eureka_dopamine_delta: eureka, extrapolations: extraps,
                }
            }
            TaskSpec::ListToScalar { examples } => {
                let mut rng = StdRng::seed_from_u64(seed ^ 0x5A5A_7777);
                let pop_size = 320usize;
                let mut pop: Vec<(Expr, f64)> = (0..pop_size).map(|_| { let e = random_expr(&mut rng, 2, false, 3, lib.len(), false).simplify(); let err = eval_list_to_scalar_loss(&e, examples, &lib); (e, err) }).collect();
                total_evals += pop_size;
                let mut best_e = pop[0].0.clone();
                let mut gens_done = 0usize;
                for g in 0..max_generations {
                    gens_done = g + 1;
                    pop.sort_by(|a, b| (a.1 + 0.001 * a.0.size() as f64).partial_cmp(&(b.1 + 0.001 * b.0.size() as f64)).unwrap_or(std::cmp::Ordering::Equal));
                    if pop[0].1 < best_err || (pop[0].1 == 0.0 && pop[0].0.size() < best_e.size()) { best_err = pop[0].1; best_e = pop[0].0.clone(); }
                    if best_err == 0.0 && g >= 4 { break; }
                    let mut next = Vec::with_capacity(pop_size);
                    for item in pop.iter().take(20) { next.push(item.clone()); }
                    while next.len() < pop_size {
                        let p = &pop[rng.gen_range(0..40)].0;
                        let c = mutate_expr(p, &mut rng, 2, false, lib.len(), 0.4).simplify();
                        let err = eval_list_to_scalar_loss(&c, examples, &lib);
                        next.push((c, err));
                    }
                    pop = next;
                    total_evals += pop_size - 20;
                }
                let se = best_e.simplify();
                let code = if se.uses_var(1) {
                    format!("def solve(arr):\n    return sum({} for i, x in enumerate(arr))", se.to_python(&["x", "i"], &self.library))
                } else {
                    format!("def solve(arr):\n    return sum({} for x in arr)", se.to_python(&["x", "i"], &self.library))
                };
                let solved = best_err == 0.0;
                let (py_ok, py_out, extraps) = if solved { verify_in_real_python(&code, spec) } else { (false, "No exact fold found".into(), Vec::new()) };
                let eureka = if solved && py_ok { somatic.apply_eureka(1.0) } else { 0.0 };
                CodeInventionReport {
                    solved: solved && py_ok, python_code: code, verified_by_python: py_ok, python_stdout: py_out,
                    generations: gens_done, candidates_evaluated: total_evals, elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
                    best_error: best_err, ast_size: se.size(), used_library_helpers: Vec::new(),
                    frustration_peaks, eureka_dopamine_delta: eureka, extrapolations: extraps,
                }
            }
        }
    }
}