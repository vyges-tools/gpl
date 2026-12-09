// SPDX-License-Identifier: Apache-2.0
//! The initial placement's linear solver (`solver.cpp`): a row-major sparse matrix of `float`s
//! built from triplets, then per axis a conjugate-gradient solve in `double` with the Jacobi
//! (diagonal) preconditioner — each operation in the order the reference's linear-algebra library
//! performs it, so every intermediate value is the same.
//!
//! The order is the library's (Eigen 3.4.0), for its SSE2 build (packets of 4 floats or 2
//! doubles, no fused multiply-add: the reference builds with `-ffp-contract=off`):
//! - [`Csr::from_triplets`]: duplicates summed in triplet order (a column-major pass), each row's
//!   entries then in column order;
//! - [`sum`] / [`sum_f64`] (`redux` over a dense vector): two packet accumulators over pairs of
//!   packets, a leftover packet, the packet reduced, then the scalar tail in order; fewer elements
//!   than one packet, a plain left-to-right sum;
//! - [`solve_axis`]: the per-axis solve, a thin sequence of the stages below in the reference's
//!   order — [`residual_of_guess`], [`shifted_columns`], [`jacobi`], [`conjugate_gradient`].

/// A row-major compressed sparse matrix.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Csr {
    pub n: usize,
    /// Row starts (n + 1), column indices and values.
    pub starts: Vec<usize>,
    pub cols: Vec<usize>,
    pub vals: Vec<f32>,
}

impl Csr {
    /// `setFromTriplets` (sum of duplicates): the triplets go into a column-major matrix in their
    /// order, duplicates in a column summed into the first one (in that order), then a transposed
    /// copy sorts each row by column.
    pub fn from_triplets(n: usize, triplets: &[(usize, usize, f32)]) -> Csr {
        // Column-major pass: per column, the entries in triplet order, duplicates collapsed.
        let mut by_col: Vec<Vec<(usize, f32)>> = vec![Vec::new(); n];
        let mut slot: Vec<Option<usize>> = vec![None; n];
        let mut seen_cols: Vec<Vec<usize>> = vec![Vec::new(); n];
        for &(r, c, v) in triplets {
            by_col[c].push((r, v));
        }
        let mut collapsed: Vec<Vec<(usize, f32)>> = vec![Vec::new(); n];
        for (c, entries) in by_col.iter().enumerate() {
            for &(r, v) in entries {
                match slot[r] {
                    Some(k) => collapsed[c][k].1 += v,
                    None => {
                        slot[r] = Some(collapsed[c].len());
                        collapsed[c].push((r, v));
                        seen_cols[c].push(r);
                    }
                }
            }
            for &r in &seen_cols[c] {
                slot[r] = None;
            }
        }
        // Transposed copy: rows in column order.
        let mut rows: Vec<Vec<(usize, f32)>> = vec![Vec::new(); n];
        for (c, entries) in collapsed.iter().enumerate() {
            for &(r, v) in entries {
                rows[r].push((c, v));
            }
        }
        let mut m = Csr { n, starts: vec![0], ..Csr::default() };
        for row in rows {
            for (c, v) in row {
                m.cols.push(c);
                m.vals.push(v);
            }
            m.starts.push(m.cols.len());
        }
        m
    }
}

/// `redux(sum)` over `f(i)`, `i < n`, for floats in the library's vectorized order (packets of
/// 4, data aligned so the packets start at 0; a packet reduced as `(a0 + a2) + (a1 + a3)`).
pub fn sum(n: usize, f: impl Fn(usize) -> f32) -> f32 {
    const P: usize = 4;
    let packet = |at: usize| [f(at), f(at + 1), f(at + 2), f(at + 3)];
    let add = |a: [f32; 4], b: [f32; 4]| [a[0] + b[0], a[1] + b[1], a[2] + b[2], a[3] + b[3]];
    let aligned_size2 = (n / (2 * P)) * (2 * P);
    let aligned_size = (n / P) * P;
    if aligned_size == 0 {
        if n == 0 {
            return 0.0;
        }
        let mut res = f(0);
        for i in 1..n {
            res += f(i);
        }
        return res;
    }
    let mut p0 = packet(0);
    if aligned_size > P {
        let mut p1 = packet(P);
        let mut i = 2 * P;
        while i < aligned_size2 {
            p0 = add(p0, packet(i));
            p1 = add(p1, packet(i + P));
            i += 2 * P;
        }
        p0 = add(p0, p1);
        if aligned_size > aligned_size2 {
            p0 = add(p0, packet(aligned_size2));
        }
    }
    let mut res = (p0[0] + p0[2]) + (p0[1] + p0[3]);
    for i in aligned_size..n {
        res += f(i);
    }
    res
}

/// `redux(sum)` over `f(i)`, `i < n`, for doubles: the same traversal with packets of 2, a packet
/// reduced as `a0 + a1`.
pub fn sum_f64(n: usize, f: impl Fn(usize) -> f64) -> f64 {
    const P: usize = 2;
    let packet = |at: usize| [f(at), f(at + 1)];
    let add = |a: [f64; 2], b: [f64; 2]| [a[0] + b[0], a[1] + b[1]];
    let aligned_size2 = (n / (2 * P)) * (2 * P);
    let aligned_size = (n / P) * P;
    if aligned_size == 0 {
        if n == 0 {
            return 0.0;
        }
        let mut res = f(0);
        for i in 1..n {
            res += f(i);
        }
        return res;
    }
    let mut p0 = packet(0);
    if aligned_size > P {
        let mut p1 = packet(P);
        let mut i = 2 * P;
        while i < aligned_size2 {
            p0 = add(p0, packet(i));
            p1 = add(p1, packet(i + P));
            i += 2 * P;
        }
        p0 = add(p0, p1);
        if aligned_size > aligned_size2 {
            p0 = add(p0, packet(aligned_size2));
        }
    }
    let mut res = p0[0] + p0[1];
    for i in aligned_size..n {
        res += f(i);
    }
    res
}

fn squared_norm(a: &[f32]) -> f32 {
    sum(a.len(), |i| a[i] * a[i])
}

fn dot64(a: &[f64], b: &[f64]) -> f64 {
    sum_f64(a.len(), |i| a[i] * b[i])
}

fn squared_norm64(a: &[f64]) -> f64 {
    sum_f64(a.len(), |i| a[i] * a[i])
}

/// What one axis solve returned: the solver's iterations, the reported (scaled) error and whether
/// the solver called it a success (`info()`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Solve {
    pub iterations: usize,
    pub error: f32,
    pub converged: bool,
}

/// A column-major matrix in `double`: per column, its (row, value) entries by row.
type Columns = Vec<Vec<(usize, f64)>>;

/// The per-axis solve of `cpuSparseSolve` at the b6cfa691 pin (OpenROAD #12397): the float system
/// is solved in double for a CORRECTION from the current positions, not for the positions.
/// - A right-hand side whose float `squaredNorm()` is 0 (no pin or locked cell holds a position in
///   this axis) skips the solve: positions kept, error 0.
/// - The residual of the current positions is 0: nothing to do, error 0.
/// - Else conjugate gradient on the matrix plus 1e-6 on its diagonal, from 0, at most `max_iters`
///   iterations, tolerance float epsilon; the positions become `float(x + dx)`, and the error is
///   the solver's relative error rescaled from the residual to the right-hand side
///   (`error × |residual| / |b|`).
pub fn solve_axis(mat: &Csr, b: &[f32], x: &mut [f32], max_iters: usize) -> Solve {
    if squared_norm(b) == 0.0 {
        return Solve { iterations: 0, error: 0.0, converged: true };
    }
    let bd: Vec<f64> = b.iter().map(|&v| f64::from(v)).collect();
    let xd: Vec<f64> = x.iter().map(|&v| f64::from(v)).collect();
    let rhs = residual_of_guess(mat, &bd, &xd);
    if squared_norm64(&rhs) == 0.0 {
        return Solve { iterations: 0, error: 0.0, converged: true };
    }
    let cols = shifted_columns(mat);
    let invdiag = jacobi(&cols);
    let tol = f64::from(f32::EPSILON);
    let (dx, iterations, cg_error) = conjugate_gradient(&cols, &rhs, &invdiag, max_iters, tol);
    for (k, v) in x.iter_mut().enumerate() {
        *v = (xd[k] + dx[k]) as f32;
    }
    let error = cg_error * (squared_norm64(&rhs).sqrt() / squared_norm64(&bd).sqrt());
    Solve { iterations, error: error as f32, converged: cg_error <= tol }
}

/// `b − a·x` for the double copy of the matrix, which the library stores column-major: the
/// expression is evaluated as `r = b` then `r −= a·x`, the product walked column by column with
/// `−x[j]` scaled in first. Each row therefore starts from `b[i]` and adds `a[i][j] · (−x[j])` in
/// column order — not `b[i]` minus the row's dot product.
pub fn residual_of_guess(mat: &Csr, b: &[f64], x: &[f64]) -> Vec<f64> {
    let mut r = b.to_vec();
    for (i, ri) in r.iter_mut().enumerate() {
        for k in mat.starts[i]..mat.starts[i + 1] {
            *ri += f64::from(mat.vals[k]) * -x[mat.cols[k]];
        }
    }
    r
}

/// The double matrix plus `1e-6 × I`, column-major (per column, rows ascending). An entry off the
/// diagonal is summed with 0; a column with no diagonal entry gains one of exactly 1e-6.
pub fn shifted_columns(mat: &Csr) -> Columns {
    let mut cols: Columns = vec![Vec::new(); mat.n];
    for i in 0..mat.n {
        for k in mat.starts[i]..mat.starts[i + 1] {
            cols[mat.cols[k]].push((i, f64::from(mat.vals[k])));
        }
    }
    let shift = 1e-6 * 1.0f64;
    for (j, col) in cols.iter_mut().enumerate() {
        let mut out = Vec::with_capacity(col.len() + 1);
        let mut placed = false;
        for &(i, v) in col.iter() {
            if !placed && i > j {
                out.push((j, 0.0 + shift));
                placed = true;
            }
            if i == j {
                out.push((i, v + shift));
                placed = true;
            } else {
                out.push((i, v + 0.0));
            }
        }
        if !placed {
            out.push((j, 0.0 + shift));
        }
        *col = out;
    }
    cols
}

/// `DiagonalPreconditioner`: per column the inverse of its nonzero diagonal entry, else 1.
pub fn jacobi(cols: &Columns) -> Vec<f64> {
    cols.iter()
        .enumerate()
        .map(|(j, col)| match col.iter().find(|&&(i, _)| i == j) {
            Some(&(_, v)) if v != 0.0 => 1.0 / v,
            _ => 1.0,
        })
        .collect()
}

/// The product the solver uses: for `Lower|Upper` on a column-major matrix it multiplies by the
/// TRANSPOSE, read row-major — row `i` is column `i`, each a dot product from 0 in row order.
fn transposed_product(cols: &Columns, p: &[f64]) -> Vec<f64> {
    cols.iter()
        .map(|col| {
            let mut tmp = 0.0f64;
            for &(i, v) in col {
                tmp += v * p[i];
            }
            tmp
        })
        .collect()
}

/// The library's `conjugate_gradient(mat, rhs, x, precond, iters, tol_error)` as `solve()` runs
/// it: from `x = 0`; the stop test is `|r|² < max(tol² |rhs|², DBL_MIN)`, checked after each
/// update (and once before the loop); the error is `sqrt(|r|² / |rhs|²)`. Returns `(x, iterations,
/// error)`.
pub fn conjugate_gradient(cols: &Columns, rhs: &[f64], invdiag: &[f64], max_iters: usize, tol: f64) -> (Vec<f64>, usize, f64) {
    let n = rhs.len();
    let mut x = vec![0.0f64; n];
    // rhs − A·0, evaluated as rhs then minus the product
    let mut residual: Vec<f64> = (0..n).map(|i| rhs[i] - 0.0).collect();
    let rhs_norm2 = squared_norm64(rhs);
    if rhs_norm2 == 0.0 {
        return (x, 0, 0.0);
    }
    let threshold = (tol * tol * rhs_norm2).max(f64::MIN_POSITIVE);
    let mut residual_norm2 = squared_norm64(&residual);
    if residual_norm2 < threshold {
        return (x, 0, (residual_norm2 / rhs_norm2).sqrt());
    }
    let mut p: Vec<f64> = (0..n).map(|k| invdiag[k] * residual[k]).collect();
    let mut abs_new = dot64(&residual, &p);
    let mut i = 0;
    while i < max_iters {
        let tmp = transposed_product(cols, &p);
        let alpha = abs_new / dot64(&p, &tmp);
        for k in 0..n {
            x[k] += alpha * p[k];
        }
        for k in 0..n {
            residual[k] -= alpha * tmp[k];
        }
        residual_norm2 = squared_norm64(&residual);
        if residual_norm2 < threshold {
            break;
        }
        let z: Vec<f64> = (0..n).map(|k| invdiag[k] * residual[k]).collect();
        let abs_old = abs_new;
        abs_new = dot64(&residual, &z);
        let beta = abs_new / abs_old;
        for k in 0..n {
            p[k] = z[k] + beta * p[k];
        }
        i += 1;
    }
    (x, i, (residual_norm2 / rhs_norm2).sqrt())
}

#[cfg(test)]
mod tests {
    use super::*;

    // Rule (redux, SSE2): two packet accumulators, (a0 + a2) + (a1 + a3), then the tail; under 4
    // elements a left-to-right sum. Large-and-small values show the order.
    #[test]
    fn sums_follow_the_packet_order() {
        let v = [1e8f32, 1.0, -1e8, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0];
        let p0 = [1e8f32 + 1.0, 1.0 + 1.0, -1e8f32 + 1.0, 1.0 + 1.0];
        let expect = (p0[0] + p0[2]) + (p0[1] + p0[3]) + 1.0 + 1.0 + 1.0;
        assert_eq!(sum(v.len(), |i| v[i]), expect);
        assert_eq!(sum(3, |i| v[i]), (1e8f32 + 1.0) + -1e8);
    }

    // Rule (redux of doubles, SSE2): packets of 2 — accumulators over [0,1] and [2,3], then
    // a leftover packet, a0 + a1, then the tail.
    #[test]
    fn double_sums_follow_the_two_lane_order() {
        let big = 1e17f64;
        let v = [big, 1.0, -big, 1.0, 1.0, 1.0, 1.0];
        // computed step by step as the library does
        let mut q0 = [v[0], v[1]];
        let q1 = [v[2], v[3]];
        q0 = [q0[0] + q1[0], q0[1] + q1[1]];
        q0 = [q0[0] + v[4], q0[1] + v[5]];
        let want = q0[0] + q0[1] + v[6];
        assert_eq!(sum_f64(v.len(), |i| v[i]), want);
        // a left-to-right sum differs here (big + 1 loses the 1)
        assert_ne!(want, v.iter().sum::<f64>());
        assert_eq!(sum_f64(1, |i| v[i]), big);
    }

    // Rule (setFromTriplets): duplicates sum in triplet order; rows sorted by column.
    #[test]
    fn triplets_collapse_in_order() {
        let m = Csr::from_triplets(2, &[(1, 1, 1e8), (0, 1, 2.0), (1, 1, 1.0), (1, 0, 3.0), (1, 1, -1e8)]);
        assert_eq!(m.starts, [0, 1, 3]);
        assert_eq!(m.cols, [1, 0, 1]);
        assert_eq!(m.vals, [2.0, 3.0, (1e8f32 + 1.0) - 1e8]);
    }

    // A small symmetric system converges to its solution, whatever the start.
    #[test]
    fn solves_a_small_system() {
        let m = Csr::from_triplets(2, &[(0, 0, 4.0), (0, 1, 1.0), (1, 0, 1.0), (1, 1, 3.0)]);
        let mut x = vec![10.0f32, -3.0];
        let s = solve_axis(&m, &[1.0, 2.0], &mut x, 100);
        assert!(s.converged, "{s:?}");
        assert!((x[0] - 1.0 / 11.0).abs() < 1e-5 && (x[1] - 7.0 / 11.0).abs() < 1e-5, "{x:?}");
    }

    /// Upstream rule (`cpuSparseSolve`): a zero right-hand side skips the solve and keeps the
    /// current positions, error 0 (the bare solver would zero them).
    #[test]
    fn a_zero_right_hand_side_keeps_the_positions() {
        let m = Csr::from_triplets(2, &[(0, 0, 4.0), (0, 1, 1.0), (1, 0, 1.0), (1, 1, 3.0)]);
        let mut x = vec![5.0f32, 7.0];
        let s = solve_axis(&m, &[0.0, 0.0], &mut x, 100);
        assert_eq!(x, [5.0, 7.0]);
        assert_eq!((s.error, s.converged, s.iterations), (0.0, true, 0));
    }

    /// Upstream rule (#12397): the solve is for a correction from the current positions; when
    /// they already satisfy the system exactly (`b − a·x` all 0), nothing moves and the error is
    /// 0 — the old BiCGSTAB still iterated from the guess.
    #[test]
    fn positions_that_already_solve_the_system_stay() {
        let m = Csr::from_triplets(2, &[(0, 0, 2.0), (1, 1, 4.0)]);
        let mut x = vec![3.0f32, 0.5];
        let s = solve_axis(&m, &[6.0, 2.0], &mut x, 100);
        assert_eq!(x, [3.0, 0.5]);
        assert_eq!((s.error, s.iterations), (0.0, 0));
    }

    /// Upstream rule (#12397): 1e-6 is added on the diagonal before the solve, so a row with no
    /// entry (an instance no net reaches) is no longer singular: its correction is r / 1e-6.
    #[test]
    fn the_diagonal_shift_covers_an_empty_row() {
        let m = Csr::from_triplets(3, &[(0, 0, 2.0), (2, 2, 1.0)]);
        let cols = shifted_columns(&m);
        assert_eq!(cols[1], vec![(1, 1e-6)]);
        assert_eq!(cols[0], vec![(0, 2.0 + 1e-6)]);
        assert_eq!(jacobi(&cols), vec![1.0 / (2.0 + 1e-6), 1.0 / 1e-6, 1.0 / (1.0 + 1e-6)]);
    }

    /// Library rule (`r = b; r −= a·x` on a column-major matrix): each row starts from b and adds
    /// `a·(−x)` term by term, which rounds differently from `b − (a·x)`. The expected value is the
    /// reference library's on this system (−2³¹; `b − (a·x)` gives −2³¹ + 1).
    #[test]
    fn the_guess_residual_accumulates_from_b() {
        let m = Csr::from_triplets(2, &[(0, 0, 1.0), (0, 1, 1.0), (1, 1, 1.0)]);
        let x = [f64::from(1e16f32), f64::from(-1e16f32 + 2147483648.0)];
        let r = residual_of_guess(&m, &[1.0, 0.0], &x);
        assert_eq!(r[0].to_bits(), 0xc1e0000000000000);
        assert_eq!(r[0], -2147483648.0);
    }

    /// Library rule (`Lower|Upper` on a column-major matrix): the product is by the transpose.
    /// An unsymmetric matrix shows it.
    #[test]
    fn the_solver_multiplies_by_the_transpose() {
        let m = Csr::from_triplets(2, &[(0, 0, 1.0), (0, 1, 5.0), (1, 1, 1.0)]);
        let cols = shifted_columns(&m);
        let t = transposed_product(&cols, &[1.0, 1.0]);
        // column 0 = [1+1e-6, 0]; column 1 = [5, 1+1e-6]
        assert_eq!(t, vec![1.0 + 1e-6, 5.0 + (1.0 + 1e-6)]);
    }

    /// The deterministic B2B-like systems of the internal oracle (Eigen 3.4.0 running the
    /// reference's per-axis solve, `cg_oracle.cpp`): movable pairs, fixed pins, start points.
    fn oracle_case(seed: u64, n: usize, m: usize, nf: usize, empty: bool, wide: bool) -> (Csr, Vec<f32>, Vec<f32>) {
        let mut st = seed;
        let mut nxt = || {
            st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (st >> 33) as u32
        };
        let ne = if empty { n - 1 } else { n };
        let mut x = vec![0.0f32; n];
        let mut b = vec![0.0f32; n];
        let mut t = Vec::new();
        for v in x.iter_mut() {
            *v = (nxt() % 100000) as f32;
            if wide {
                *v = *v / 7.0 * (1u32 << (nxt() % 16)) as f32;
            }
        }
        for _ in 0..m {
            let i = nxt() as usize % ne;
            let j = nxt() as usize % ne;
            let w = (nxt() % 1000 + 1) as f32 / 7.0;
            if i == j {
                continue;
            }
            t.extend([(i, i, w), (j, j, w), (i, j, -w), (j, i, -w)]);
        }
        for _ in 0..nf {
            let i = nxt() as usize % ne;
            let w = (nxt() % 1000 + 1) as f32 / 3.0;
            let pos = (nxt() % 100000) as f32;
            t.push((i, i, w));
            b[i] += w * pos;
        }
        (Csr::from_triplets(n, &t), b, x)
    }

    fn fnv(v: &[f32]) -> u64 {
        let mut h: u64 = 1469598103934665603;
        for f in v {
            for c in f.to_le_bytes() {
                h ^= u64::from(c);
                h = h.wrapping_mul(1099511628211);
            }
        }
        h
    }

    /// Upstream rule (#12397, `solveAxis` on Eigen 3.4.0 SSE2): the whole per-axis solve —
    /// residual of the guess, diagonal shift, Jacobi CG on the transpose, `float(x + dx)` and the
    /// rescaled error — bit for bit against the reference library on systems of 1..1000 rows
    /// (packet tails, an empty row, an iteration cap). Expected values are the oracle's output.
    #[test]
    fn the_axis_solve_matches_the_reference_library_bit_for_bit() {
        // (seed, n, pairs, fixed, empty row, max iterations, iterations, error bits, success, fnv);
        // from seed 11 the start points span 16 binary orders of magnitude
        type Case = (u64, usize, usize, usize, bool, usize, usize, u32, bool, u64);
        let cases: [Case; 13] = [
            (1, 1, 0, 1, false, 100, 0, 0x00000000, true, 0x787214a2619a7ef2),
            (2, 2, 1, 1, false, 100, 0, 0x00000000, true, 0x08a2e4cefb5dd739),
            (3, 3, 3, 1, false, 100, 2, 0x26614537, true, 0x6574cba38f31f3c6),
            (4, 5, 6, 2, false, 100, 4, 0x24aa2275, true, 0xf4d894b7aef86ba0),
            (5, 7, 10, 3, false, 100, 4, 0x253330a5, true, 0x635579d98449e0e6),
            (6, 33, 80, 5, false, 100, 20, 0x34122844, true, 0x373c59c5b10fcc44),
            (7, 200, 600, 20, false, 100, 24, 0x3480ca5a, true, 0x2bba5f520494a0b2),
            (8, 64, 150, 4, true, 100, 27, 0x3503370e, true, 0x698099b2c416a76e),
            (9, 200, 600, 20, false, 3, 3, 0x3e58337b, false, 0xf19b119e2d75c154),
            (10, 1000, 4000, 40, false, 100, 23, 0x3517c767, true, 0xc168d0177fa2c680),
            (11, 50, 200, 10, false, 100, 18, 0x3b2b864c, true, 0x0944490c028152a8),
            (12, 300, 900, 30, false, 100, 25, 0x3a74e0c9, true, 0xfd8c4c4a2dcb1bc3),
            (13, 1000, 4000, 40, false, 100, 23, 0x3b1acd00, true, 0xe01b579a17e32dbd),
        ];
        let mut bad = Vec::new();
        for (seed, n, m, nf, empty, maxit, iters, err, ok, h) in cases {
            let (mat, b, mut x) = oracle_case(seed, n, m, nf, empty, seed >= 11);
            let s = solve_axis(&mat, &b, &mut x, maxit);
            let got = (s.iterations, s.error.to_bits(), s.converged, fnv(&x));
            if got != (iters, err, ok, h) {
                bad.push(format!("seed {seed}: got {got:x?}, reference {:x?}", (iters, err, ok, h)));
            }
        }
        assert!(bad.is_empty(), "{bad:#?}");
    }
}
