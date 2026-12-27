//! Contains an implementation of the Golub-Welsch algorithm for the computation of nodes and weights of Gaussian quadrature.

use crate::{Node, Weight, math::sqrt};

use alloc::{boxed::Box, vec, vec::Vec};
use core::num::NonZeroUsize;

/// Maximum number of implicit QL iterations allowed per eigenvalue.
const MAX_QL_ITERATIONS: usize = 50;

/// Applies the Golub-Welsch algorithm to determine nodes and weights of Gaussian quadrature rules.
///
/// Given how to construct the diagonal and off-diagonal elements of the symmetric tridiagonal
/// Jacobi matrix, this function computes the nodes and weights by solving the eigenvalue problem
/// with an O(n^2) implicit QL tridiagonal eigensolver (tracking only the first row of the
/// orthogonal eigenvector matrix).
/// See Golub & Welsch (1969), *Calculation of Gauss Quadrature Rules*, and
/// Gil, Segura, Temme - *Numerical Methods for Special Functions*.
///
/// The functions that compute the elements are given the index of the element along the diagonal.
/// The `diag` function is given the index in the range `0..degree`, while the `off_diag` function
/// is given the index in the range `0..degree - 1`.
///
/// The elements of the first row of the resulting eigenvector matrix are squared and multiplied by `scale_factor`.
///
/// The node-weight pairs are sorted by the node.
pub fn golub_welsch<D, O>(
    degree: NonZeroUsize,
    diag: D,
    off_diag: O,
    scale_factor: f64,
) -> Box<[(Node, Weight)]>
where
    D: Fn(usize) -> f64,
    O: Fn(usize) -> f64,
{
    let n = degree.get();
    if n == 1 {
        return Box::from([(diag(0), scale_factor)]);
    }

    let mut d: Vec<f64> = (0..n).map(diag).collect();
    let mut e: Vec<f64> = (0..n - 1)
        .map(off_diag)
        .chain(core::iter::once(0.0))
        .collect();
    // First row of the orthogonal eigenvector matrix Q, initialized to e_0^T.
    let mut z: Vec<f64> = vec![0.0; n];
    z[0] = 1.0;

    implicit_ql_first_row(&mut d, &mut e, &mut z);

    let mut node_weight_pairs: Box<[(Node, Weight)]> = d
        .into_iter()
        .zip(z.into_iter().map(|zi| zi * zi * scale_factor))
        .collect();

    node_weight_pairs.sort_unstable_by(|(node1, _), (node2, _)| node1.total_cmp(node2));

    node_weight_pairs
}

/// Solves the symmetric tridiagonal eigenvalue problem `T = Q diag(d) Q^T` in place
/// using the implicit QL algorithm with Wilkinson shifts (EISPACK `imtql2`,
/// <https://netlib.org/eispack/imtql2.f>), updating only the first row `z` of `Q`.
fn implicit_ql_first_row(d: &mut [f64], e: &mut [f64], z: &mut [f64]) {
    let n = d.len();
    assert_eq!(e.len(), n);
    assert_eq!(z.len(), n);

    for l in 0..n {
        let mut iter = 0usize;
        loop {
            // Find the smallest m >= l where the off-diagonal e[m] is negligible.
            let mut m = l;
            while m < n - 1 {
                let dd = d[m].abs() + d[m + 1].abs();
                if dd + e[m].abs() == dd {
                    break;
                }
                m += 1;
            }
            if m == l || iter >= MAX_QL_ITERATIONS {
                break;
            }
            iter += 1;

            // Form the Wilkinson shift from the leading 2x2 subblock.
            let mut g = (d[l + 1] - d[l]) / (2.0 * e[l]);
            let r = hypot_one(g);
            g = d[m] - d[l] + e[l] / (g + r.copysign(g));

            let mut s = 1.0;
            let mut c = 1.0;
            let mut p = 0.0;
            let mut underflow = false;

            // Chase the bulge from bottom (m - 1) up to top (l) using Givens rotations.
            for i in (l..m).rev() {
                let f = s * e[i];
                let b = c * e[i];
                if f.abs() >= g.abs() {
                    if f == 0.0 {
                        // Recover from underflow: remaining rotation is the identity.
                        e[i + 1] = 0.0;
                        d[i + 1] -= p;
                        e[m] = 0.0;
                        underflow = true;
                        break;
                    }
                    c = g / f;
                    let r = sqrt(c * c + 1.0);
                    e[i + 1] = f * r;
                    s = 1.0 / r;
                    c *= s;
                } else {
                    s = f / g;
                    let r = sqrt(s * s + 1.0);
                    e[i + 1] = g * r;
                    c = 1.0 / r;
                    s *= c;
                }

                g = d[i + 1] - p;
                let r = (d[i] - g) * s + 2.0 * c * b;
                p = s * r;
                d[i + 1] = g + p;
                g = c * r - b;

                // Accumulate the Givens rotation into the first row of Q.
                let zi1 = z[i + 1];
                z[i + 1] = s * z[i] + c * zi1;
                z[i] = c * z[i] - s * zi1;
            }

            if !underflow {
                d[l] -= p;
                e[l] = g;
                e[m] = 0.0;
            }
        }
    }
}

/// Computes `sqrt(g^2 + 1)` without intermediate overflow.
#[inline]
fn hypot_one(g: f64) -> f64 {
    let a = g.abs();
    if a >= 1.0 {
        if a.is_infinite() {
            f64::INFINITY
        } else {
            let inv = 1.0 / a;
            a * sqrt(1.0 + inv * inv)
        }
    } else {
        sqrt(1.0 + a * a)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math::{gamma, pow};
    use approx::assert_abs_diff_eq;
    use core::f64::consts::PI;

    fn non_zero(n: usize) -> NonZeroUsize {
        NonZeroUsize::new(n).expect("degree must be non-zero")
    }

    /// Evaluates the orthonormal polynomial basis `P_0(x), ..., P_{n-1}(x)` and
    /// characteristic residual `P_n(x)` directly from the symmetric tridiagonal
    /// Jacobi matrix `(diag, off_diag)`.
    ///
    /// For any exact eigenpair `(x_i, v_i)` of the tridiagonal matrix with unit
    /// eigenvector `v_i`, the first component satisfies `v_{i,0}^2 = 1 / sum_{k=0}^{n-1} P_k(x_i)^2`
    /// (Christoffel-Darboux / three-term recurrence identity), and the tridiagonal
    /// eigenvector residual `||T v - x v||_2` vanishes.
    fn verify_tridiagonal_eigenstructure<D, O>(
        n: usize,
        diag: D,
        off_diag: O,
        scale_factor: f64,
        pairs: &[(Node, Weight)],
        node_tol: f64,
        weight_tol: f64,
    ) where
        D: Fn(usize) -> f64,
        O: Fn(usize) -> f64,
    {
        assert_eq!(pairs.len(), n);
        assert!(pairs.is_sorted_by(|(a, _), (b, _)| a.total_cmp(b).is_le()));

        let a: Vec<f64> = (0..n).map(diag).collect();
        let b: Vec<f64> = (0..n.saturating_sub(1)).map(off_diag).collect();

        // Trace invariance: sum of eigenvalues == trace(T).
        let trace: f64 = a.iter().sum();
        let eig_sum: f64 = pairs.iter().map(|(x, _)| *x).sum();
        let trace_scale = a.iter().map(|v| v.abs()).sum::<f64>().max(1.0);
        assert!(
            (eig_sum - trace).abs() <= node_tol * trace_scale,
            "n={n}: trace mismatch sum={eig_sum} trace={trace}"
        );

        // Frobenius norm invariance: sum x_i^2 == sum a_i^2 + 2 sum b_i^2.
        let frob_sq: f64 =
            a.iter().map(|v| v * v).sum::<f64>() + 2.0 * b.iter().map(|v| v * v).sum::<f64>();
        let eig_sq_sum: f64 = pairs.iter().map(|(x, _)| x * x).sum();
        assert!(
            (eig_sq_sum - frob_sq).abs() <= node_tol * frob_sq.max(1.0),
            "n={n}: Frobenius norm mismatch sum={eig_sq_sum} frob_sq={frob_sq}"
        );

        // Total weight invariance: sum w_i == scale_factor (since ||row 0 of Q||_2^2 == 1).
        let weight_sum: f64 = pairs.iter().map(|(_, w)| *w).sum();
        assert!(
            (weight_sum - scale_factor).abs() <= weight_tol * scale_factor.abs().max(1.0),
            "n={n}: weight sum mismatch sum={weight_sum} scale={scale_factor}"
        );

        // Verify individual eigenvalues and weights via three-term recurrence when well-conditioned.
        if n <= 64 {
            for (idx, &(x, w)) in pairs.iter().enumerate() {
                assert!(w >= 0.0, "n={n}[{idx}]: negative weight {w}");
                let mut p_prev = 0.0;
                let mut p_curr = 1.0;
                let mut norm_sq = 1.0;
                for k in 0..n - 1 {
                    let bk = b[k];
                    let b_prev = if k == 0 { 0.0 } else { b[k - 1] };
                    let p_next = ((x - a[k]) * p_curr - b_prev * p_prev) / bk;
                    norm_sq += p_next * p_next;
                    p_prev = p_curr;
                    p_curr = p_next;
                }
                assert!(norm_sq.is_finite());
                let expected_w = scale_factor / norm_sq;
                let denom = expected_w.abs().max(scale_factor.abs() * 1e-12).max(1e-300);
                assert!(
                    (w - expected_w).abs() <= weight_tol * denom,
                    "n={n}[{idx}] (x={x}): weight mismatch got={w} expected={expected_w}"
                );
            }
        }
    }

    #[test]
    fn hermite_eigenstructure_and_symmetry() {
        let scale = sqrt(PI);
        for &n in &[
            1usize, 2, 3, 4, 5, 10, 15, 16, 31, 32, 64, 100, 128, 250, 500,
        ] {
            let diag = |_: usize| 0.0;
            let off = |idx: usize| sqrt((1.0 + idx as f64) * 0.5);
            let pairs = golub_welsch(non_zero(n), diag, off, scale);
            verify_tridiagonal_eigenstructure(n, diag, off, scale, &pairs, 1e-12, 1e-11);

            // Hermite nodes and weights must be symmetric: x_{n-1-i} == -x_i, w_{n-1-i} == w_i.
            for i in 0..n / 2 {
                let (xl, wl) = pairs[i];
                let (xr, wr) = pairs[n - 1 - i];
                assert_abs_diff_eq!(xl, -xr, epsilon = 1e-12);
                assert_abs_diff_eq!(wl, wr, epsilon = 1e-12);
            }
            if n % 2 == 1 {
                assert_abs_diff_eq!(pairs[n / 2].0, 0.0, epsilon = 1e-13);
            }
        }
    }

    #[test]
    fn laguerre_eigenstructure_across_degrees_and_alpha() {
        for &n in &[1usize, 2, 3, 4, 5, 10, 15, 32, 50, 100, 200] {
            for &alpha in &[-0.9_f64, -0.5, 0.0, 0.5, 1.5, 5.0] {
                let diag = |idx: usize| alpha + 1.0 + 2.0 * (idx as f64);
                let off = |idx: usize| {
                    let p1 = 1.0 + (idx as f64);
                    sqrt(p1 * (p1 + alpha))
                };
                let scale = gamma(alpha + 1.0);
                let pairs = golub_welsch(non_zero(n), diag, off, scale);
                verify_tridiagonal_eigenstructure(n, diag, off, scale, &pairs, 1e-11, 1e-10);

                // All Laguerre nodes must be strictly positive.
                assert!(pairs.iter().all(|(x, _)| *x > 0.0));
            }
        }
    }

    #[test]
    fn jacobi_eigenstructure_across_degrees_and_params() {
        for &n in &[2usize, 3, 4, 5, 10, 15, 32, 50, 100, 200] {
            for &(alpha, beta) in &[
                (-0.9_f64, -0.5_f64),
                (-0.5, 0.5),
                (0.0, 1.0),
                (1.0, 0.0),
                (0.25, -0.25),
                (42.0, 23.0),
            ] {
                let diag = |idx: usize| {
                    if idx == 0 {
                        (beta - alpha) / (2.0 + beta + alpha)
                    } else {
                        let denom_sum = 2.0 * (idx as f64) + alpha + beta;
                        (beta * beta - alpha * alpha) / (denom_sum * (denom_sum + 2.0))
                    }
                };
                let off = |idx: usize| {
                    let idx_p1 = (idx as f64) + 1.0;
                    let denom_sum = 2.0 * idx_p1 + alpha + beta;
                    2.0 / denom_sum
                        * sqrt(
                            idx_p1 * (idx_p1 + alpha) * (idx_p1 + beta) * (idx_p1 + alpha + beta)
                                / ((denom_sum + 1.0) * (denom_sum - 1.0)),
                        )
                };
                let scale = pow(2.0, alpha + beta + 1.0) * gamma(alpha + 1.0) * gamma(beta + 1.0)
                    / gamma(alpha + beta + 1.0)
                    / (alpha + beta + 1.0);
                let pairs = golub_welsch(non_zero(n), diag, off, scale);
                verify_tridiagonal_eigenstructure(n, diag, off, scale, &pairs, 1e-11, 1e-10);

                // All Jacobi nodes must lie strictly inside (-1, 1).
                assert!(pairs.iter().all(|(x, _)| *x > -1.0 && *x < 1.0));
            }
        }
    }

    #[test]
    fn edge_cases_diagonal_split_and_non_finite() {
        // Purely diagonal matrix: off-diagonal identically zero.
        let pairs = golub_welsch(non_zero(4), |i| (4 - i) as f64, |_| 0.0, 3.0);
        assert_eq!(pairs.len(), 4);
        assert_abs_diff_eq!(pairs[0].0, 1.0);
        assert_abs_diff_eq!(pairs[1].0, 2.0);
        assert_abs_diff_eq!(pairs[2].0, 3.0);
        assert_abs_diff_eq!(pairs[3].0, 4.0);
        // Only the component belonging to row 0 (eigenvalue 4.0) has non-zero weight.
        assert_abs_diff_eq!(pairs[3].1, 3.0);
        assert_abs_diff_eq!(pairs[0].1 + pairs[1].1 + pairs[2].1, 0.0);

        // Non-finite input must terminate without panicking or looping forever.
        let pairs_nan = golub_welsch(non_zero(4), |_| f64::NAN, |_| 1.0, 1.0);
        assert_eq!(pairs_nan.len(), 4);
        assert!(pairs_nan.iter().all(|(x, _)| x.is_nan()));
    }

    #[test]
    fn hypot_one_and_underflow_recovery() {
        assert_eq!(hypot_one(f64::INFINITY), f64::INFINITY);
        assert_eq!(hypot_one(f64::NEG_INFINITY), f64::INFINITY);
        assert_abs_diff_eq!(hypot_one(0.0), 1.0);
        assert_abs_diff_eq!(hypot_one(3.0 / 4.0), 5.0 / 4.0, epsilon = 1e-15);
        assert_abs_diff_eq!(hypot_one(1e200), 1e200, epsilon = 1e185);

        // Subnormal off-diagonal elements trigger the underflow recovery path (f == 0.0, g == 0.0).
        let mut d = [0.0, 0.0, 1e-308];
        let mut e = [1e-320, 1e-320, 0.0];
        let mut z = [1.0, 0.0, 0.0];
        implicit_ql_first_row(&mut d, &mut e, &mut z);
        assert!(d.iter().all(|x| x.is_finite()));
        let norm_sq: f64 = z.iter().map(|v| v * v).sum();
        assert_abs_diff_eq!(norm_sq, 1.0, epsilon = 1e-12);
    }
}
