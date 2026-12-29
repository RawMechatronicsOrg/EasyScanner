//! Small matrices of a fixed size, by rows, and one solver for a size known
//! only at run time.

pub type M<const R: usize, const C: usize> = [[f64; C]; R];

pub fn eye<const N: usize>() -> M<N, N> {
    let mut m = [[0.0; N]; N];
    for (i, row) in m.iter_mut().enumerate() {
        row[i] = 1.0;
    }
    m
}

pub fn diag<const N: usize>(d: [f64; N]) -> M<N, N> {
    let mut m = [[0.0; N]; N];
    for (i, row) in m.iter_mut().enumerate() {
        row[i] = d[i];
    }
    m
}

#[inline]
pub fn mul<const A: usize, const B: usize, const C: usize>(a: &M<A, B>, b: &M<B, C>) -> M<A, C> {
    let mut m = [[0.0; C]; A];
    for (row, ar) in m.iter_mut().zip(a) {
        for (x, br) in ar.iter().zip(b) {
            for (c, y) in row.iter_mut().zip(br) {
                *c += x * y;
            }
        }
    }
    m
}

#[inline]
pub fn vec_mul<const R: usize, const C: usize>(a: &M<R, C>, v: &[f64; C]) -> [f64; R] {
    let mut o = [0.0; R];
    for (x, row) in o.iter_mut().zip(a) {
        *x = row.iter().zip(v).map(|(a, b)| a * b).sum();
    }
    o
}

#[inline]
pub fn tr<const R: usize, const C: usize>(a: &M<R, C>) -> M<C, R> {
    let mut m = [[0.0; R]; C];
    for (i, row) in a.iter().enumerate() {
        for (j, x) in row.iter().enumerate() {
            m[j][i] = *x;
        }
    }
    m
}

#[inline]
pub fn add<const R: usize, const C: usize>(a: &M<R, C>, b: &M<R, C>) -> M<R, C> {
    let mut m = *a;
    for (r, s) in m.iter_mut().zip(b) {
        for (x, y) in r.iter_mut().zip(s) {
            *x += y;
        }
    }
    m
}

#[inline]
pub fn scaled<const R: usize, const C: usize>(a: &M<R, C>, s: f64) -> M<R, C> {
    a.map(|r| r.map(|x| x * s))
}

#[inline]
pub fn sub<const R: usize, const C: usize>(a: &M<R, C>, b: &M<R, C>) -> M<R, C> {
    add(a, &scaled(b, -1.0))
}

/// `a b aᵀ`
#[inline]
pub fn around<const R: usize, const C: usize>(a: &M<R, C>, b: &M<C, C>) -> M<R, R> {
    mul(&mul(a, b), &tr(a))
}

/// The part of `a` from (`r`, `c`) on.
pub fn part<const R: usize, const C: usize, const A: usize, const B: usize>(a: &M<A, B>, r: usize, c: usize) -> M<R, C> {
    std::array::from_fn(|i| std::array::from_fn(|j| a[r + i][c + j]))
}

pub fn put<const R: usize, const C: usize, const A: usize, const B: usize>(a: &mut M<A, B>, r: usize, c: usize, m: &M<R, C>) {
    for (i, row) in m.iter().enumerate() {
        a[r + i][c..c + C].copy_from_slice(row);
    }
}

/// `X` of `a X = b`, `None` where `a` has no inverse.
pub fn solve<const N: usize, const C: usize>(a: &M<N, N>, b: &M<N, C>) -> Option<M<N, C>> {
    let (mut a, mut b) = (*a, *b);
    for i in 0..N {
        let p = (i..N).max_by(|&x, &y| a[x][i].abs().total_cmp(&a[y][i].abs()))?;
        if !(a[p][i].abs() > 0.0 && a[p][i].is_finite()) {
            return None;
        }
        a.swap(i, p);
        b.swap(i, p);
        let (ai, bi) = (a[i], b[i]);
        for k in i + 1..N {
            let f = a[k][i] / ai[i];
            if f != 0.0 {
                for j in i..N {
                    a[k][j] -= f * ai[j];
                }
                for j in 0..C {
                    b[k][j] -= f * bi[j];
                }
            }
        }
    }
    for i in (0..N).rev() {
        for j in 0..C {
            let mut x = b[i][j];
            for k in i + 1..N {
                x -= a[i][k] * b[k][j];
            }
            b[i][j] = x / a[i][i];
        }
    }
    Some(b)
}

/// The inverse; of a matrix without one, zeros: it then tells nothing.
pub fn inv<const N: usize>(a: &M<N, N>) -> M<N, N> {
    solve(a, &eye()).unwrap_or([[0.0; N]; N])
}

pub fn solve_vec<const N: usize>(a: &M<N, N>, b: &[f64; N]) -> Option<[f64; N]> {
    let x = solve(a, &b.map(|v| [v]))?;
    Some(x.map(|r| r[0]))
}

/// The eigenvalues of a symmetric 2 x 2, the least first, and their unit vectors.
#[inline]
pub fn eigen2(m: &M<2, 2>) -> ([f64; 2], [[f64; 2]; 2]) {
    let (a, b, c) = (m[0][0], 0.5 * (m[0][1] + m[1][0]), m[1][1]);
    let (mid, half) = (0.5 * (a + c), (0.25 * (a - c) * (a - c) + b * b).sqrt());
    let (lo, hi) = (mid - half, mid + half);
    // the longer of the two ways to write the greater one's vector
    let (p, q) = ([hi - c, b], [b, hi - a]);
    let (np, nq) = (p[0].hypot(p[1]), q[0].hypot(q[1]));
    let v = if np.max(nq) < 1e-300 {
        [1.0, 0.0]
    } else if np >= nq {
        [p[0] / np, p[1] / np]
    } else {
        [q[0] / nq, q[1] / nq]
    };
    ([lo, hi], [[-v[1], v[0]], v])
}

/// The eigenvalues of a symmetric 3 x 3, the least first.
pub fn eigen3(m: &M<3, 3>) -> [f64; 3] {
    let p1 = m[0][1] * m[0][1] + m[0][2] * m[0][2] + m[1][2] * m[1][2];
    let q = (m[0][0] + m[1][1] + m[2][2]) / 3.0;
    let p2 = (m[0][0] - q).powi(2) + (m[1][1] - q).powi(2) + (m[2][2] - q).powi(2) + 2.0 * p1;
    let p = (p2 / 6.0).sqrt();
    if p <= 1e-15 * q.abs() {
        return [q; 3];
    }
    let b: M<3, 3> = std::array::from_fn(|i| std::array::from_fn(|j| (m[i][j] - if i == j { q } else { 0.0 }) / p));
    let det = b[0][0] * (b[1][1] * b[2][2] - b[1][2] * b[2][1]) - b[0][1] * (b[1][0] * b[2][2] - b[1][2] * b[2][0]) + b[0][2] * (b[1][0] * b[2][1] - b[1][1] * b[2][0]);
    let phi = (0.5 * det).clamp(-1.0, 1.0).acos() / 3.0;
    let hi = q + 2.0 * p * phi.cos();
    let lo = q + 2.0 * p * (phi + 2.0 * std::f64::consts::PI / 3.0).cos();
    [lo, 3.0 * q - hi - lo, hi]
}

/// `x` of `a x = b`, `a` symmetric and positive, n x n by rows (its lower half is read); false where it is not.
pub fn cholesky_solve(a: &mut [f64], b: &mut [f64]) -> bool {
    let n = b.len();
    for i in 0..n {
        for j in 0..=i {
            let (head, tail) = a.split_at(i * n);
            let (ri, rj) = (&tail[..n], if j < i { &head[j * n..j * n + n] } else { &tail[..n] });
            let s = ri[j] - ri[..j].iter().zip(&rj[..j]).map(|(x, y)| x * y).sum::<f64>();
            a[i * n + j] = if i == j {
                if !(s > 0.0 && s.is_finite()) {
                    return false;
                }
                s.sqrt()
            } else {
                s / a[j * n + j]
            };
        }
    }
    for i in 0..n {
        let s: f64 = (0..i).map(|k| a[i * n + k] * b[k]).sum();
        b[i] = (b[i] - s) / a[i * n + i];
    }
    for i in (0..n).rev() {
        let s: f64 = (i + 1..n).map(|k| a[k * n + i] * b[k]).sum();
        b[i] = (b[i] - s) / a[i * n + i];
    }
    true
}

/// The `p`-th percentile (0..100) of `v`, between two of them as numpy counts it; NaN of none.
pub fn percentile(v: &mut [f64], p: f64) -> f64 {
    if v.is_empty() {
        return f64::NAN;
    }
    v.sort_unstable_by(f64::total_cmp);
    let at = p / 100.0 * (v.len() - 1) as f64;
    let i = at as usize;
    let next = v[(i + 1).min(v.len() - 1)];
    v[i] + (next - v[i]) * (at - i as f64)
}

pub fn median(v: &mut [f64]) -> f64 {
    percentile(v, 50.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn inverses_eigenvalues_and_the_long_solver_agree_with_what_they_undo() {
        let a = [[4.0, 1.0, -0.5], [1.0, 3.0, 0.2], [-0.5, 0.2, 2.0]];
        let e = mul(&a, &inv(&a));
        assert!(sub(&e, &eye()).iter().flatten().all(|x| x.abs() < 1e-12));
        let l = eigen3(&a);
        assert!(l[0] < l[1] && l[1] < l[2] && (l.iter().sum::<f64>() - 9.0).abs() < 1e-12);
        for x in l {
            let m = sub(&a, &diag([x; 3]));
            let det = m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1]) - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0]) + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]);
            assert!(det.abs() < 1e-9);
        }
        for m in [[[2.0, 0.7], [0.7, 1.0]], [[1.0, 0.0], [0.0, 5.0]], [[5.0, 0.0], [0.0, 1.0]], [[3.0, 0.0], [0.0, 3.0]]] {
            let (l, v) = eigen2(&m);
            for (x, v) in l.iter().zip(&v) {
                let w = vec_mul(&m, v);
                assert!((w[0] - x * v[0]).abs() < 1e-12 && (w[1] - x * v[1]).abs() < 1e-12 && l[0] <= l[1]);
            }
        }
        let (mut flat, mut b) = (a.as_flattened().to_vec(), vec![1.0, -2.0, 0.5]);
        assert!(cholesky_solve(&mut flat, &mut b));
        let x = solve_vec(&a, &[1.0, -2.0, 0.5]).unwrap();
        assert!(b.iter().zip(&x).all(|(p, q)| (p - q).abs() < 1e-12));
        assert!(!cholesky_solve(&mut [1.0, 2.0, 2.0, 1.0], &mut [1.0, 1.0]));
        assert_eq!(percentile(&mut [3.0, 1.0, 2.0, 4.0], 50.0), 2.5);
    }
}
