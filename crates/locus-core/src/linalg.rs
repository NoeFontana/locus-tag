//! Fixed-size stack linear algebra helpers built on [`helicoid_linalg`].
//!
//! Keeps `locus-core` free of `nalgebra` while preserving zero hot-loop heap
//! allocations and checked singularity / finiteness handling.

use helicoid_linalg::{Mat2, Mat3, Matrix, Vec2, Vec3, Vector, chol, chol_solve};

/// 6×6 `f64` matrix (tangent-space normal equations and covariances).
pub(crate) type Mat6 = Matrix<f64, 6, 6>;

/// 6-element `f64` vector (SE(3) tangent vectors and gradients).
pub(crate) type Vec6 = Vector<f64, 6>;

/// Zero-initialized `R × C` matrix.
#[inline]
pub(crate) fn zeros_mat<const R: usize, const C: usize>() -> Matrix<f64, R, C> {
    Matrix::from_cols([Vector([0.0; R]); C])
}

/// Zero-initialized `N`-vector.
#[inline]
pub(crate) fn zeros_vec<const N: usize>() -> Vector<f64, N> {
    Vector([0.0; N])
}

/// Construct a [`Vec2`].
#[inline]
pub(crate) fn vec2(x: f64, y: f64) -> Vec2<f64> {
    Vector([x, y])
}

/// Construct a [`Vec3`].
#[inline]
pub(crate) fn vec3(x: f64, y: f64, z: f64) -> Vec3<f64> {
    Vector([x, y, z])
}

/// Construct a [`Mat2`] from row-major entries `(a00, a01, a10, a11)`.
#[inline]
pub(crate) fn mat2(a00: f64, a01: f64, a10: f64, a11: f64) -> Mat2<f64> {
    Matrix::from_cols([Vector([a00, a10]), Vector([a01, a11])])
}

/// Construct a [`Mat3`] from row-major entries.
#[inline]
#[expect(clippy::too_many_arguments, reason = "explicit 3x3 matrix literal")]
pub(crate) fn mat3(
    a00: f64,
    a01: f64,
    a02: f64,
    a10: f64,
    a11: f64,
    a12: f64,
    a20: f64,
    a21: f64,
    a22: f64,
) -> Mat3<f64> {
    Matrix::from_cols([
        Vector([a00, a10, a20]),
        Vector([a01, a11, a21]),
        Vector([a02, a12, a22]),
    ])
}

/// Construct a [`Mat3`] from a column-major 9-element slice.
#[inline]
pub(crate) fn mat3_from_col_slice(s: &[f64; 9]) -> Mat3<f64> {
    Matrix::from_cols([
        Vector([s[0], s[1], s[2]]),
        Vector([s[3], s[4], s[5]]),
        Vector([s[6], s[7], s[8]]),
    ])
}

/// Construct a [`Mat3`] from a 3×3 row-major array or column-major `[[f64; 3]; 3]`.
#[inline]
pub(crate) fn mat3_to_cols(m: &Mat3<f64>) -> [[f64; 3]; 3] {
    core::array::from_fn(|c| m.col(c).0)
}

/// Construct a [`Mat3`] from column-major `[[f64; 3]; 3]`.
#[inline]
pub(crate) fn mat3_from_cols(cols: [[f64; 3]; 3]) -> Mat3<f64> {
    Matrix::from_cols(cols.map(Vector))
}

/// Convert a [`Mat6`] into column-major `[[f64; 6]; 6]` (matching nalgebra `From`).
#[inline]
pub(crate) fn mat6_to_cols(m: &Mat6) -> [[f64; 6]; 6] {
    core::array::from_fn(|c| m.col(c).0)
}

/// Construct a [`Mat6`] filled with a constant value `val`.
#[inline]
pub(crate) fn mat6_filled(val: f64) -> Mat6 {
    Matrix::from_cols([Vector([val; 6]); 6])
}

/// Trace of a 3×3 matrix.
#[inline]
pub(crate) fn mat3_trace(m: &Mat3<f64>) -> f64 {
    m.get(0, 0) + m.get(1, 1) + m.get(2, 2)
}

/// Outer product `u * vᵀ` for 3-vectors.
#[inline]
pub(crate) fn outer3(u: Vec3<f64>, v: Vec3<f64>) -> Mat3<f64> {
    Matrix::from_cols([u.scale(v.0[0]), u.scale(v.0[1]), u.scale(v.0[2])])
}

/// True iff every entry of `v` is finite.
#[inline]
pub(crate) fn vec_all_finite<const N: usize>(v: &Vector<f64, N>) -> bool {
    v.0.iter().all(|x| x.is_finite())
}

/// True iff every entry of `m` is finite.
#[inline]
pub(crate) fn mat_all_finite<const R: usize, const C: usize>(m: &Matrix<f64, R, C>) -> bool {
    for c in 0..C {
        for r in 0..R {
            if !m.get(r, c).is_finite() {
                return false;
            }
        }
    }
    true
}

/// Exact inverse of a 2×2 matrix via adjugate / determinant, or `None` if singular.
#[inline]
pub(crate) fn try_inverse_2x2(m: &Mat2<f64>) -> Option<Mat2<f64>> {
    let (adj, det) = m.inverse_adj();
    if !det.is_finite() || det.abs() <= 1e-18 {
        return None;
    }
    let inv = adj.scale(1.0 / det);
    mat_all_finite(&inv).then_some(inv)
}

/// Exact inverse of a 3×3 matrix via adjugate / determinant, or `None` if singular.
#[cfg(test)]
#[inline]
pub(crate) fn try_inverse_3x3(m: &Mat3<f64>) -> Option<Mat3<f64>> {
    let (adj, det) = m.inverse_adj();
    if !det.is_finite() || det.abs() <= 1e-18 {
        return None;
    }
    let inv = adj.scale(1.0 / det);
    mat_all_finite(&inv).then_some(inv)
}

/// Solve an SPD `N × N` system `a x = b` via Cholesky, returning `None` if not PD or non-finite.
#[inline]
pub(crate) fn chol_solve_checked<const N: usize>(
    a: &Matrix<f64, N, N>,
    b: Vector<f64, N>,
) -> Option<Vector<f64, N>> {
    let (l, ok) = chol(a);
    if !ok {
        return None;
    }
    let x = chol_solve(&l, b);
    vec_all_finite(&x).then_some(x)
}

/// Invert an SPD `N × N` matrix via Cholesky, returning `None` if not PD or non-finite.
#[inline]
pub(crate) fn chol_inverse<const N: usize>(a: &Matrix<f64, N, N>) -> Option<Matrix<f64, N, N>> {
    let (l, ok) = chol(a);
    if !ok {
        return None;
    }
    let cols = core::array::from_fn(|c| {
        let mut e = [0.0_f64; N];
        e[c] = 1.0;
        chol_solve(&l, Vector(e))
    });
    let inv = Matrix::from_cols(cols);
    mat_all_finite(&inv).then_some(inv)
}

/// Stack-allocated 8×8 Gaussian elimination with partial pivoting.
///
/// Returns `None` if a pivot falls at or below `1e-15` or any result is non-finite.
pub(crate) fn lu_solve_8x8(matrix: &[[f64; 8]; 8], rhs_in: &[f64; 8]) -> Option<[f64; 8]> {
    let mut mat = *matrix;
    let mut rhs = *rhs_in;

    for k in 0..8 {
        let mut pivot_row = k;
        let mut pivot_abs = mat[k][k].abs();
        for (r, row) in mat.iter().enumerate().skip(k + 1) {
            let val = row[k].abs();
            if val > pivot_abs {
                pivot_abs = val;
                pivot_row = r;
            }
        }
        if !pivot_abs.is_finite() || pivot_abs <= 1e-15 {
            return None;
        }
        if pivot_row != k {
            mat.swap(k, pivot_row);
            rhs.swap(k, pivot_row);
        }
        let inv_piv = 1.0 / mat[k][k];
        let pivot_vals = mat[k];
        for r in (k + 1)..8 {
            let factor = mat[r][k] * inv_piv;
            mat[r][k] = 0.0;
            for (entry, &piv_entry) in mat[r].iter_mut().zip(pivot_vals.iter()).skip(k + 1) {
                *entry -= factor * piv_entry;
            }
            rhs[r] -= factor * rhs[k];
        }
    }

    let mut sol = [0.0_f64; 8];
    for r in (0..8).rev() {
        let mut sum = rhs[r];
        for c in (r + 1)..8 {
            sum -= mat[r][c] * sol[c];
        }
        let val = sum / mat[r][r];
        if !val.is_finite() {
            return None;
        }
        sol[r] = val;
    }
    Some(sol)
}

/// Normalize a 2-vector; returns `v` unchanged if norm is zero.
#[inline]
pub(crate) fn normalize2(v: Vec2<f64>) -> Vec2<f64> {
    let n = v.norm();
    if n > 0.0 { v.scale(1.0 / n) } else { v }
}

/// Normalize a 3-vector; returns `v` unchanged if norm is zero.
#[inline]
pub(crate) fn normalize3(v: Vec3<f64>) -> Vec3<f64> {
    let n = v.norm();
    if n > 0.0 { v.scale(1.0 / n) } else { v }
}

/// Geodesic angle (radians) between two unit quaternions `q1` and `q2`.
#[cfg(test)]
#[inline]
pub(crate) fn quat_angle_to(q1: &helicoid::Quat<f64>, q2: &helicoid::Quat<f64>) -> f64 {
    let dot = (q1.w * q2.w + q1.x * q2.x + q1.y * q2.y + q1.z * q2.z).abs();
    let w = dot.min(1.0);
    let cross_x = q1.w * q2.x - q1.x * q2.w - q1.y * q2.z + q1.z * q2.y;
    let cross_y = q1.w * q2.y + q1.x * q2.z - q1.y * q2.w - q1.z * q2.x;
    let cross_z = q1.w * q2.z - q1.x * q2.y + q1.y * q2.x - q1.z * q2.w;
    let sin_half = (cross_x * cross_x + cross_y * cross_y + cross_z * cross_z).sqrt();
    2.0 * sin_half.atan2(w)
}

/// Rotation matrix from Euler angles (intrinsic X-Y-Z / extrinsic Z-Y-X: `Rz * Ry * Rx`).
#[cfg(test)]
#[inline]
pub(crate) fn rotation_from_euler_xyz(roll: f64, pitch: f64, yaw: f64) -> Mat3<f64> {
    let (sr, cr) = roll.sin_cos();
    let (sp, cp) = pitch.sin_cos();
    let (sy, cy) = yaw.sin_cos();
    let rx = mat3(1.0, 0.0, 0.0, 0.0, cr, -sr, 0.0, sr, cr);
    let ry = mat3(cp, 0.0, sp, 0.0, 1.0, 0.0, -sp, 0.0, cp);
    let rz = mat3(cy, -sy, 0.0, sy, cy, 0.0, 0.0, 0.0, 1.0);
    rz * ry * rx
}

/// Rotation matrix from a rotation vector (axis * angle) via `SO3::exp`.
#[cfg(test)]
#[inline]
pub(crate) fn rotation_from_scaled_axis(rotvec: Vec3<f64>) -> Mat3<f64> {
    use helicoid::{LieGroup, SO3, SO3Tangent};
    SO3::exp(&SO3Tangent { phi: rotvec }).to_matrix()
}

/// Rotation matrix from an axis (normalized internally) and angle in radians.
#[cfg(test)]
#[inline]
pub(crate) fn rotation_from_axis_angle(axis: Vec3<f64>, angle: f64) -> Mat3<f64> {
    rotation_from_scaled_axis(normalize3(axis).scale(angle))
}
