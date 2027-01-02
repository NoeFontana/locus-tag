//! 3D Pose Estimation (PnP) for fiducial markers.
//!
//! IPPE-Square seed → Levenberg-Marquardt refinement. The LM cost surface
//! (weighted Mahalanobis or unweighted Huber) is selected automatically by
//! per-corner covariance availability; see `estimate_tag_pose_with_diagnostics`.

#![allow(clippy::many_single_char_names, clippy::similar_names)]
use crate::batch::{DetectionBatch, Point2f, Pose6D};
use crate::image::ImageView;

use crate::linalg::{
    Mat6, Vec6, chol_solve_checked, mat_all_finite, mat2, mat3, mat3_from_cols, mat3_to_cols,
    normalize2, normalize3, try_inverse_2x2, vec2, vec3, zeros_mat, zeros_vec,
};
use helicoid::{Chart, Decoupled, Jac, LieGroup, Quat, SE3, SEn3Jac, SO3, Twist};
use helicoid_linalg::{
    Mat2, Mat3, Matrix, Point, StridedMut, Vec3, Vector, nearest_rotation as polar_nearest_rotation,
};

/// Lens distortion coefficients stored alongside the intrinsic parameters.
///
/// Variants correspond to the two supported distortion models plus the ideal
/// pinhole (no distortion) case.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum DistortionCoeffs {
    /// No distortion — ideal pinhole / pre-rectified image.
    None,
    /// Brown-Conrady polynomial radial + tangential distortion (OpenCV convention).
    ///
    /// Coefficient order: `k1, k2, p1, p2, k3`.
    #[cfg(feature = "non_rectified")]
    BrownConrady {
        /// Radial coefficient k1.
        k1: f64,
        /// Radial coefficient k2.
        k2: f64,
        /// Tangential coefficient p1.
        p1: f64,
        /// Tangential coefficient p2.
        p2: f64,
        /// Radial coefficient k3.
        k3: f64,
    },
    /// Kannala-Brandt equidistant fisheye model.
    ///
    /// Coefficient order: `k1, k2, k3, k4`.
    #[cfg(feature = "non_rectified")]
    KannalaBrandt {
        /// Fisheye coefficient k1.
        k1: f64,
        /// Fisheye coefficient k2.
        k2: f64,
        /// Fisheye coefficient k3.
        k3: f64,
        /// Fisheye coefficient k4.
        k4: f64,
    },
}

impl DistortionCoeffs {
    /// Returns `true` for any non-pinhole distortion model.
    #[must_use]
    #[inline]
    pub const fn is_distorted(&self) -> bool {
        !matches!(self, Self::None)
    }
}

/// Camera intrinsics parameters with optional lens distortion.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct CameraIntrinsics {
    /// Focal length in x (pixels).
    pub fx: f64,
    /// Focal length in y (pixels).
    pub fy: f64,
    /// Principal point x (pixels).
    pub cx: f64,
    /// Principal point y (pixels).
    pub cy: f64,
    /// Lens distortion model and coefficients. Defaults to [`DistortionCoeffs::None`].
    pub distortion: DistortionCoeffs,
}

impl CameraIntrinsics {
    /// Create new intrinsics with no distortion (ideal pinhole).
    ///
    /// Existing call sites remain unchanged.
    #[must_use]
    pub fn new(fx: f64, fy: f64, cx: f64, cy: f64) -> Self {
        Self {
            fx,
            fy,
            cx,
            cy,
            distortion: DistortionCoeffs::None,
        }
    }

    /// Create new intrinsics with Brown-Conrady distortion.
    #[cfg(feature = "non_rectified")]
    #[must_use]
    #[expect(
        clippy::too_many_arguments,
        reason = "constructor mirrors the OpenCV Brown-Conrady intrinsic + distortion coefficient list; a struct would just be unpacked at each call site"
    )]
    pub fn with_brown_conrady(
        fx: f64,
        fy: f64,
        cx: f64,
        cy: f64,
        k1: f64,
        k2: f64,
        p1: f64,
        p2: f64,
        k3: f64,
    ) -> Self {
        Self {
            fx,
            fy,
            cx,
            cy,
            distortion: DistortionCoeffs::BrownConrady { k1, k2, p1, p2, k3 },
        }
    }

    /// Create new intrinsics with Kannala-Brandt fisheye distortion.
    #[cfg(feature = "non_rectified")]
    #[must_use]
    #[expect(
        clippy::too_many_arguments,
        reason = "constructor mirrors the OpenCV Kannala-Brandt intrinsic + fisheye coefficient list; a struct would just be unpacked at each call site"
    )]
    pub fn with_kannala_brandt(
        fx: f64,
        fy: f64,
        cx: f64,
        cy: f64,
        k1: f64,
        k2: f64,
        k3: f64,
        k4: f64,
    ) -> Self {
        Self {
            fx,
            fy,
            cx,
            cy,
            distortion: DistortionCoeffs::KannalaBrandt { k1, k2, k3, k4 },
        }
    }

    /// Convert to a 3x3 matrix.
    #[must_use]
    pub fn as_matrix(&self) -> Mat3<f64> {
        mat3(self.fx, 0.0, self.cx, 0.0, self.fy, self.cy, 0.0, 0.0, 1.0)
    }

    /// Get inverse matrix.
    #[must_use]
    pub fn inv_matrix(&self) -> Mat3<f64> {
        mat3(
            1.0 / self.fx,
            0.0,
            -self.cx / self.fx,
            0.0,
            1.0 / self.fy,
            -self.cy / self.fy,
            0.0,
            0.0,
            1.0,
        )
    }

    /// [`Self::undistort_pixel`], but `None` unless the inverse is trustworthy — i.e.
    /// re-distorting lands back on the input within
    /// [`crate::camera::MAX_UNDISTORT_RESIDUAL`].
    ///
    /// Use this, not `undistort_pixel`, whenever the result becomes **geometry** (a
    /// homography, an IPPE seed, a DLT row). The models' inverse cannot fail by signature, so
    /// for a radius outside the model's invertible domain it returns a point that is not a
    /// preimage of its argument, and the caller cannot tell. Identity — and so always
    /// `Some` — for [`DistortionCoeffs::None`].
    #[must_use]
    pub fn undistort_pixel_checked(&self, px: f64, py: f64) -> Option<[f64; 2]> {
        match self.distortion {
            DistortionCoeffs::None => Some([px, py]),
            #[cfg(feature = "non_rectified")]
            DistortionCoeffs::BrownConrady { k1, k2, p1, p2, k3 } => {
                let m = crate::camera::BrownConradyModel { k1, k2, p1, p2, k3 };
                self.undistort_pixel_with(&m, px, py)
            },
            #[cfg(feature = "non_rectified")]
            DistortionCoeffs::KannalaBrandt { k1, k2, k3, k4 } => {
                let m = crate::camera::KannalaBrandtModel { k1, k2, k3, k4 };
                self.undistort_pixel_with(&m, px, py)
            },
        }
    }

    /// Shared body of [`Self::undistort_pixel_checked`]: normalize, invert with the
    /// round-trip check, scale back to pixels.
    #[cfg(feature = "non_rectified")]
    #[inline]
    fn undistort_pixel_with<C: crate::camera::CameraModel>(
        &self,
        model: &C,
        px: f64,
        py: f64,
    ) -> Option<[f64; 2]> {
        let xn = (px - self.cx) / self.fx;
        let yn = (py - self.cy) / self.fy;
        let [xu, yu] = model.undistort_checked(xn, yn)?;
        Some([xu * self.fx + self.cx, yu * self.fy + self.cy])
    }

    /// Map a pixel coordinate `(px, py)` in the distorted image to an ideal
    /// (undistorted) pixel coordinate.
    ///
    /// Returns its best effort even where the model is not invertible; prefer
    /// [`Self::undistort_pixel_checked`] when the result is used as geometry.
    ///
    /// For [`DistortionCoeffs::None`] this is an identity operation.
    #[must_use]
    pub fn undistort_pixel(&self, px: f64, py: f64) -> [f64; 2] {
        match self.distortion {
            DistortionCoeffs::None => [px, py],
            #[cfg(feature = "non_rectified")]
            DistortionCoeffs::BrownConrady { k1, k2, p1, p2, k3 } => {
                let m = crate::camera::BrownConradyModel { k1, k2, p1, p2, k3 };
                let xn = (px - self.cx) / self.fx;
                let yn = (py - self.cy) / self.fy;
                let [xu, yu] = crate::camera::CameraModel::undistort(&m, xn, yn);
                [xu * self.fx + self.cx, yu * self.fy + self.cy]
            },
            #[cfg(feature = "non_rectified")]
            DistortionCoeffs::KannalaBrandt { k1, k2, k3, k4 } => {
                let m = crate::camera::KannalaBrandtModel { k1, k2, k3, k4 };
                let xn = (px - self.cx) / self.fx;
                let yn = (py - self.cy) / self.fy;
                let [xu, yu] = crate::camera::CameraModel::undistort(&m, xn, yn);
                [xu * self.fx + self.cx, yu * self.fy + self.cy]
            },
        }
    }

    /// Apply distortion to a normalized ideal point `(xn, yn)` and return
    /// the distorted pixel coordinates `(px, py)`.
    ///
    /// For [`DistortionCoeffs::None`] this projects without distortion.
    #[must_use]
    pub fn distort_normalized(&self, xn: f64, yn: f64) -> [f64; 2] {
        let [xd, yd] = match self.distortion {
            DistortionCoeffs::None => [xn, yn],
            #[cfg(feature = "non_rectified")]
            DistortionCoeffs::BrownConrady { k1, k2, p1, p2, k3 } => {
                let m = crate::camera::BrownConradyModel { k1, k2, p1, p2, k3 };
                crate::camera::CameraModel::distort(&m, xn, yn)
            },
            #[cfg(feature = "non_rectified")]
            DistortionCoeffs::KannalaBrandt { k1, k2, k3, k4 } => {
                let m = crate::camera::KannalaBrandtModel { k1, k2, k3, k4 };
                crate::camera::CameraModel::distort(&m, xn, yn)
            },
        };
        [xd * self.fx + self.cx, yd * self.fy + self.cy]
    }

    /// Compute the 2×2 Jacobian of the distortion map at normalized point `(xn, yn)`.
    ///
    /// Returns `[[∂xd/∂xn, ∂xd/∂yn], [∂yd/∂xn, ∂yd/∂yn]]`.
    #[must_use]
    #[cfg_attr(not(feature = "non_rectified"), allow(unused_variables))]
    pub(crate) fn distortion_jacobian(&self, xn: f64, yn: f64) -> [[f64; 2]; 2] {
        match self.distortion {
            DistortionCoeffs::None => [[1.0, 0.0], [0.0, 1.0]],
            #[cfg(feature = "non_rectified")]
            DistortionCoeffs::BrownConrady { k1, k2, p1, p2, k3 } => {
                let m = crate::camera::BrownConradyModel { k1, k2, p1, p2, k3 };
                crate::camera::CameraModel::distort_jacobian(&m, xn, yn)
            },
            #[cfg(feature = "non_rectified")]
            DistortionCoeffs::KannalaBrandt { k1, k2, k3, k4 } => {
                let m = crate::camera::KannalaBrandtModel { k1, k2, k3, k4 };
                crate::camera::CameraModel::distort_jacobian(&m, xn, yn)
            },
        }
    }
}

// 3D Pose Estimation using PnP (Perspective-n-Point).
/// A rigid transform `T_camera_tag`: `p_cam = R·p_tag + t`.
///
/// Stored as `helicoid`'s SE(3), a unit quaternion and a translation, so the group operations
/// (the LM's retraction, the inverse, the quaternion the batch emits) need no conversion. The
/// rotation matrix is formed on demand by [`Pose::rotation_matrix`]: a loop that applies the
/// pose to many points forms it once, outside the loop.
#[derive(Debug, Clone, Copy)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(
    feature = "serde",
    serde(from = "SerializedPose", into = "SerializedPose")
)]
pub struct Pose(SE3<f64>);

/// `Pose`'s serialized form, stored as column-major 3×3 rotation + translation.
#[cfg(feature = "serde")]
#[derive(serde::Serialize, serde::Deserialize)]
struct SerializedPose {
    rotation: [[f64; 3]; 3],
    translation: [f64; 3],
}

#[cfg(feature = "serde")]
impl From<SerializedPose> for Pose {
    fn from(m: SerializedPose) -> Self {
        Self::new(mat3_from_cols(m.rotation), Vector(m.translation))
    }
}

#[cfg(feature = "serde")]
impl From<Pose> for SerializedPose {
    fn from(p: Pose) -> Self {
        Self {
            rotation: mat3_to_cols(&p.rotation_matrix()),
            translation: p.translation().0,
        }
    }
}

/// A pose in matrix form, `p ↦ R·p + t`: what code applying one pose to many points reads,
/// and what IPPE produces.
#[derive(Debug, Clone, Copy)]
pub(crate) struct PoseMatrix {
    pub r: Mat3<f64>,
    pub t: Vec3<f64>,
}

impl PoseMatrix {
    #[inline]
    pub(crate) fn apply(&self, p: &Vec3<f64>) -> Vec3<f64> {
        self.r * *p + self.t
    }
}

impl From<PoseMatrix> for Pose {
    #[inline]
    fn from(m: PoseMatrix) -> Self {
        Self::new(m.r, m.t)
    }
}

impl Pose {
    /// From a rotation matrix and a translation.
    ///
    /// `rotation` must be a rotation matrix: it is converted to a quaternion by Shepperd's
    /// closed form, which is not a projection onto SO(3).
    #[must_use]
    pub fn new(rotation: Mat3<f64>, translation: Vec3<f64>) -> Self {
        Self(SE3::from_rt(SO3::from_matrix(&rotation), translation))
    }

    /// Create a pose by projecting an arbitrary or approximate 3×3 matrix onto SO(3)
    /// via Frobenius-nearest polar iteration ([`nearest_rotation`]).
    #[must_use]
    pub fn from_matrix_nearest(rotation: &Mat3<f64>, translation: Vec3<f64>) -> Self {
        let nearest = polar_nearest_rotation(rotation);
        Self(SE3::from_rt(SO3::from_matrix(&nearest), translation))
    }

    /// From a unit quaternion and a translation.
    #[must_use]
    pub fn from_quaternion(rotation: &Quat<f64>, translation: Vec3<f64>) -> Self {
        Self(SE3::from_rt(
            SO3::from_quat_unchecked(*rotation),
            translation,
        ))
    }

    /// The pose a [`Pose6D`] row, `[tx, ty, tz, qw, qx, qy, qz]` in `f32`, holds, normalizing
    /// the quaternion its rounding left off unit.
    ///
    /// `None` for a row that holds no pose: `tz > 0` is what marks one (a rejected pose is the
    /// all-zero row), and a zero or non-finite quaternion has no rotation to normalize. Every
    /// reader of a row goes through this one check.
    #[must_use]
    pub(crate) fn try_from_pose6d(d: &[f32; 7]) -> Option<Self> {
        let [tx, ty, tz, w, x, y, z] = d.map(f64::from);
        // Squares of `f32` values cannot overflow or underflow in `f64`, so a positive, finite
        // `‖q‖²` normalizes to unit.
        let norm_sq = w * w + x * x + y * y + z * z;
        (tz > 0.0 && norm_sq > 0.0 && norm_sq.is_finite()).then(|| {
            Self(SE3::from_rt(
                SO3::from_quat_normalized(Quat { w, x, y, z }),
                Vector([tx, ty, tz]),
            ))
        })
    }

    /// The packed pose, `[tx, ty, tz, qw, qx, qy, qz]`: the layout of every packed pose Locus
    /// emits (the batch `Pose6D`, the Python `poses` and `board_pose` arrays).
    ///
    /// The quaternion is in the `qw ≥ 0` hemisphere: `q` and `−q` are the same rotation, and
    /// which one the solver ends on depends on its path (the Shepperd pivot of the seed, the LM
    /// steps), so the packed form fixes the sign rather than leak that path into the output.
    #[must_use]
    pub fn to_packed(&self) -> [f64; 7] {
        let q = self.0.rotation().quat();
        let s = 1.0f64.copysign(q.w);
        let t = self.0.translation().0;
        [t[0], t[1], t[2], s * q.w, s * q.x, s * q.y, s * q.z]
    }

    /// The [`Pose6D`] row: [`Pose::to_packed`] rounded to `f32`.
    #[must_use]
    pub(crate) fn to_pose6d(self) -> [f32; 7] {
        self.to_packed().map(|v| v as f32)
    }

    /// The rotation `R` as a matrix, formed from the stored quaternion on each call.
    #[inline]
    #[must_use]
    pub fn rotation_matrix(&self) -> Mat3<f64> {
        self.0.rotation().to_matrix()
    }

    /// The pose in matrix form, the rotation formed once.
    #[inline]
    #[must_use]
    pub(crate) fn matrix(&self) -> PoseMatrix {
        PoseMatrix {
            r: self.rotation_matrix(),
            t: self.translation(),
        }
    }

    /// The rotation as a unit quaternion.
    #[inline]
    #[must_use]
    pub fn quaternion(&self) -> Quat<f64> {
        self.0.rotation().quat()
    }

    /// The translation `t`.
    #[inline]
    #[must_use]
    pub fn translation(&self) -> Vec3<f64> {
        self.0.translation()
    }

    /// The same rotation with translation `t`.
    #[inline]
    #[must_use]
    pub fn with_translation(&self, t: Vec3<f64>) -> Self {
        Self(SE3::from_rt(self.0.rotation(), t))
    }

    /// Transform a 3D point from tag body coordinates to camera coordinates:
    /// `p_cam = R · p + t`.
    #[inline]
    #[must_use]
    pub fn transform_point(&self, point: &Vec3<f64>) -> Vec3<f64> {
        let p = self.0 * Point(point.0);
        Vector(p.0)
    }

    /// Inverse action: transform a 3D point from camera coordinates back into
    /// tag body coordinates: `p_tag = Rᵀ · (p_cam - t)`.
    ///
    /// Evaluated via `helicoid`'s `SE3::inv_act`, subtracting translation *before*
    /// rotating, which avoids catastrophic cancellation when `‖t‖ ≫ ‖p‖`.
    #[inline]
    #[must_use]
    pub fn inverse_transform_point(&self, point: &Vec3<f64>) -> Vec3<f64> {
        let p = self.0.inv_act(Point(point.0));
        Vector(p.0)
    }

    /// Project a 3D point into the image using this pose and intrinsics, applying
    /// the intrinsics' distortion model (identity for [`DistortionCoeffs::None`],
    /// so undistorted results are unchanged).
    #[must_use]
    pub fn project(&self, point: &Vec3<f64>, intrinsics: &CameraIntrinsics) -> [f64; 2] {
        let p_cam = self.transform_point(point);
        let z = p_cam.0[2].max(1e-4);
        intrinsics.distort_normalized(p_cam.0[0] / z, p_cam.0[1] / z)
    }

    /// Apply right (body-frame) perturbation `δ = [ω; v]`: `R' = R · Exp(ω)`, `t' = t + R · v`.
    /// Decouples rotation from translation in normal equations for symmetric object points.
    #[inline]
    #[must_use]
    pub(crate) fn retract(&self, delta: &Vec6) -> Self {
        let step = Twist {
            phi: Vector([delta.0[0], delta.0[1], delta.0[2]]),
            rho: [Vector([delta.0[3], delta.0[4], delta.0[5]])],
        };
        Self(Decoupled::at(&self.0).retract(&step))
    }

    /// SE(3) inverse: maps camera-frame points back into the tag body frame.
    /// `R' = Rᵀ`, `t' = -Rᵀ t`.
    #[must_use]
    pub fn inverse(&self) -> Self {
        Self(self.0.inverse())
    }

    /// The 6×6 SE(3) adjoint `Ad_T` for the rotation-first tangent `[ω; v]`, i.e. the map
    /// taking a **body**-frame (right) tangent vector to the equivalent
    /// **camera**-frame (left) one: `δ_camera = Ad_T · δ_body` (from
    /// `exp(δ_camera)·T = T·exp(δ_body)`). Layout:
    /// `Ad_T = [[R, 0], [[t]_× R, R]]`.
    ///
    /// Used to reframe a covariance between the camera and body tangent spaces:
    /// `Σ_camera = Ad_T · Σ_body · Ad_Tᵀ`, and inversely
    /// `Σ_body = Ad_{T⁻¹} · Σ_camera · Ad_{T⁻¹}ᵀ`.
    ///
    /// This is `helicoid`'s adjoint, densified: the same matrix the covariance reframes apply,
    /// so a test of this one is a test of theirs.
    #[must_use]
    pub fn adjoint(&self) -> Mat6 {
        let mut buf = [0.0_f64; 36];
        self.0
            .adjoint()
            .write_dense(&mut StridedMut::col_major(&mut buf, 6, 6));
        Matrix::from_cols(core::array::from_fn(|c| {
            Vector(core::array::from_fn(|r| buf[c * 6 + r]))
        }))
    }

    /// Reframe a 6×6 pose covariance from the **camera** (left/spatial) tangent to
    /// the **body** (right) tangent at this pose:
    /// `Σ_body = Ad_{T⁻¹} · Σ_camera · Ad_{T⁻¹}ᵀ`.
    ///
    /// Since the LMs were migrated to right perturbation the emitted covariance is
    /// already body-frame; this helper exists for consumers that hold a legacy
    /// camera-frame covariance (or want to convert one they transformed elsewhere).
    /// NaN sentinels propagate unchanged.
    #[must_use]
    pub fn covariance_camera_to_body(&self, cov_camera: &[[f64; 6]; 6]) -> [[f64; 6]; 6] {
        sandwich(&self.0.inverse().adjoint(), cov_camera)
    }

    /// Inverse of [`Pose::covariance_camera_to_body`]: body → camera tangent,
    /// `Σ_camera = Ad_T · Σ_body · Ad_Tᵀ`.
    #[must_use]
    pub fn covariance_body_to_camera(&self, cov_body: &[[f64; 6]; 6]) -> [[f64; 6]; 6] {
        sandwich(&self.0.adjoint(), cov_body)
    }
}

/// `Ad Σ Adᵀ` through `helicoid`'s structured adjoint, whose tangent order is this crate's.
fn sandwich(ad: &SEn3Jac<f64, 1>, cov: &[[f64; 6]; 6]) -> [[f64; 6]; 6] {
    let out = ad.sandwich::<6>(&Matrix::from_rows(cov.map(Vector)));
    core::array::from_fn(|i| core::array::from_fn(|j| out.get(i, j)))
}

/// Fills the lower triangle of a 6×6 normal-equations matrix from its upper triangle.
#[inline]
pub(crate) fn symmetrize_jtj6(jtj: &mut Mat6) {
    for r in 1..6 {
        for c in 0..r {
            jtj.set(r, c, jtj.get(c, r));
        }
    }
}

#[inline]
pub(crate) fn body_frame_row(dq: &Vec3<f64>, pb: &Vec3<f64>) -> Vec6 {
    Vector([
        -(dq.0[1] * pb.0[2] - dq.0[2] * pb.0[1]),
        -(dq.0[2] * pb.0[0] - dq.0[0] * pb.0[2]),
        -(dq.0[0] * pb.0[1] - dq.0[1] * pb.0[0]),
        dq.0[0],
        dq.0[1],
        dq.0[2],
    ])
}

#[inline]
#[must_use]
pub(crate) fn projection_and_gradient(
    intrinsics: &CameraIntrinsics,
    xn: f64,
    yn: f64,
    z_inv: f64,
) -> ([f64; 2], Vec3<f64>, Vec3<f64>) {
    let uv = intrinsics.distort_normalized(xn, yn);
    let jd = intrinsics.distortion_jacobian(xn, yn);
    let du_dp = vec3(
        intrinsics.fx * jd[0][0] * z_inv,
        intrinsics.fx * jd[0][1] * z_inv,
        -intrinsics.fx * (jd[0][0] * xn + jd[0][1] * yn) * z_inv,
    );
    let dv_dp = vec3(
        intrinsics.fy * jd[1][0] * z_inv,
        intrinsics.fy * jd[1][1] * z_inv,
        -intrinsics.fy * (jd[1][0] * xn + jd[1][1] * yn) * z_inv,
    );
    (uv, du_dp, dv_dp)
}

pub(crate) struct BodyFrameNormalEquations {
    jtj: Mat6,
    jtr: Vec6,
    rt: Mat3<f64>,
}

impl BodyFrameNormalEquations {
    #[inline]
    pub(crate) fn new(rotation: &Mat3<f64>) -> Self {
        Self {
            jtj: zeros_mat(),
            jtr: zeros_vec(),
            rt: rotation.transpose(),
        }
    }

    #[inline]
    pub(crate) fn add(
        &mut self,
        pb: &Vec3<f64>,
        du_dp: &Vec3<f64>,
        dv_dp: &Vec3<f64>,
        res_u: f64,
        res_v: f64,
        w: &Mat2<f64>,
    ) {
        let row_u = body_frame_row(&(self.rt * *du_dp), pb);
        let row_v = body_frame_row(&(self.rt * *dv_dp), pb);
        let (w00, w01, w10, w11) = (w.get(0, 0), w.get(0, 1), w.get(1, 0), w.get(1, 1));
        self.jtr = self.jtr
            + row_u.scale(w00 * res_u + w01 * res_v)
            + row_v.scale(w10 * res_u + w11 * res_v);
        let p = row_u.scale(w00) + row_v.scale(w01);
        let q = row_u.scale(w10) + row_v.scale(w11);
        for i in 0..6 {
            for j in i..6 {
                let val = self.jtj.get(i, j) + row_u.0[i] * p.0[j] + row_v.0[i] * q.0[j];
                self.jtj.set(i, j, val);
            }
        }
    }

    #[inline]
    pub(crate) fn add_along(
        &mut self,
        pb: &Vec3<f64>,
        du_dp: &Vec3<f64>,
        dv_dp: &Vec3<f64>,
        n: [f64; 2],
        res: f64,
        w: f64,
    ) {
        let row = body_frame_row(&(self.rt * (du_dp.scale(n[0]) + dv_dp.scale(n[1]))), pb);
        let w_row = row.scale(w);
        self.jtr = self.jtr + w_row.scale(res);
        for i in 0..6 {
            for j in i..6 {
                let val = self.jtj.get(i, j) + row.0[i] * w_row.0[j];
                self.jtj.set(i, j, val);
            }
        }
    }

    /// Symmetrize and return `(JᵀWJ, JᵀWr)`.
    #[inline]
    pub(crate) fn finish(mut self) -> (Mat6, Vec6) {
        symmetrize_jtj6(&mut self.jtj);
        (self.jtj, self.jtr)
    }
}

/// Huber transition constant for the **Mahalanobis-distance** robust cost used by
/// the weighted corner LM and the board LM (95 %-efficiency threshold for a unit
/// Gaussian). Shared so the two solvers can never drift on outlier rejection. The
/// unweighted corner LM instead takes a *pixel*-space Huber delta as a parameter.
pub(crate) const MAHALANOBIS_HUBER_K: f64 = 1.345;

/// Tunable constants for the shared Nielsen trust-region LM ([`nielsen_lm`]).
#[derive(Clone, Copy)]
pub(crate) struct NielsenConfig {
    /// Hard iteration cap.
    pub max_iters: usize,
    /// Initial Marquardt damping `λ₀`.
    pub lambda0: f64,
    /// Floor on each Marquardt diagonal `D = max(diag(JᵀWJ), floor)` — keeps the
    /// damping (and the predicted-reduction model) non-singular on flat DOFs.
    pub damping_floor: f64,
    /// Gradient convergence gate: stop when `‖JᵀWr‖_∞ < grad_tol`.
    pub grad_tol: f64,
    /// Function convergence gate: stop after an accepted step whose relative cost
    /// reduction `(cost_pre − cost_post) / cost_pre < func_tol`.
    pub func_tol: f64,
    /// Bail out after this many *consecutive* Cholesky failures (rank-deficient
    /// Hessian) instead of burning the whole iteration budget.
    pub max_chol_failures: u8,
}

impl NielsenConfig {
    /// Canonical constants for the corner/board pose LMs.
    ///
    /// `damping_floor = 1e-6` is the standard Marquardt safety floor (the weighted
    /// LM already used it; the unweighted corner LM's historical `1e-8` was ad-hoc
    /// — the tighter `1e-6` only adds a little damping on near-flat DOFs, which is
    /// conservative and byte-identical on the tested corpora).
    ///
    /// `func_tol = 1e-6` is the industrial-SOTA relative-cost-reduction gate (Ceres
    /// `function_tolerance` default). It replaced a mixed-unit `‖δ‖ < 1e-7` step gate
    /// that summed translation-m² and rotation-rad² — a dimensionally-unsound scalar
    /// whose binding point drifts with the *arbitrary* choice of length unit. The
    /// `step_gate_unit_rescale_invariance` diagnostic makes this concrete: posing the
    /// identical pixel problem across a 10⁴× translation-scale range, the old L2 gate
    /// drifts 15→20 mean iterations (and on far/small tags fails to bind at all,
    /// running to `max_iters`), while `func_tol` is exactly scale-invariant at ~7.8
    /// iterations. `step_gate_board_battery` proves the switch is **accuracy-neutral**
    /// on a 36-point board (incl. gross outliers): old, new, and a fully-converged
    /// reference reach the same rotation to <5e-3°, because the reprojection objective
    /// is flat in rotation well before either gate binds (the residual gradient at
    /// exit is ~1e-4, four orders above `grad_tol`, yet rotation already matches the
    /// converged pose). The earlier "loosening risks the rotation tail" rationale was
    /// thus empirically falsified; the real cost of the old gate was unbounded,
    /// unit-dependent iteration counts on far/small tags (the AV long-range regime).
    ///
    /// Scope note: this makes the *secondary* gate unit-free, not the whole solver.
    /// `grad_tol` (a max-norm over the mixed-unit gradient) and `damping_floor` (an
    /// absolute floor on `diag(JᵀWJ)`) remain scale-dependent — a known, deferred
    /// same-class item. In practice `func_tol`/`max_iters` bind first (exit gradient
    /// ~1e-4 ≫ `grad_tol`), so the primary gate's unit-dependence rarely surfaces.
    /// `grad_tol` stays the primary stationarity gate; `func_tol` is the "progress
    /// stalled" secondary.
    pub(crate) const POSE: Self = Self {
        max_iters: 20,
        lambda0: 1e-3,
        damping_floor: 1e-6,
        grad_tol: 1e-8,
        func_tol: 1e-6,
        max_chol_failures: 3,
    };
}

/// The predicted cost reduction (px²) below which [`nielsen_lm`] stops: an absolute
/// constant, like `damping_floor`, kept at the value the gain ratio always used.
const PREDICTED_REDUCTION_FLOOR: f64 = 1e-12;

/// Shared **Nielsen trust-region Levenberg–Marquardt** over SE(3) (right/body
/// perturbation via [`Pose::retract`]), the single convergence loop behind every
/// pose LM (corner unweighted/weighted and the board damped LM).
///
/// `normal_equations(pose) -> (JᵀWJ, JᵀWr, cost)` builds the Huber-weighted normal
/// equations **and** the robust cost at that pose (the cost is bit-identical to a
/// standalone re-projection cost, so the trial normal equations are reused as the
/// next linearization on an accepted step — no redundant rebuild).
///
/// Marquardt damping uses `D = max(diag(JᵀWJ), floor)`, and the Nielsen gain-ratio
/// predicted reduction uses the **same** `D` (Madsen et al. eq. 3.9), so the model
/// is self-consistent (previously each solver floored `D` differently, and the
/// board LM used a plain `λδ` predicted reduction inconsistent with its damping).
///
/// Returns the refined pose and the final undamped `JᵀWJ` at that pose (for
/// covariance extraction; corner callers ignore it).
pub(crate) fn nielsen_lm<NE>(
    initial_pose: Pose,
    cfg: &NielsenConfig,
    normal_equations: NE,
) -> (Pose, Mat6)
where
    NE: Fn(&Pose) -> (Mat6, Vec6, f64),
{
    let mut pose = initial_pose;
    let mut lambda = cfg.lambda0;
    let mut nu = 2.0_f64;
    let (mut jtj, mut jtr, mut cost) = normal_equations(&pose);
    let mut chol_failures: u8 = 0;

    for _ in 0..cfg.max_iters {
        // Gate 1: gradient convergence — stationary point.
        let grad_inf = jtr.0.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
        if grad_inf < cfg.grad_tol {
            break;
        }

        // Marquardt damping D = max(diag, floor); solve (JᵀWJ + λD) δ = JᵀWr.
        let d: Vec6 = Vector(core::array::from_fn(|k| {
            jtj.get(k, k).max(cfg.damping_floor)
        }));
        let mut damped = jtj;
        for k in 0..6 {
            let v = damped.get(k, k) + lambda * d.0[k];
            damped.set(k, k, v);
        }
        let Some(delta) = chol_solve_checked(&damped, jtr) else {
            chol_failures += 1;
            if chol_failures >= cfg.max_chol_failures {
                break;
            }
            lambda *= 10.0;
            nu = 2.0;
            continue;
        };
        chol_failures = 0;

        // Nielsen gain ratio ρ = actual / predicted (Madsen eq. 3.9, damping D).
        let rhs = Vector(core::array::from_fn(|k| {
            lambda * d.0[k] * delta.0[k] + jtr.0[k]
        }));
        let predicted = 0.5 * delta.dot(rhs);

        // Gate 3: the model predicts no reduction worth measuring. Such a step was
        // always rejected (ρ := 0), and a rejection only grows λ with `D` and `JᵀWr`
        // fixed, which strictly shrinks `predicted` (per eigen-direction it goes as
        // (h + 2λ)/(h + λ)²): every later step would be rejected too and the pose is
        // final. Stopping here, before the trial's normal equations, returns the same
        // pose and `JᵀWJ` bit for bit. It removed a third of the board's and a quarter of
        // render-tag's normal-equation builds, which were spent rejecting up to `max_iters`.
        if predicted <= PREDICTED_REDUCTION_FLOOR {
            break;
        }

        // Evaluate the trial pose: build its normal equations once (gives the cost
        // for the gain ratio and, if accepted, the reusable next linearization).
        let new_pose = pose.retract(&delta);
        let (new_jtj, new_jtr, new_cost) = normal_equations(&new_pose);

        let actual = cost - new_cost;
        let rho = actual / predicted;

        if rho > 0.0 {
            // Relative cost reduction for the function-tolerance gate — unit-free
            // and scale-invariant, measured against the pre-step `cost` before it is
            // overwritten below. Computed only on the accept path (the reject path
            // never reads it). `actual > 0` here since ρ > 0, so it is in (0, 1].
            let rel_reduction = if cost > 0.0 { actual / cost } else { 0.0 };
            // Accept: adopt the trial pose + its (reused) normal equations.
            pose = new_pose;
            jtj = new_jtj;
            jtr = new_jtr;
            cost = new_cost;
            lambda *= (1.0 - (2.0 * rho - 1.0).powi(3)).max(1.0 / 3.0);
            nu = 2.0;
            // Gate 2: function-tolerance convergence (progress stalled).
            if rel_reduction < cfg.func_tol {
                break;
            }
        } else {
            // Reject: grow λ with doubling-ν backoff, keep the linearization.
            lambda *= nu;
            nu *= 2.0;
        }
    }

    (pose, jtj)
}

/// Convert a near-orthogonal rotation matrix to a unit quaternion without the
/// Müller iterative algorithm (which can hang on degenerate input).
///
/// `UnitQuaternion::from_matrix` delegates to `Rotation3::from_matrix_eps` with
/// `max_iter = 0`, which nalgebra treats as `usize::MAX` ("loop until
/// convergence"). For degenerate inputs (e.g. near-singular IPPE outputs at
/// extreme tag angles), the Müller iterative algorithm never converges —
/// infinite loop.
///
/// This helper uses the closed-form Shepperd method instead: wrap the matrix
/// as a `Rotation3` (no orthogonalization) then extract the quaternion
/// analytically. All current callers feed SO(3)-by-construction matrices (LM
/// exp-map output, ground-truth `UnitQuaternion::to_rotation_matrix`), so the
/// hang is unreachable today — but this helper makes the safety property
/// explicit and immune to future refactors.
#[inline]
#[must_use]
pub fn quat_from_so3(r: Mat3<f64>) -> Quat<f64> {
    SO3::from_matrix(&r).quat()
}

/// Frobenius-nearest rotation of a 3×3 matrix projected onto SO(3).
///
/// Uses Newton's polar iteration via `helicoid_linalg::nearest_rotation` to project
/// an arbitrary finite 3×3 matrix onto SO(3).
#[inline]
#[must_use]
pub fn nearest_rotation(m: &Mat3<f64>) -> Mat3<f64> {
    polar_nearest_rotation(m)
}

/// Estimate a tag's 6-DoF pose from its four detected image corners.
///
/// Seeds with IPPE-Square (homography decomposition), then refines with
/// Levenberg-Marquardt. `tag_size` is the physical tag edge length in world
/// units.
///
/// The weighting branch is selected by data availability: when `img` is
/// supplied the solver can weight residuals by per-corner covariance
/// (Mahalanobis LM); otherwise it falls back to unweighted Huber LM unless
/// external covariances are provided. The returned covariance matrix is
/// populated only when the weighted branch actually ran.
///
/// # Panics
/// Panics if SVD orthogonalization fails (numerically near-impossible).
#[must_use]
#[tracing::instrument(skip_all, name = "pipeline::estimate_tag_pose")]
pub fn estimate_tag_pose(
    intrinsics: &CameraIntrinsics,
    corners: &[[f64; 2]; 4],
    tag_size: f64,
    img: Option<&ImageView>,
) -> (Option<Pose>, Option<[[f64; 6]; 6]>) {
    estimate_tag_pose_with_config(
        intrinsics,
        corners,
        tag_size,
        img,
        &crate::config::DetectorConfig::default(),
        None,
    )
}

/// Estimate pose with explicit configuration for tuning parameters.
#[must_use]
#[tracing::instrument(skip_all, name = "pipeline::estimate_tag_pose")]
pub fn estimate_tag_pose_with_config(
    intrinsics: &CameraIntrinsics,
    corners: &[[f64; 2]; 4],
    tag_size: f64,
    img: Option<&ImageView>,
    config: &crate::config::DetectorConfig,
    external_covariances: Option<&[Mat2<f64>; 4]>,
) -> (Option<Pose>, Option<[[f64; 6]; 6]>) {
    let thresholds = ConsistencyThresholds::from_fpr(
        config.pose_consistency_fpr,
        POSE_CONSISTENCY_MIN_DECISIVE_RATIO,
    );
    let (pose, cov, _diag) = estimate_tag_pose_with_diagnostics(
        intrinsics,
        corners,
        tag_size,
        img,
        config,
        external_covariances,
        thresholds,
    );
    (pose, cov)
}

/// Diagnostics emitted by `estimate_tag_pose_with_diagnostics` alongside
/// the refined pose. NaN / `u8::MAX` sentinels mark signals that were not
/// computed (IPPE failure, gate-disabled in non-`bench-internals` builds).
#[derive(Debug, Clone, Copy)]
#[cfg_attr(not(feature = "bench-internals"), allow(dead_code))]
pub(crate) struct PoseDiagnostics {
    pub aggregate_d2: f32,
    pub max_corner_d2: f32,
    pub branch_d2_ratio: f32,
    /// Index (0 or 1) of the IPPE candidate the solver actually refined and
    /// returned. Sentinel `u8::MAX` ⇒ branch selection did not run (IPPE
    /// failure or gate disabled). Read by the bench-internals harness.
    #[cfg_attr(feature = "bench-internals", allow(dead_code))]
    pub branch_chosen: u8,
    /// Index (0..=3) of the corner the outlier-aware LM masked and dropped
    /// in the 3-corner re-solve. Sentinel `u8::MAX` ⇒ no drop fired (trigger
    /// gate, dominance check, or aggregate-on-4 self-rejection kept the
    /// 4-corner pose). When `outlier_corner_idx != u8::MAX`, the stored
    /// pose covariance reflects 6 observations instead of 8.
    pub outlier_corner_idx: u8,
}

impl PoseDiagnostics {
    #[must_use]
    pub(crate) fn empty() -> Self {
        Self {
            aggregate_d2: f32::NAN,
            max_corner_d2: f32::NAN,
            branch_d2_ratio: f32::NAN,
            branch_chosen: u8::MAX,
            outlier_corner_idx: u8::MAX,
        }
    }
}

/// Branch-ratio escape clause of the pose-consistency gate:
/// `alternate_d2 / primary_d2` from the IPPE branch selector at or above which
/// the chosen branch is decisive and the χ² gate is bypassed (see
/// [`ConsistencyThresholds::min_decisive_ratio`]).
pub(crate) const POSE_CONSISTENCY_MIN_DECISIVE_RATIO: f64 = 5.0;

/// Precomputed χ² critical thresholds for one frame's worth of consistency
/// checks. `None` ⇒ gate disabled (zero overhead path).
#[derive(Debug, Clone, Copy)]
pub(crate) struct ConsistencyThresholds {
    /// `χ²(2; fpr)` — aggregate gate (8 obs − 6 fitted = 2 DOF).
    pub aggregate: f64,
    /// `χ²(1; fpr)` — per-corner gate.
    pub per_corner: f64,
    /// Branch-ratio escape clause. When the IPPE branch selector
    /// produced `alternate_d2 / primary_d2 ≥ min_decisive_ratio`, the
    /// chosen branch is decisive and the χ² gate is bypassed even if
    /// the post-LM aggregate / per-corner d² exceeds the threshold.
    ///
    /// Rationale: the gate's job is to catch IPPE branch ambiguity. A
    /// genuine ambiguity has both candidates at similar d² (ratio ~ 1).
    /// A scene-specific noise outlier (PSF artefact, lighting gradient)
    /// has a clear branch winner but high absolute residual — and
    /// nulling its pose is lossy. See PR for the rotation-tail analysis.
    pub min_decisive_ratio: f64,
}

impl ConsistencyThresholds {
    /// Build from a false-positive rate and branch-ratio escape clause.
    /// Returns `None` for `fpr ∉ (0, 1)`, which the rest of the gate
    /// interprets as "disabled".
    #[must_use]
    pub(crate) fn from_fpr(fpr: f64, min_decisive_ratio: f64) -> Option<Self> {
        if fpr > 0.0 && fpr < 1.0 {
            Some(Self {
                aggregate: chi2_critical(fpr, 2),
                per_corner: chi2_critical(fpr, 1),
                min_decisive_ratio,
            })
        } else {
            None
        }
    }
}

/// The four corners in ideal (undistorted) pixel space, or `None` if any of them lies where the
/// lens model is not invertible.
///
/// IPPE runs in ideal space while the LM residuals run in observed space, so this is the one
/// place the corners cross over. Checked rather than best-effort: a corner that is not a
/// preimage would seed IPPE with a point the lens cannot explain and the homography would
/// absorb it silently. No pose beats a pose built on such a corner.
fn ideal_pixel_corners(
    intrinsics: &CameraIntrinsics,
    corners: &[[f64; 2]; 4],
) -> Option<[[f64; 2]; 4]> {
    if intrinsics.distortion == DistortionCoeffs::None {
        return Some(*corners);
    }
    let mut ideal = [[0.0_f64; 2]; 4];
    for (slot, corner) in ideal.iter_mut().zip(corners.iter()) {
        *slot = intrinsics.undistort_pixel_checked(corner[0], corner[1])?;
    }
    Some(ideal)
}

/// Variant of [`estimate_tag_pose_with_config`] that additionally returns
/// pose-consistency diagnostics for telemetry. `thresholds = None` means
/// the gate is disabled — the consistency check short-circuits to "accept"
/// and the disabled-path diagnostic d² compute is elided entirely on
/// non-`bench-internals` builds (zero-overhead legacy path).
#[must_use]
#[tracing::instrument(skip_all, name = "pipeline::estimate_tag_pose_diag")]
pub(crate) fn estimate_tag_pose_with_diagnostics(
    intrinsics: &CameraIntrinsics,
    corners: &[[f64; 2]; 4],
    tag_size: f64,
    img: Option<&ImageView>,
    config: &crate::config::DetectorConfig,
    external_covariances: Option<&[Mat2<f64>; 4]>,
    thresholds: Option<ConsistencyThresholds>,
) -> (Option<Pose>, Option<[[f64; 6]; 6]>, PoseDiagnostics) {
    // For distorted cameras, IPPE runs in ideal space; LM residuals run in
    // observed (distorted) space. Keep both forms.
    let Some(ideal_corners) = ideal_pixel_corners(intrinsics, corners) else {
        return (None, None, PoseDiagnostics::empty());
    };

    let Some(h_poly) = crate::decoder::Homography::square_to_quad(&ideal_corners) else {
        return (None, None, PoseDiagnostics::empty());
    };
    let h_norm = intrinsics.inv_matrix() * h_poly.h;
    let s = 2.0 / tag_size;
    let h_metric = Matrix::from_cols([
        h_norm.col(0).scale(s),
        h_norm.col(1).scale(s),
        h_norm.col(2),
    ]);

    let Some(candidates) = solve_ippe_square(&h_metric) else {
        return (None, None, PoseDiagnostics::empty());
    };

    // LM weighting (Some when external or structure-tensor input is available).
    let covariances =
        build_lm_covariances(config, img, &ideal_corners, &h_poly, external_covariances);

    // Isotropic Σ⁻¹ = (1/σ²)·I for the χ² gate and the branch selector's
    // fallback path — see `DetectorConfig::pose_consistency_gate_sigma_px`
    // for the σ-decoupling rationale.
    let gate_info_matrices = isotropic_info_matrices(config.pose_consistency_gate_sigma_px);
    let selector_info = pick_selector_info(covariances.as_ref(), &gate_info_matrices);

    let (best_pose, branch_diag) = if let Some(t) = thresholds {
        select_ippe_branch(
            intrinsics,
            corners,
            &selector_info,
            tag_size,
            &candidates,
            t,
        )
    } else {
        let pose = find_best_pose(intrinsics, &ideal_corners, tag_size, &candidates);
        let branch_diag =
            disabled_branch_diagnostics(intrinsics, corners, &selector_info, tag_size, &candidates);
        (pose, branch_diag)
    };

    // The one conversion to a quaternion: only the chosen branch is refined.
    let best_pose = Pose::from(best_pose);
    let (mut refined_pose, mut covariance) = if let Some(covs) = covariances {
        let (p, c) = crate::pose_weighted::refine_pose_lm_weighted(
            intrinsics, corners, tag_size, best_pose, &covs,
        );
        (p, Some(c))
    } else {
        let p = refine_pose_lm(
            intrinsics,
            corners,
            tag_size,
            best_pose,
            config.huber_delta_px,
        );
        (p, None)
    };

    // Outlier-aware corner drop: catastrophic per-corner outliers that
    // survive Huber attenuation bias the rotation tail. Gated on (a) the
    // weighted-LM path (we need Σ_c to compute per-corner d² and mask
    // one corner) and (b) the per-profile threshold opt-in.
    //
    // Note on the `Matrix2::identity` fallback below: the per-corner Σ_c
    // kernel (`finalize_corner_covariance` in `pose_weighted.rs`) is
    // Tikhonov-regularised with `+1.0` on both diagonals plus a flat-
    // window identity fallback, so `try_inverse() → None` is unreachable
    // on the production kernel. The 4-corner LM is intrinsically tight
    // (cannot drop one corner without losing pose rank), so a singular
    // Σ_c cannot be rejected by skipping the tag — we depend on the
    // Tikhonov invariant. The `debug_assert!` makes that contract
    // explicit; in release builds, the identity fallback is a defensive
    // last resort and is dead code under the invariant.
    let outlier_corner_idx = match (covariances.as_ref(), config.outlier_drop_d2_threshold) {
        (Some(covs), threshold) if threshold > 0.0 => {
            let info_matrices: [Mat2<f64>; 4] = core::array::from_fn(|i| {
                debug_assert!(
                    try_inverse_2x2(&covs[i]).is_some(),
                    "Tikhonov invariant violated: per-corner Σ_c[{i}] is singular; \
                     `finalize_corner_covariance` is supposed to guarantee PD output",
                );
                try_inverse_2x2(&covs[i]).unwrap_or_else(Mat2::identity)
            });
            match maybe_drop_outlier_corner(
                intrinsics,
                corners,
                tag_size,
                &info_matrices,
                refined_pose,
                threshold,
            ) {
                Some((idx, pose_3, cov_3)) => {
                    refined_pose = pose_3;
                    covariance = Some(cov_3);
                    idx
                },
                None => u8::MAX,
            }
        },
        _ => u8::MAX,
    };

    let verdict = pose_consistency_check(
        intrinsics,
        corners,
        &gate_info_matrices,
        tag_size,
        &refined_pose,
        branch_diag.ratio(),
        thresholds,
    );

    let diag = PoseDiagnostics {
        aggregate_d2: verdict.aggregate_d2 as f32,
        max_corner_d2: verdict.max_corner_d2 as f32,
        branch_d2_ratio: branch_diag.ratio() as f32,
        branch_chosen: branch_diag.chosen_idx,
        outlier_corner_idx,
    };

    if verdict.accepted {
        (Some(refined_pose), covariance, diag)
    } else {
        (None, None, diag)
    }
}

/// Worst corner must dominate the second-worst by at least this factor
/// before the outlier-aware LM masks it. Suppresses arbitrary single-drop
/// picks when two corners are similarly noisy (the typical pattern when
/// the *quad* — not one corner — is the failure mode).
const OUTLIER_DROP_DOMINANCE_RATIO: f64 = 2.0;

/// Try to identify and drop a single catastrophically bad corner, re-running
/// the weighted LM and keeping the 3-corner pose iff its aggregate d² over
/// the **three kept corners** is strictly lower than the 4-corner pose's
/// aggregate d² over those same three corners.
///
/// `Some((idx, pose_3, cov_3))` ⇒ corner `idx` was dropped and the
/// returned pose / covariance reflect 6 observations.
/// `None` ⇒ no drop (trigger not exceeded, dominance failed, or self-
/// rejection kept the 4-corner pose).
///
/// The self-rejection metric — d² aggregate over the kept corners — is
/// what makes the mechanism safe. It asks "did dropping this corner
/// improve the fit on the others?" rather than "did dropping reduce raw
/// reprojection on all 4". The latter is provably violated under isotropic
/// Σ_c (the unmasked LM IS the 4-corner agg minimum by definition), but
/// the former is well-posed: if the 3-corner LM moved to a meaningfully
/// different pose, the kept corners' Huber-weighted residuals should
/// shrink — they were already small at pose_4 unless the LM was biased by
/// the outlier.
///
/// Masking is done by zeroing the dropped corner's info matrix, not by
/// inflating its covariance to a large finite value. Both are
/// mathematically equivalent on the LM cost, but zero info matches the
/// "skip this corner" semantics literally — and lets the LM share the
/// already-computed info matrices instead of inverting again.
fn maybe_drop_outlier_corner(
    intrinsics: &CameraIntrinsics,
    corners: &[[f64; 2]; 4],
    tag_size: f64,
    info_matrices: &[Mat2<f64>; 4],
    refined_pose: Pose,
    threshold: f64,
) -> Option<(u8, Pose, [[f64; 6]; 6])> {
    let obj_pts = centered_tag_corners(tag_size);
    let (per_corner_4, _) = per_corner_d2(
        intrinsics,
        corners,
        &obj_pts,
        info_matrices,
        &refined_pose.matrix(),
    );

    let (i_worst, d2_worst) =
        per_corner_4
            .iter()
            .enumerate()
            .fold((0_usize, 0.0_f64), |(idx, best), (i, &d2)| {
                if d2 > best { (i, d2) } else { (idx, best) }
            });
    if d2_worst <= threshold {
        return None;
    }

    let d2_second = per_corner_4
        .iter()
        .enumerate()
        .filter(|(i, _)| *i != i_worst)
        .map(|(_, &d)| d)
        .fold(0.0_f64, f64::max);
    if d2_worst < OUTLIER_DROP_DOMINANCE_RATIO * d2_second {
        return None;
    }

    let mut masked_info = *info_matrices;
    masked_info[i_worst] = zeros_mat();
    let (pose_3, cov_3) = crate::pose_weighted::refine_pose_lm_weighted_with_info(
        intrinsics,
        corners,
        tag_size,
        refined_pose,
        &masked_info,
    );

    // Self-rejection over the 3 kept corners (using the original,
    // un-masked info matrices so the comparison metric matches the
    // trigger's).
    let (per_corner_3, _) = per_corner_d2(
        intrinsics,
        corners,
        &obj_pts,
        info_matrices,
        &pose_3.matrix(),
    );
    let kept_sum = |per_corner: &[f64; 4]| -> f64 {
        per_corner
            .iter()
            .enumerate()
            .filter_map(|(i, &d)| (i != i_worst).then_some(d))
            .sum()
    };
    if kept_sum(&per_corner_3) < kept_sum(&per_corner_4) {
        Some((i_worst as u8, pose_3, cov_3))
    } else {
        None
    }
}

/// Per-corner covariances for the weighted LM solver. Priority: caller-supplied
/// external covariances → image-derived structure tensor → `None`. The χ² gate and IPPE
/// branch selector use their own isotropic info matrices
/// ([`isotropic_info_matrices`]) so we don't materialize an inverted
/// info-matrix array on the hot path.
#[inline]
fn build_lm_covariances(
    config: &crate::config::DetectorConfig,
    img: Option<&ImageView>,
    ideal_corners: &[[f64; 2]; 4],
    h_poly: &crate::decoder::Homography,
    external_covariances: Option<&[Mat2<f64>; 4]>,
) -> Option<[Mat2<f64>; 4]> {
    if let Some(ext) = external_covariances {
        return Some(*ext);
    }
    let image = img?;
    Some(crate::pose_weighted::compute_framework_uncertainty(
        image,
        ideal_corners,
        h_poly,
        config.tikhonov_alpha_max,
        config.sigma_n_sq,
        config.structure_tensor_radius,
    ))
}

/// Build a per-corner isotropic info matrix `Σ⁻¹ = (1/σ²)·I`. Used by the
/// χ² consistency gate and the IPPE branch selector, which need a noise
/// model that's independent of the LM's per-corner weighting so the
/// gate's χ²(2) calibration stays meaningful.
#[inline]
fn isotropic_info_matrices(sigma_px: f64) -> [Mat2<f64>; 4] {
    let inv_var = 1.0 / (sigma_px * sigma_px).max(1e-6);
    [mat2(inv_var, 0.0, 0.0, inv_var); 4]
}

/// Maximum acceptable per-corner condition number `λ_max / λ_min` for the
/// Mahalanobis-primary branch selector. Above this, the info matrix is
/// pathologically anisotropic and the Mahalanobis ranking becomes unreliable
/// (residuals along strong edges get vanishing penalty), so the selector
/// falls back to its isotropic Euclidean cousin.
///
/// `100.0` accepts moderately-anisotropic structure-tensor info matrices
/// (typical for tag corners with one dominant edge) while rejecting the
/// pathological κ > 1e3 cases that EdLines GN-residual covariances produce.
const SELECTOR_MAX_CONDITION_NUMBER: f64 = 100.0;

/// True iff every per-corner info matrix is positive-definite and the
/// largest condition number `λ_max / λ_min` stays below
/// [`SELECTOR_MAX_CONDITION_NUMBER`]. The `lmin > 1e-12` check covers
/// degenerate / non-PD cases (`det <= 0` ⇒ `λ_min <= 0`).
#[inline]
fn info_matrices_well_conditioned(info: &[Mat2<f64>; 4]) -> bool {
    for m in info {
        let trace = m.get(0, 0) + m.get(1, 1);
        let det = m.get(0, 0) * m.get(1, 1) - m.get(0, 1) * m.get(1, 0);
        let disc = (trace * trace - 4.0 * det).max(0.0).sqrt();
        let lmax = 0.5 * (trace + disc);
        let lmin = 0.5 * (trace - disc);
        if lmin <= 1e-12 || lmax / lmin > SELECTOR_MAX_CONDITION_NUMBER {
            return false;
        }
    }
    true
}

/// Choose the info matrices the IPPE branch selector should use to rank
/// candidates: LM info (Mahalanobis-primary) when covariances are available
/// *and* invert to a well-conditioned info matrix; isotropic σ_gate
/// fallback otherwise.
///
/// LM info gives the selector a calibrated weighting — branches whose
/// residuals lie in low-information directions are correctly preferred.
/// Anisotropic-info pitfalls (residuals "hidden" along degenerate edges)
/// are guarded by the condition-number check.
#[inline]
fn pick_selector_info(
    covariances: Option<&[Mat2<f64>; 4]>,
    fallback: &[Mat2<f64>; 4],
) -> [Mat2<f64>; 4] {
    let Some(covs) = covariances else {
        return *fallback;
    };
    // Per the Tikhonov invariant in `finalize_corner_covariance`, the
    // kernel-level Σ_c is guaranteed PD; `try_inverse → None` is
    // unreachable on production kernel output. The `info_matrices_well_
    // conditioned` check below provides an additional condition-number
    // safety net even when invertibility is guaranteed.
    let info: [Mat2<f64>; 4] = core::array::from_fn(|i| {
        debug_assert!(
            try_inverse_2x2(&covs[i]).is_some(),
            "Tikhonov invariant violated: per-corner Σ_c[{i}] is singular",
        );
        try_inverse_2x2(&covs[i]).unwrap_or_else(Mat2::identity)
    });
    if info_matrices_well_conditioned(&info) {
        info
    } else {
        *fallback
    }
}

/// Diagnostic d² compute for the disabled-gate branch. Only contributes to
/// the `bench-internals` telemetry SoA columns; on production builds it is
/// a no-op that returns sentinel NaNs (avoids 8 distortion projections per
/// tag on the legacy code path).
#[inline]
fn disabled_branch_diagnostics(
    intrinsics: &CameraIntrinsics,
    corners: &[[f64; 2]; 4],
    info_matrices: &[Mat2<f64>; 4],
    tag_size: f64,
    candidates: &[PoseMatrix; 2],
) -> BranchDiagnostics {
    #[cfg(feature = "bench-internals")]
    {
        let obj_pts = centered_tag_corners(tag_size);
        let (_, agg0) = per_corner_d2(intrinsics, corners, &obj_pts, info_matrices, &candidates[0]);
        let (_, agg1) = per_corner_d2(intrinsics, corners, &obj_pts, info_matrices, &candidates[1]);
        // The disabled-gate path uses lowest-reprojection-error selection
        // (`find_best_pose`), which on this code branch is the same call site
        // that picks `candidates[chosen_idx]`. Mirror that here so the
        // diagnostic `chosen_idx` reflects what actually shipped.
        let chosen_idx = u8::from(
            reprojection_error(intrinsics, corners, &obj_pts, &candidates[1])
                < reprojection_error(intrinsics, corners, &obj_pts, &candidates[0]),
        );
        BranchDiagnostics {
            primary_d2: agg0.min(agg1),
            alternate_d2: agg0.max(agg1),
            chosen_idx,
        }
    }
    #[cfg(not(feature = "bench-internals"))]
    {
        let _ = (intrinsics, corners, info_matrices, tag_size, candidates);
        BranchDiagnostics::empty()
    }
}

/// Solves the IPPE-Square problem.
/// Returns two possible poses ($R_a, t$) and ($R_b, t$) corresponding to the two minima of the PnP error function.
///
/// This uses an analytical approach derived from the homography Jacobian's SVD.
/// The second solution handles the "Necker reversal" ambiguity inherent in planar pose estimation.
///
/// **Input convention**: `h` is a *metric* homography that maps the canonical unit-square
/// source `(-1, -1), (1, -1), (1, 1), (-1, 1)` (scaled by `tag_size / 2` to physical
/// metres centred at the tag origin) to normalised image coordinates `[x_n, y_n, 1]^T`
/// (i.e. `K^{-1} · H_pixel · diag(2/L, 2/L, 1)` where `L = tag_size`).
///
/// **Output convention**: both returned poses are in the *camera-from-tag* frame
/// (tag plane at z=0, centred at origin, +x right / +y down for typical AprilTag /
/// ArUco corner orderings `[TL, TR, BR, BL]`).
pub(crate) fn solve_ippe_square(h: &Mat3<f64>) -> Option<[PoseMatrix; 2]> {
    if !mat_all_finite(h) {
        return None;
    }

    let h1 = h.col(0);
    let h2 = h.col(1);

    let a = h1.dot(h1);
    let b = h2.dot(h2);
    let c = h1.dot(h2);

    let trace = a + b;
    let delta = ((a - b).powi(2) + 4.0 * c * c).sqrt();

    let s1_sq = (trace + delta) * 0.5;
    let s2_sq = (trace - delta) * 0.5;
    let s1 = s1_sq.sqrt();
    let s2 = s2_sq.sqrt();

    if (s1 - s2).abs() < 1e-4 * s1 {
        let r1_norm = h1.norm();
        if r1_norm < 1e-12 {
            return None;
        }
        let r1 = h1.scale(1.0 / r1_norm);
        let r2_raw = h2 - r1.scale(h2.dot(r1));
        let r2_norm = r2_raw.norm();
        if r2_norm <= 1e-12 || !r2_norm.is_finite() {
            return None;
        }
        let r2 = r2_raw.scale(1.0 / r2_norm);
        let r3 = r1.cross(r2);
        let rot = Matrix::from_cols([r1, r2, r3]);

        let gamma = (s1 + s2) * 0.5;
        if gamma < 1e-8 {
            return None;
        }
        let t = h.col(2).scale(1.0 / gamma);
        let pose = PoseMatrix { r: rot, t };
        return Some([pose, pose]);
    }

    let v1 = if c.abs() > 1e-8 {
        normalize2(vec2(s1_sq - b, c))
    } else if a >= b {
        vec2(1.0, 0.0)
    } else {
        vec2(0.0, 1.0)
    };
    let v2 = vec2(-v1.0[1], v1.0[0]);

    let j_v1 = h1.scale(v1.0[0]) + h2.scale(v1.0[1]);
    let j_v2 = h1.scale(v2.0[0]) + h2.scale(v2.0[1]);

    if s1 < 1e-8 {
        return None;
    }
    let u1 = j_v1.scale(1.0 / s1);
    let u2 = j_v2.scale(1.0 / s2.max(1e-8));

    let r1_a = u1.scale(v1.0[0]) + u2.scale(v2.0[0]);
    let r2_a = u1.scale(v1.0[1]) + u2.scale(v2.0[1]);
    let r3_a = r1_a.cross(r2_a);
    let rot_a = Matrix::from_cols([r1_a, r2_a, r3_a]);

    let gamma = (s1 + s2) * 0.5;
    let t_a = h.col(2).scale(1.0 / gamma);
    let pose_a = PoseMatrix { r: rot_a, t: t_a };

    let n_a = rot_a.col(2);
    let n_b_raw = vec3(-n_a.0[0], -n_a.0[1], n_a.0[2]);
    let n_b = if n_b_raw.norm_sq() > 1e-8 {
        normalize3(n_b_raw)
    } else {
        vec3(0.0, 0.0, 1.0)
    };

    let h1_norm = normalize3(h1);
    let x_b_raw = h1_norm - n_b.scale(h1_norm.dot(n_b));
    let x_b = if x_b_raw.norm_sq() > 1e-8 {
        normalize3(x_b_raw)
    } else {
        let tangent = if n_b.0[0].abs() > 0.9 {
            vec3(0.0, 1.0, 0.0)
        } else {
            vec3(1.0, 0.0, 0.0)
        };
        normalize3(tangent.cross(n_b))
    };

    let y_b = n_b.cross(x_b);
    let rot_b = Matrix::from_cols([x_b, y_b, n_b]);
    let pose_b = PoseMatrix { r: rot_b, t: t_a };

    Some([pose_a, pose_b])
}

/// Returns the 4 tag corners in object space with origin at the geometric center of the tag.
/// Corner order: TL, TR, BR, BL (clockwise). All Z=0 (tag lies on the object plane).
pub(crate) fn centered_tag_corners(tag_size: f64) -> [Vec3<f64>; 4] {
    let h = tag_size * 0.5;
    [
        vec3(-h, -h, 0.0),
        vec3(h, -h, 0.0),
        vec3(h, h, 0.0),
        vec3(-h, h, 0.0),
    ]
}

/// Project a 3D camera-space point through the intrinsics (with distortion if present).
///
/// Returns `[u, v]` in pixel coordinates.
#[inline]
fn project_with_distortion(p_cam: &Vec3<f64>, intrinsics: &CameraIntrinsics) -> [f64; 2] {
    let z = p_cam.0[2].max(1e-4);
    let xn = p_cam.0[0] / z;
    let yn = p_cam.0[1] / z;
    intrinsics.distort_normalized(xn, yn)
}

/// Assemble the Huber-weighted normal equations `(JᵀWJ, JᵀWr)` for the 4-corner
/// reprojection problem at `pose`, plus the Huber cost at `pose`, shared by
/// `refine_pose_lm` and its gradient tests. Layout: ξ = [ωx, ωy, ωz, vx, vy, vz].
///
/// The returned cost is bit-identical to [`huber_cost`] evaluated at the same
/// pose (both route through the same clamped normalized projection), so the LM
/// can reuse it as the linearization-point cost without a redundant re-projection
/// — mirroring `pose_weighted::build_normal_equations`'s `(jtj, jtr, cost)` triple.
fn corner_normal_equations(
    intrinsics: &CameraIntrinsics,
    corners: &[[f64; 2]; 4],
    obj_pts: &[Vec3<f64>; 4],
    pose: &Pose,
    huber_delta: f64,
) -> (Mat6, Vec6, f64) {
    let m = pose.matrix();
    let mut ne = BodyFrameNormalEquations::new(&m.r);
    let mut cost = 0.0;
    for i in 0..4 {
        let pb = obj_pts[i];
        let p_cam = m.apply(&pb);
        // Behind-camera policy (deliberately differs from the board/weighted LMs,
        // which DROP such correspondences): a single tag has exactly four corners
        // we want to keep, so we clamp `z` and let the Huber weight softly reject
        // the resulting large residual rather than discard a corner and lose rank.
        // The board/weighted solvers see many points, so dropping a few invalid
        // projections there is both safe and cheaper.
        let z = p_cam.0[2].max(1e-4);
        let z_inv = 1.0 / z;
        let xn = p_cam.0[0] / z;
        let yn = p_cam.0[1] / z;

        // Distortion-aware projection + gradient (identity pass-through for
        // DistortionCoeffs::None); the body-frame Jacobian + accumulation live in
        // the shared `BodyFrameNormalEquations`. Scalar Huber weight → isotropic W.
        let ([u_est, v_est], du_dp, dv_dp) = projection_and_gradient(intrinsics, xn, yn, z_inv);
        let res_u = corners[i][0] - u_est;
        let res_v = corners[i][1] - v_est;

        // Huber IRLS weight on the 2-D geometric pixel distance.
        let r_norm = (res_u * res_u + res_v * res_v).sqrt();
        let w = if r_norm <= huber_delta {
            1.0
        } else {
            huber_delta / r_norm
        };

        // Huber cost at the linearization point (identical formula/order to
        // `huber_cost`, so the caller can skip a redundant re-projection).
        if r_norm <= huber_delta {
            cost += 0.5 * r_norm * r_norm;
        } else {
            cost += huber_delta * (r_norm - 0.5 * huber_delta);
        }

        ne.add(&pb, &du_dp, &dv_dp, res_u, res_v, &mat2(w, 0.0, 0.0, w));
    }
    let (jtj, jtr) = ne.finish();
    (jtj, jtr, cost)
}

/// Use a Manifold-Aware Trust-Region Levenberg-Marquardt solver to refine the pose.
///
/// This upgrades the classic LM recipe to a SOTA production solver with three key improvements:
///
/// 1. **Huber M-Estimator (IRLS):** Wraps the reprojection residual in a Huber loss to
///    dynamically down-weight corners with large errors (e.g. from motion blur or occlusion),
///    preventing a single bad corner from corrupting the entire solution.
///
/// 2. **Marquardt Diagonal Scaling:** Damps each parameter proportionally to its own curvature
///    via `D = diag(J^T W J)`, instead of a uniform identity matrix. This correctly handles the
///    scale mismatch between rotational (radians) and translational (meters) parameters.
///
/// 3. **Nielsen's Gain Ratio Control:** Evaluates step quality using the ratio of actual vs.
///    predicted cost reduction. Good steps shrink `lambda` aggressively (Gauss-Newton speed),
///    while bad steps grow it with doubling-`nu` backoff (gradient descent safety). This is
///    strictly superior to the heuristic `lambda *= 10 / 0.1` approach.
///
/// 4. **Distortion-Aware Jacobian:** When `intrinsics` carries a non-trivial distortion model,
///    the projection `P_cam → pixel` routes through the distortion map, and the analytic
///    chain-rule Jacobian `∂[u,v]/∂P_cam = diag(fx,fy) · J_dist · J_normalize` is used,
///    ensuring the solver converges to the correct distortion-compensated pose.
fn refine_pose_lm(
    intrinsics: &CameraIntrinsics,
    corners: &[[f64; 2]; 4],
    tag_size: f64,
    initial_pose: Pose,
    huber_delta_px: f64,
) -> Pose {
    let obj_pts = centered_tag_corners(tag_size);
    // Unweighted 4-corner Huber problem, refined by the shared Nielsen core. The
    // final `JᵀWJ` is unused (no covariance from the fallback path).
    let (pose, _) = nielsen_lm(initial_pose, &NielsenConfig::POSE, |p| {
        corner_normal_equations(intrinsics, corners, &obj_pts, p, huber_delta_px)
    });
    pose
}

/// Standalone total Huber robust cost over the four corner reprojection residuals.
///
/// The Huber function is quadratic for `|r| <= delta` (L2 regime) and linear beyond
/// (L1 regime), providing continuous differentiability at the transition point.
/// Uses distortion-aware projection when `intrinsics` carries a distortion model.
///
/// Retained as the **reference oracle** for the bit-identity test that guards the
/// cost returned by [`corner_normal_equations`] (which the shared Nielsen LM reuses
/// instead of a separate cost pass); not called on the production path.
#[cfg(test)]
fn huber_cost(
    intrinsics: &CameraIntrinsics,
    corners: &[[f64; 2]; 4],
    obj_pts: &[Vec3<f64>; 4],
    pose: &Pose,
    delta: f64,
) -> f64 {
    let mut cost = 0.0;
    let m = pose.matrix();
    for i in 0..4 {
        let p_cam = m.apply(&obj_pts[i]);
        let p = project_with_distortion(&p_cam, intrinsics);
        let r_u = corners[i][0] - p[0];
        let r_v = corners[i][1] - p[1];
        // Huber on the 2D geometric distance, consistent with the IRLS weight computation.
        let r_norm = (r_u * r_u + r_v * r_v).sqrt();
        if r_norm <= delta {
            cost += 0.5 * r_norm * r_norm;
        } else {
            cost += delta * (r_norm - 0.5 * delta);
        }
    }
    cost
}

/// Sum over the four corners of the squared pixel distance between `corners` and `obj_pts`
/// projected under `pose` (distortion included).
pub(crate) fn reprojection_error(
    intrinsics: &CameraIntrinsics,
    corners: &[[f64; 2]; 4],
    obj_pts: &[Vec3<f64>; 4],
    pose: &PoseMatrix,
) -> f64 {
    let mut err_sq = 0.0;
    for i in 0..4 {
        let p_cam = pose.apply(&obj_pts[i]);
        let p = project_with_distortion(&p_cam, intrinsics);
        err_sq += (p[0] - corners[i][0]).powi(2) + (p[1] - corners[i][1]).powi(2);
    }
    err_sq
}

/// Squared Mahalanobis distance for a 2D residual under a 2×2 information
/// matrix `Σ⁻¹`. Lifted from the inner LM accumulator so the consistency
/// gate stays numerically identical to what the solver weights against.
#[inline]
pub(crate) fn mahalanobis_d2(residual: [f64; 2], info: &Mat2<f64>) -> f64 {
    let r_u = residual[0];
    let r_v = residual[1];
    r_u * (info.get(0, 0) * r_u + info.get(0, 1) * r_v)
        + r_v * (info.get(1, 0) * r_u + info.get(1, 1) * r_v)
}

/// Mahalanobis–Huber robust kernel: from a 2-D residual and its information matrix,
/// return `(irls_weight, cost_contribution)` under a Huber loss with transition `k`
/// on the Mahalanobis distance `d = √(rᵀ·info·r)` — quadratic (`w=1`, `0.5·d²`) for
/// `d ≤ k`, linear (`w=k/d`, `k·(d−0.5·k)`) beyond. The single definition shared by
/// the weighted corner LM and the board LM, so their outlier handling cannot drift.
#[inline]
#[must_use]
pub(crate) fn mahalanobis_huber(residual: [f64; 2], info: &Mat2<f64>, k: f64) -> (f64, f64) {
    let d2 = mahalanobis_d2(residual, info);
    let d = d2.sqrt();
    if d <= k {
        (1.0, 0.5 * d2)
    } else {
        (k / d, k * (d - 0.5 * k))
    }
}

/// Per-corner and aggregate squared Mahalanobis distances for a candidate pose.
///
/// Returns `(per_corner, aggregate)` where each per-corner entry is `d²_i =
/// rᵢᵀ Σᵢ⁻¹ rᵢ` and `aggregate = Σ d²_i`. Residuals are taken in observed
/// (distorted) image space using `project_with_distortion` so the gate
/// matches the same noise model the LM solver fits.
#[inline]
pub(crate) fn per_corner_d2(
    intrinsics: &CameraIntrinsics,
    corners: &[[f64; 2]; 4],
    obj_pts: &[Vec3<f64>; 4],
    info_matrices: &[Mat2<f64>; 4],
    pose: &PoseMatrix,
) -> ([f64; 4], f64) {
    let mut per_corner = [0.0_f64; 4];
    let mut aggregate = 0.0_f64;
    for i in 0..4 {
        let p_cam = pose.apply(&obj_pts[i]);
        let p = project_with_distortion(&p_cam, intrinsics);
        let res = [corners[i][0] - p[0], corners[i][1] - p[1]];
        let d2 = mahalanobis_d2(res, &info_matrices[i]);
        per_corner[i] = d2;
        aggregate += d2;
    }
    (per_corner, aggregate)
}

/// Chi-squared upper-tail critical value `χ²_dof(1 - fpr)`. Only `dof ∈
/// {1, 2}` is supported (the only values used by the consistency gate);
/// `ConsistencyThresholds::from_fpr` already screens `fpr ∉ (0, 1)` so
/// this assumes a valid input.
#[inline]
#[must_use]
pub(crate) fn chi2_critical(fpr: f64, dof: u32) -> f64 {
    debug_assert!(
        0.0 < fpr && fpr < 1.0,
        "chi2_critical: fpr must lie in (0, 1)"
    );
    match dof {
        // χ²(1) ≡ Z²; Z = erfinv(1 - p) · √2.
        1 => {
            let z = std::f64::consts::SQRT_2 * erfinv(1.0 - fpr);
            z * z
        },
        // χ²(2) survival function is exp(-x/2), so the inverse is -2 ln(fpr).
        2 => -2.0 * fpr.ln(),
        _ => unreachable!("chi2_critical only supports dof ∈ {{1, 2}}"),
    }
}

/// Approximate inverse of the error function on `[-1, 1]`. Uses the
/// Winitzki rational expansion (max abs error ≈ 1.3e-3) which is easily
/// good enough to set χ² critical values — the gate's *threshold* is
/// itself only meaningful to within one decade of FPR.
#[inline]
fn erfinv(x: f64) -> f64 {
    let a = 0.147_f64;
    let ln1mx2 = (1.0 - x * x).ln();
    let term = 2.0 / (std::f64::consts::PI * a) + 0.5 * ln1mx2;
    let inner = (term * term - ln1mx2 / a).sqrt() - term;
    x.signum() * inner.sqrt()
}

fn find_best_pose(
    intrinsics: &CameraIntrinsics,
    corners: &[[f64; 2]; 4],
    tag_size: f64,
    candidates: &[PoseMatrix; 2],
) -> PoseMatrix {
    let obj_pts = centered_tag_corners(tag_size);

    let err0 = reprojection_error(intrinsics, corners, &obj_pts, &candidates[0]);
    let err1 = reprojection_error(intrinsics, corners, &obj_pts, &candidates[1]);

    // Choose the candidate with lower reprojection error.
    if err1 < err0 {
        candidates[1]
    } else {
        candidates[0]
    }
}

/// Diagnostics from the Mahalanobis-aware IPPE branch selector. The
/// `primary` branch is the lower-d² candidate; `alternate` is the other.
/// Ratio `alternate / primary` < 1 means the primary branch was wrong.
#[derive(Debug, Clone, Copy)]
pub(crate) struct BranchDiagnostics {
    pub primary_d2: f64,
    pub alternate_d2: f64,
    /// Index (0 or 1) of the IPPE candidate that was *actually* refined and
    /// returned to the caller — accounts for the alternate-branch swap rule.
    /// Sentinel `u8::MAX` ⇒ branch selection did not run.
    pub chosen_idx: u8,
}

impl BranchDiagnostics {
    /// Sentinel for paths that did not compute branch d² (IPPE failure or
    /// non-`bench-internals` builds with the gate disabled).
    #[inline]
    #[must_use]
    #[cfg_attr(feature = "bench-internals", allow(dead_code))]
    pub(crate) fn empty() -> Self {
        Self {
            primary_d2: f64::NAN,
            alternate_d2: f64::NAN,
            chosen_idx: u8::MAX,
        }
    }

    /// `alternate_d2 / primary_d2`. Returns `1.0` when the primary is
    /// degenerately small (avoids amplifying noise) and `NaN` when no d²
    /// was computed.
    #[inline]
    #[must_use]
    pub fn ratio(&self) -> f64 {
        if self.primary_d2 <= 1e-12 {
            return 1.0;
        }
        self.alternate_d2 / self.primary_d2
    }
}

/// IPPE branch selector with a Mahalanobis-aware safety net.
///
/// Ranking is by Mahalanobis aggregate d² under `info_matrices`. The caller
/// chooses what to pass: well-conditioned LM info matrices (anisotropic
/// Mahalanobis ranking — recovers branches whose residuals lie along
/// low-information directions) or the isotropic σ_gate fallback (which
/// reduces Mahalanobis to scaled Euclidean, matching the legacy
/// `find_best_pose` behavior). [`pick_selector_info`] makes that choice.
///
/// The flip rule still requires the alternate branch to be ≥ 2× better
/// AND below the χ²(2; fpr) threshold — both conditions guard against
/// flipping toward an alternate that is merely *less bad* than a
/// degenerate primary; that case is handled downstream by the consistency
/// gate rejecting both.
fn select_ippe_branch(
    intrinsics: &CameraIntrinsics,
    observed_corners: &[[f64; 2]; 4],
    info_matrices: &[Mat2<f64>; 4],
    tag_size: f64,
    candidates: &[PoseMatrix; 2],
    thresholds: ConsistencyThresholds,
) -> (PoseMatrix, BranchDiagnostics) {
    let obj_pts = centered_tag_corners(tag_size);

    let (_, agg0) = per_corner_d2(
        intrinsics,
        observed_corners,
        &obj_pts,
        info_matrices,
        &candidates[0],
    );
    let (_, agg1) = per_corner_d2(
        intrinsics,
        observed_corners,
        &obj_pts,
        info_matrices,
        &candidates[1],
    );

    let (primary_idx, primary_d2, alternate_d2) = if agg0 <= agg1 {
        (0_usize, agg0, agg1)
    } else {
        (1_usize, agg1, agg0)
    };

    let chosen = if alternate_d2 < primary_d2 * 0.5 && alternate_d2 < thresholds.aggregate {
        1 - primary_idx
    } else {
        primary_idx
    };

    (
        candidates[chosen],
        BranchDiagnostics {
            primary_d2,
            alternate_d2,
            chosen_idx: chosen as u8,
        },
    )
}

/// Verdict produced by the pose-consistency gate.
///
/// `accepted` is the only field consulted on the hot-path; the d² values
/// are surfaced for the bench-internals telemetry columns and the ROC
/// harness. `aggregate_d2` is the χ²(2) statistic across all four corners;
/// `max_corner_d2` is the worst single-corner χ²(1) statistic.
#[derive(Debug, Clone, Copy)]
pub(crate) struct ConsistencyVerdict {
    pub accepted: bool,
    pub aggregate_d2: f64,
    pub max_corner_d2: f64,
}

/// Final reprojection-consistency check. Two-prong χ² gate with a
/// branch-ratio escape clause:
///
/// - **Aggregate** (DOF = 8 obs − 6 fitted = 2): rejects poses whose total
///   reprojection error is inconsistent with the noise model.
/// - **Per-corner** (DOF = 1): catches single-corner contamination that
///   the aggregate would average over.
/// - **Branch-ratio escape** (`alternate_d2 / primary_d2 ≥
///   min_decisive_ratio`): bypasses the χ² test when the IPPE branch
///   selector had overwhelming evidence. The gate's purpose is catching
///   IPPE branch ambiguity (both candidates similar d²); when one branch
///   is decisively better, a high post-LM residual is more likely scene-
///   specific noise than a wrong branch, and nulling the pose is lossy.
///
/// `branch_d2_ratio` is `BranchDiagnostics::ratio()` from the IPPE branch
/// selector. Pass `f64::NAN` or any value `< thresholds.min_decisive_ratio`
/// when no branch context is available (e.g. the ROC test harness) to keep
/// only the χ² test active.
///
/// When `thresholds = None` the gate is disabled — accepts unconditionally
/// and skips the d² compute on production builds (NaN sentinels), keeping
/// telemetry-only d² behind `bench-internals`.
fn pose_consistency_check(
    intrinsics: &CameraIntrinsics,
    observed_corners: &[[f64; 2]; 4],
    info_matrices: &[Mat2<f64>; 4],
    tag_size: f64,
    refined_pose: &Pose,
    branch_d2_ratio: f64,
    thresholds: Option<ConsistencyThresholds>,
) -> ConsistencyVerdict {
    let Some(t) = thresholds else {
        // Disabled gate: skip 4 distortion projections in production
        // builds; keep them under bench-internals for telemetry.
        #[cfg(feature = "bench-internals")]
        {
            let obj_pts = centered_tag_corners(tag_size);
            let (per_corner, aggregate_d2) = per_corner_d2(
                intrinsics,
                observed_corners,
                &obj_pts,
                info_matrices,
                &refined_pose.matrix(),
            );
            return ConsistencyVerdict {
                accepted: true,
                aggregate_d2,
                max_corner_d2: per_corner.iter().copied().fold(0.0_f64, f64::max),
            };
        }
        #[cfg(not(feature = "bench-internals"))]
        {
            let _ = (
                intrinsics,
                observed_corners,
                info_matrices,
                tag_size,
                refined_pose,
            );
            return ConsistencyVerdict {
                accepted: true,
                aggregate_d2: f64::NAN,
                max_corner_d2: f64::NAN,
            };
        }
    };

    let obj_pts = centered_tag_corners(tag_size);
    let (per_corner, aggregate_d2) = per_corner_d2(
        intrinsics,
        observed_corners,
        &obj_pts,
        info_matrices,
        &refined_pose.matrix(),
    );
    let max_corner_d2 = per_corner.iter().copied().fold(0.0_f64, f64::max);
    let chi2_ok = aggregate_d2 <= t.aggregate && max_corner_d2 <= t.per_corner;
    // Branch-ratio escape: a finite ratio above the threshold bypasses the
    // χ² test. `is_finite()` is load-bearing: the ROC harness disables the
    // escape via `min_decisive_ratio = +∞`, and `+∞ >= +∞` is true — so we
    // need to filter +∞ explicitly. NaN propagates as `false` for free.
    let branch_decisive = branch_d2_ratio.is_finite() && branch_d2_ratio >= t.min_decisive_ratio;
    let accepted = chi2_ok || branch_decisive;

    ConsistencyVerdict {
        accepted,
        aggregate_d2,
        max_corner_d2,
    }
}

/// Bench/test hook around the private `pose_consistency_check`.
///
/// Returns `(accepted, aggregate_d2, max_corner_d2)`. Lets the ROC harness
/// exercise the gate with controlled noise without going through the full
/// pipeline, which is required for the realized-FPR acceptance assertion in
/// `regression_pose_consistency_roc`.
///
/// Disables the branch-ratio escape clause (`min_decisive_ratio = +∞`) so
/// the realized-FPR is purely a function of the χ²(2)/χ²(1) test — the
/// branch-ratio escape is meaningful only in the IPPE-driven pipeline and
/// would confound the ROC characterization the harness performs.
#[cfg(feature = "bench-internals")]
#[must_use]
pub fn bench_pose_consistency_d2(
    intrinsics: &CameraIntrinsics,
    observed_corners: &[[f64; 2]; 4],
    info_matrices: &[Mat2<f64>; 4],
    tag_size: f64,
    refined_pose: &Pose,
    fpr: f64,
) -> (bool, f64, f64) {
    let v = pose_consistency_check(
        intrinsics,
        observed_corners,
        info_matrices,
        tag_size,
        refined_pose,
        f64::NAN,
        ConsistencyThresholds::from_fpr(fpr, f64::INFINITY),
    );
    (v.accepted, v.aggregate_d2, v.max_corner_d2)
}

/// Refine poses for all valid candidates in the batch using the Structure of Arrays (SoA) layout.
///
/// This function operates only on the first `v` candidates in the batch, which must have been
/// partitioned such that all valid candidates are in the range `[0..v]`.
#[tracing::instrument(skip_all, name = "pipeline::pose_refinement")]
pub fn refine_poses_soa(
    batch: &mut DetectionBatch,
    v: usize,
    intrinsics: &CameraIntrinsics,
    tag_size: f64,
    img: Option<&ImageView>,
) {
    refine_poses_soa_with_config(
        batch,
        v,
        intrinsics,
        tag_size,
        img,
        &crate::config::DetectorConfig::default(),
        None,
    );
}

/// Refine poses for all valid candidates with explicit config for tuning parameters.
#[expect(
    clippy::too_many_lines,
    reason = "single SoA sweep over all candidates; the per-corner setup, solve, and covariance write-back belong together for cache locality"
)]
#[tracing::instrument(skip_all, name = "pipeline::pose_refinement")]
pub fn refine_poses_soa_with_config(
    batch: &mut DetectionBatch,
    v: usize,
    intrinsics: &CameraIntrinsics,
    tag_size: f64,
    img: Option<&ImageView>,
    config: &crate::config::DetectorConfig,
    edge_refine_dim: Option<usize>,
) {
    use rayon::prelude::*;

    // Hoist χ² thresholds out of the per-tag inner loop — they depend only
    // on `pose_consistency_fpr` and are constant for the frame.
    let thresholds = ConsistencyThresholds::from_fpr(
        config.pose_consistency_fpr,
        POSE_CONSISTENCY_MIN_DECISIVE_RATIO,
    );

    // Per-candidate work; takes plain references and returns a Copy tuple
    // so the rayon closure can write the SoA cells directly without
    // materialising a per-frame `Vec<TupleN>` outside the workspace arena.
    // Marked `#[inline]` so the call through the `for_each` closure stays
    // a direct call after monomorphisation — a closure-binding form was
    // opaque to LLVM and added measurable per-candidate overhead in the
    // pose microbenches.
    #[expect(
        clippy::inline_always,
        reason = "the measured per-candidate overhead documented above is exactly what forcing the inline removes"
    )]
    #[inline(always)]
    fn compute_one(
        intrinsics: &CameraIntrinsics,
        tag_size: f64,
        img: Option<&ImageView>,
        config: &crate::config::DetectorConfig,
        thresholds: Option<ConsistencyThresholds>,
        edge_refine_dim: Option<usize>,
        corners_row: &[Point2f; 4],
    ) -> (Option<[f32; 7]>, PoseDiagnostics) {
        let corners = [
            [f64::from(corners_row[0].x), f64::from(corners_row[0].y)],
            [f64::from(corners_row[1].x), f64::from(corners_row[1].y)],
            [f64::from(corners_row[2].x), f64::from(corners_row[2].y)],
            [f64::from(corners_row[3].x), f64::from(corners_row[3].y)],
        ];

        // The quad-stage covariances in `batch.corner_covariances` are per-corner
        // GN-residual uncertainties, far tighter than σ_n; the LM takes its weights
        // from the image (structure tensor) instead.
        let (pose_opt, _, mut diag) = estimate_tag_pose_with_diagnostics(
            intrinsics, &corners, tag_size, img, config, None, thresholds,
        );

        let pose_data = if let Some(mut pose) = pose_opt {
            // Opt-in: refine the corner pose against the decoded tag's model
            // edges (rotation) + re-anchor translation to the corners. The
            // refined pose is re-validated against the SAME consistency gate so
            // it can never weaken the false-positive-suppression guarantee that
            // accepted the corner pose, and the emitted diagnostics are refreshed
            // to describe the pose actually written to the batch.
            if let (true, Some(dim), Some(image)) =
                (config.pose_edge_refinement_enabled, edge_refine_dim, img)
                && let Some(refined) = crate::model_edge::refine_pose_model_edges(
                    intrinsics,
                    image,
                    dim,
                    config.marker_border(),
                    tag_size,
                    &pose,
                    &corners,
                )
            {
                let gate_info = isotropic_info_matrices(config.pose_consistency_gate_sigma_px);
                let v = pose_consistency_check(
                    intrinsics,
                    &corners,
                    &gate_info,
                    tag_size,
                    &refined,
                    f64::from(diag.branch_d2_ratio),
                    thresholds,
                );
                if v.accepted {
                    pose = refined;
                    diag.aggregate_d2 = v.aggregate_d2 as f32;
                    diag.max_corner_d2 = v.max_corner_d2 as f32;
                }
            }
            Some(pose.to_pose6d())
        } else {
            None
        };

        (pose_data, diag)
    }

    // Split the batch into disjoint per-column slices so each rayon worker
    // can write its target SoA cells directly (rayon's `Zip` proves the
    // per-index disjointness statically), eliminating the previous
    // per-frame `Vec<TupleN>` heap allocation that was drained sequentially
    // after the parallel map. Read-only inputs (`corners`) and write-only
    // outputs (`poses`, bench diagnostics) live on disjoint fields of `DetectionBatch`, so the
    // simultaneous shared/mutable borrows are sound under Rust's
    // disjoint-field rule.
    let corners_in = &batch.corners[..v];
    let poses_out = &mut batch.poses[..v];
    #[cfg(feature = "bench-internals")]
    let d2_out = &mut batch.pose_consistency_d2[..v];
    #[cfg(feature = "bench-internals")]
    let d2_max_out = &mut batch.pose_consistency_d2_max_corner[..v];
    #[cfg(feature = "bench-internals")]
    let branch_ratio_out = &mut batch.ippe_branch_d2_ratio[..v];
    #[cfg(feature = "bench-internals")]
    let outlier_idx_out = &mut batch.outlier_corner_idx[..v];

    // Rayon's `Zip` on `IndexedParallelIterator`s silently truncates to the
    // shortest input. A future off-by-one fix on any of these slices would
    // drop the last candidate's pose with no panic, so guard the contract
    // explicitly. Cheap: a few `debug_assert_eq!`s, only in debug builds.
    debug_assert_eq!(poses_out.len(), v);
    debug_assert_eq!(corners_in.len(), v);
    #[cfg(feature = "bench-internals")]
    {
        debug_assert_eq!(d2_out.len(), v);
        debug_assert_eq!(d2_max_out.len(), v);
        debug_assert_eq!(branch_ratio_out.len(), v);
        debug_assert_eq!(outlier_idx_out.len(), v);
    }

    #[cfg(feature = "bench-internals")]
    {
        poses_out
            .par_iter_mut()
            .zip(d2_out.par_iter_mut())
            .zip(d2_max_out.par_iter_mut())
            .zip(branch_ratio_out.par_iter_mut())
            .zip(outlier_idx_out.par_iter_mut())
            .zip(corners_in.par_iter())
            .for_each(
                |(((((pose_slot, d2_slot), d2_max_slot), branch_slot), outlier_slot), c_row)| {
                    let (pose_data, diag) = compute_one(
                        intrinsics,
                        tag_size,
                        img,
                        config,
                        thresholds,
                        edge_refine_dim,
                        c_row,
                    );
                    *pose_slot = if let Some(data) = pose_data {
                        Pose6D { data, padding: 0.0 }
                    } else {
                        Pose6D {
                            data: [0.0; 7],
                            padding: 0.0,
                        }
                    };
                    *d2_slot = diag.aggregate_d2;
                    *d2_max_slot = diag.max_corner_d2;
                    *branch_slot = diag.branch_d2_ratio;
                    *outlier_slot = diag.outlier_corner_idx;
                },
            );
    }
    #[cfg(not(feature = "bench-internals"))]
    {
        poses_out
            .par_iter_mut()
            .zip(corners_in.par_iter())
            .for_each(|(pose_slot, c_row)| {
                let (pose_data, _diag) = compute_one(
                    intrinsics,
                    tag_size,
                    img,
                    config,
                    thresholds,
                    edge_refine_dim,
                    c_row,
                );
                *pose_slot = if let Some(data) = pose_data {
                    Pose6D { data, padding: 0.0 }
                } else {
                    Pose6D {
                        data: [0.0; 7],
                        padding: 0.0,
                    }
                };
            });
    }
}

#[cfg(test)]
#[allow(clippy::expect_used, clippy::unwrap_used)]
mod tests {
    use super::*;
    use crate::linalg::{
        chol_inverse, mat3_trace, rotation_from_axis_angle, rotation_from_euler_xyz,
        rotation_from_scaled_axis,
    };
    use proptest::prelude::*;

    fn mat_max_abs<const R: usize, const C: usize>(m: &Matrix<f64, R, C>) -> f64 {
        let mut mx = 0.0_f64;
        for c in 0..C {
            for r in 0..R {
                mx = mx.max(m.get(r, c).abs());
            }
        }
        mx
    }

    fn mat_frobenius<const R: usize, const C: usize>(m: &Matrix<f64, R, C>) -> f64 {
        let mut sum = 0.0_f64;
        for c in 0..C {
            for r in 0..R {
                let v = m.get(r, c);
                sum += v * v;
            }
        }
        sum.sqrt()
    }

    fn vec_amax<const N: usize>(v: &Vector<f64, N>) -> f64 {
        v.0.iter().map(|x| x.abs()).fold(0.0_f64, f64::max)
    }

    fn cross_matrix(v: Vec3<f64>) -> Mat3<f64> {
        mat3(
            0.0, -v.0[2], v.0[1], v.0[2], 0.0, -v.0[0], -v.0[1], v.0[0], 0.0,
        )
    }

    fn quat_norm(q: &Quat<f64>) -> f64 {
        (q.w * q.w + q.x * q.x + q.y * q.y + q.z * q.z).sqrt()
    }

    // ── Nielsen-LM constant tuning diagnostic ────────────────────────────────
    // Sweeps the tunable `NielsenConfig` constants on a realistic noisy corner-LM
    // battery, reporting the accuracy/iteration trade so the shipped `POSE`
    // constants are an evidenced choice, not a guess. Iterations are counted via
    // the NE-closure (called once per trial), so no production signature changes.
    // Run: `cargo test -p locus-core nielsen_config_tuning_sweep -- --nocapture`.
    #[test]
    #[allow(
        clippy::cast_precision_loss,
        clippy::cast_sign_loss,
        clippy::cast_possible_truncation,
        clippy::too_many_lines
    )]
    fn nielsen_config_tuning_sweep() {
        // RNG / rotation-error / percentile helpers are shared at module scope
        // (`XRng`, `rot_err_deg`, `percentile`) — see the step-gate diagnostics.
        let intr = CameraIntrinsics::new(1400.0, 1400.0, 960.0, 540.0);
        let tag = 0.10;
        let obj = centered_tag_corners(tag);
        let geoms = [
            (0.4_f64, 0.0_f64, 10.0_f64),
            (0.8, 20.0, 40.0),
            (1.5, 30.0, 55.0),
        ];
        let noise = 0.2;

        // `shipped` is the func-tolerance default; the other rows sweep `func_tol`.
        // Accuracy is identical across all rows here because this easy battery is
        // noise-floored in rotation — the gate controls only iteration count (see
        // `NielsenConfig::POSE` docs and the `step_gate_*` diagnostics).
        let configs: [(&str, NielsenConfig); 4] = [
            ("shipped(func=1e-6)", NielsenConfig::POSE),
            (
                "func=1e-5",
                NielsenConfig {
                    func_tol: 1e-5,
                    ..NielsenConfig::POSE
                },
            ),
            (
                "func=1e-5,it=12",
                NielsenConfig {
                    max_iters: 12,
                    func_tol: 1e-5,
                    ..NielsenConfig::POSE
                },
            ),
            (
                "func=1e-8",
                NielsenConfig {
                    func_tol: 1e-8,
                    ..NielsenConfig::POSE
                },
            ),
        ];

        println!(
            "\n{:>20} | {:>9} | {:>9} | {:>9}",
            "config", "rot_p50", "rot_p99", "mean_it"
        );
        let baseline_p99 = std::cell::Cell::new(0.0_f64);
        for (name, cfg) in configs {
            let mut errs = Vec::new();
            let mut total_it = 0u64;
            let mut rng = XRng(0xA5A5_1234_9876_F00D);
            for &(depth, bearing_deg, tilt_deg) in &geoms {
                let rot = rotation_from_scaled_axis(vec3(tilt_deg.to_radians(), 0.0, 0.0));
                let gt = Pose::new(
                    rot,
                    vec3(depth * bearing_deg.to_radians().tan(), 0.0, depth),
                );
                let clean: [[f64; 2]; 4] = core::array::from_fn(|i| gt.project(&obj[i], &intr));
                for _ in 0..400 {
                    let mut corners = clean;
                    for c in &mut corners {
                        c[0] += noise * rng.normal();
                        c[1] += noise * rng.normal();
                    }
                    let axis = vec3(rng.normal(), rng.normal(), rng.normal());
                    let axis = if axis.norm() > 1e-9 {
                        normalize3(axis)
                    } else {
                        vec3(0.0, 0.0, 1.0)
                    };
                    let seed = Pose::new(
                        rotation_from_axis_angle(axis, 3f64.to_radians()) * gt.rotation_matrix(),
                        gt.translation()
                            + vec3(
                                0.01 * rng.normal(),
                                0.01 * rng.normal(),
                                0.01 * rng.normal(),
                            ),
                    );
                    let calls = std::cell::Cell::new(0u64);
                    let (refined, _) = nielsen_lm(seed, &cfg, |p| {
                        calls.set(calls.get() + 1);
                        corner_normal_equations(&intr, &corners, &obj, p, 1.5)
                    });
                    errs.push(rot_err_deg(
                        &refined.rotation_matrix(),
                        &gt.rotation_matrix(),
                    ));
                    total_it += calls.get().saturating_sub(1); // minus the initial build
                }
            }
            errs.sort_by(|a, b| a.partial_cmp(b).unwrap());
            let p99 = percentile(&errs, 0.99);
            if name.starts_with("shipped") {
                baseline_p99.set(p99);
            }
            println!(
                "{name:>20} | {:>9.4} | {:>9.4} | {:>9.2}",
                percentile(&errs, 0.50),
                p99,
                total_it as f64 / errs.len() as f64
            );
        }
        // Sanity: the sweep ran; the printed table is the deliverable.
        assert!(baseline_p99.get().is_finite());
    }

    // ── Step-gate investigation: L2 step gate vs function-tolerance ──────────
    // A faithful test-only copy of `nielsen_lm` whose Gate-2 (post-accept exit)
    // is parametrized, so we can measure — not assume — whether the mixed-unit
    // L2 step gate is unit-dependent and whether the func-tolerance swap is
    // accuracy-neutral. The loop body is byte-for-byte the production loop
    // (pose.rs) except the gate. Returns (pose, trial_ne_builds).
    #[derive(Clone, Copy)]
    enum Gate {
        L2(f64),      // ‖δ‖₂ < tol            (old, mixed-unit)
        FuncRel(f64), // actual/cost_pre < tol (Ceres function_tolerance — shipped)
        Never,        // never bind (reference / converged run)
    }

    #[allow(clippy::similar_names)]
    fn nielsen_lm_gated<NE>(
        initial_pose: Pose,
        cfg: &NielsenConfig,
        gate: Gate,
        normal_equations: NE,
    ) -> (Pose, u32)
    where
        NE: Fn(&Pose) -> (Mat6, Vec6, f64),
    {
        let mut pose = initial_pose;
        let mut lambda = cfg.lambda0;
        let mut nu = 2.0_f64;
        let (mut jtj, mut jtr, mut cost) = normal_equations(&pose);
        let mut chol_failures: u8 = 0;
        let mut trials: u32 = 0;

        for _ in 0..cfg.max_iters {
            if vec_amax(&jtr) < cfg.grad_tol {
                break; // grad gate
            }
            let d: Vec6 = Vector(core::array::from_fn(|k| {
                jtj.get(k, k).max(cfg.damping_floor)
            }));
            let mut damped = jtj;
            for k in 0..6 {
                let v = damped.get(k, k) + lambda * d.0[k];
                damped.set(k, k, v);
            }
            let Some(delta) = chol_solve_checked(&damped, jtr) else {
                chol_failures += 1;
                if chol_failures >= cfg.max_chol_failures {
                    break; // chol fail
                }
                lambda *= 10.0;
                nu = 2.0;
                continue;
            };
            chol_failures = 0;
            let new_pose = pose.retract(&delta);
            let (new_jtj, new_jtr, new_cost) = normal_equations(&new_pose);
            trials += 1;

            let rhs = Vector(core::array::from_fn(|k| {
                lambda * d.0[k] * delta.0[k] + jtr.0[k]
            }));
            let predicted = 0.5 * delta.dot(rhs);
            let actual = cost - new_cost;
            let rho = if predicted > 1e-12 {
                actual / predicted
            } else {
                0.0
            };

            if rho > 0.0 {
                // Gate metrics measured at the accepted step's linearization point
                // (pre-overwrite cost), matching the production semantics.
                let l2 = delta.norm();
                let rel_red = if cost > 0.0 { actual / cost } else { 0.0 };

                pose = new_pose;
                jtj = new_jtj;
                jtr = new_jtr;
                cost = new_cost;
                lambda *= (1.0 - (2.0 * rho - 1.0).powi(3)).max(1.0 / 3.0);
                nu = 2.0;

                let stop = match gate {
                    Gate::L2(t) => l2 < t,
                    Gate::FuncRel(f) => rel_red < f,
                    Gate::Never => false,
                };
                if stop {
                    break; // step/func gate
                }
            } else {
                lambda *= nu;
                nu *= 2.0;
            }
        }
        (pose, trials)
    }

    // Splitmix64 PRNG + geodesic rotation-angle helper, shared by the tuning sweep
    // and the step-gate diagnostics (one copy, no drift).
    struct XRng(u64);
    impl XRng {
        fn next(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        }
        fn unif(&mut self) -> f64 {
            (self.next() >> 11) as f64 / (1u64 << 53) as f64
        }
        fn normal(&mut self) -> f64 {
            let u1 = self.unif().max(1e-12);
            (-2.0 * u1.ln()).sqrt() * (core::f64::consts::TAU * self.unif()).cos()
        }
    }

    fn rot_err_deg(a: &Mat3<f64>, gt: &Mat3<f64>) -> f64 {
        ((mat3_trace(&(a.transpose() * *gt)) - 1.0) * 0.5)
            .clamp(-1.0, 1.0)
            .acos()
            .to_degrees()
    }

    // Percentile of a pre-sorted ascending slice (nearest-rank).
    #[allow(
        clippy::cast_precision_loss,
        clippy::cast_sign_loss,
        clippy::cast_possible_truncation
    )]
    fn percentile(sorted: &[f64], q: f64) -> f64 {
        sorted[((q * (sorted.len() - 1) as f64).round()) as usize]
    }

    // Unit-rescale invariance across translation scales spanning 1e4x.
    #[test]
    #[allow(
        clippy::cast_precision_loss,
        clippy::cast_sign_loss,
        clippy::cast_possible_truncation,
        clippy::too_many_lines
    )]
    fn step_gate_unit_rescale_invariance() {
        let intr = CameraIntrinsics::new(1400.0, 1400.0, 960.0, 540.0);
        // Reference geometry at tag = 0.10 (grazing-ish so rotation is non-trivial).
        let tref = 0.10_f64;
        let depth = 0.8_f64;
        let tilt = 45.0_f64.to_radians();
        let rot = rotation_from_scaled_axis(vec3(tilt, 0.0, 0.0));
        let noise = 0.2_f64;

        // scale factor k multiplies BOTH object points and translation → identical
        // pixels (up to fp reassociation); k ∈ [1e-2, 1e2] keeps the translation
        // curvature ≫ damping_floor so the floor never contaminates the trajectory.
        let scales = [1e-2_f64, 1e-1, 1.0, 1e1, 1e2];
        // Old (mixed-unit) vs new (function-tolerance) gate. The D/H-metric forms
        // were also tried but need per-geometry threshold calibration (they run to
        // max_iters at 1e-6), so `FuncRel` is the shipped choice — see POSE docs.
        let gates: [(&str, Gate); 2] = [
            ("L2(1e-7)", Gate::L2(1e-7)),
            ("FuncRel(1e-6)", Gate::FuncRel(1e-6)),
        ];

        println!("\n== EXPERIMENT 1: unit-rescale invariance (150 trials/cell) ==");
        // Per-gate: mean-iters and rotGT-p99 at each scale, to assert scale-(in)variance.
        let mut summary: Vec<(&str, Vec<f64>, Vec<f64>)> = Vec::new();
        for (gname, gate) in gates {
            println!("\n  gate = {gname}");
            println!(
                "  {:>10} | {:>10} | {:>10} | {:>9}",
                "scale k", "rot_p50", "rot_p99", "mean_it"
            );
            let mut iters_per_scale = Vec::new();
            let mut p99_per_scale = Vec::new();
            for &k in &scales {
                let tag = tref * k;
                let obj = centered_tag_corners(tag);
                let gt = Pose::new(rot, vec3(0.0, 0.0, depth * k));
                let clean: [[f64; 2]; 4] = core::array::from_fn(|i| gt.project(&obj[i], &intr));
                // Fresh identical RNG per cell → identical pixel noise & rotation
                // seed across scales; translation seed perturb scales with k.
                let mut rng = XRng(0xDEAD_BEEF_1234_5678);
                let mut errs = Vec::new();
                let mut it_total = 0u64;
                for _ in 0..150 {
                    let mut corners = clean;
                    for c in &mut corners {
                        c[0] += noise * rng.normal();
                        c[1] += noise * rng.normal();
                    }
                    let axis = vec3(rng.normal(), rng.normal(), rng.normal());
                    let axis = if axis.norm() > 1e-9 {
                        normalize3(axis)
                    } else {
                        vec3(0.0, 0.0, 1.0)
                    };
                    let seed = Pose::new(
                        rotation_from_axis_angle(axis, 3f64.to_radians()) * gt.rotation_matrix(),
                        gt.translation()
                            + vec3(
                                0.02 * rng.normal(),
                                0.02 * rng.normal(),
                                0.02 * rng.normal(),
                            )
                            .scale(k),
                    );
                    let (refined, it) = nielsen_lm_gated(seed, &NielsenConfig::POSE, gate, |p| {
                        corner_normal_equations(&intr, &corners, &obj, p, 1.5)
                    });
                    errs.push(rot_err_deg(
                        &refined.rotation_matrix(),
                        &gt.rotation_matrix(),
                    ));
                    it_total += u64::from(it);
                }
                errs.sort_by(|a, b| a.partial_cmp(b).unwrap());
                let mean_it = it_total as f64 / errs.len() as f64;
                println!(
                    "  {k:>10.0e} | {:>10.5} | {:>10.5} | {mean_it:>9.2}",
                    percentile(&errs, 0.50),
                    percentile(&errs, 0.99)
                );
                iters_per_scale.push(mean_it);
                p99_per_scale.push(percentile(&errs, 0.99));
            }
            summary.push((gname, iters_per_scale, p99_per_scale));
        }

        let spread = |v: &[f64]| {
            v.iter().copied().fold(f64::MIN, f64::max) - v.iter().copied().fold(f64::MAX, f64::min)
        };
        let (_, l2_it, l2_p99) = &summary[0];
        let (_, fr_it, fr_p99) = &summary[1];
        // (1) The mixed-unit L2 gate's iteration count IS scale-dependent…
        assert!(
            spread(l2_it) > 1.0,
            "L2 iters should drift with scale, got spread {:.3}",
            spread(l2_it)
        );
        // (2) …while the function-tolerance gate is scale-invariant (identical iters).
        assert!(
            spread(fr_it) < 0.01,
            "FuncRel iters must be scale-invariant, got spread {:.4}",
            spread(fr_it)
        );
        // (3) Accuracy is gate- and scale-neutral: both gates match across all scales.
        // Bound is 1e-4° — decisive (a real gate/scale accuracy effect would be
        // orders larger, ≳1e-2°) without pinning to the fp-reassociation floor.
        assert!(
            spread(l2_p99) < 1e-4 && spread(fr_p99) < 1e-4,
            "rotation p99 must be scale-invariant (L2 {:.2e}, FuncRel {:.2e})",
            spread(l2_p99),
            spread(fr_p99)
        );
        for (a, b) in l2_p99.iter().zip(fr_p99.iter()) {
            assert!(
                (a - b).abs() < 1e-4,
                "gate must not change rotation accuracy: {a:.6} vs {b:.6}"
            );
        }
    }

    // A board-scale multi-point isotropic-Huber NE, generalizing
    // `corner_normal_equations` to N coplanar points (Huber/accumulation identical).
    fn multipoint_normal_equations(
        intrinsics: &CameraIntrinsics,
        obs: &[[f64; 2]],
        obj: &[Vec3<f64>],
        pose: &Pose,
        huber_delta: f64,
    ) -> (Mat6, Vec6, f64) {
        let m = pose.matrix();
        let mut ne = BodyFrameNormalEquations::new(&m.r);
        let mut cost = 0.0;
        for (ob, pb) in obs.iter().zip(obj.iter()) {
            let p_cam = m.apply(pb);
            let z = p_cam.0[2].max(1e-4);
            let z_inv = 1.0 / z;
            let ([u_est, v_est], du_dp, dv_dp) =
                projection_and_gradient(intrinsics, p_cam.0[0] / z, p_cam.0[1] / z, z_inv);
            let res_u = ob[0] - u_est;
            let res_v = ob[1] - v_est;
            let r_norm = (res_u * res_u + res_v * res_v).sqrt();
            let w = if r_norm <= huber_delta {
                1.0
            } else {
                huber_delta / r_norm
            };
            if r_norm <= huber_delta {
                cost += 0.5 * r_norm * r_norm;
            } else {
                cost += huber_delta * (r_norm - 0.5 * huber_delta);
            }
            ne.add(pb, &du_dp, &dv_dp, res_u, res_v, &mat2(w, 0.0, 0.0, w));
        }
        let (jtj, jtr) = ne.finish();
        (jtj, jtr, cost)
    }

    // Confirms function-tolerance convergence is robust on a coplanar board with gross outliers.
    #[test]
    #[allow(
        clippy::cast_precision_loss,
        clippy::cast_sign_loss,
        clippy::cast_possible_truncation,
        clippy::too_many_lines
    )]
    fn step_gate_board_battery() {
        let intr = CameraIntrinsics::new(1400.0, 1400.0, 960.0, 540.0);
        // 6×6 coplanar grid spanning a 0.30 m board, centred about the body origin.
        let mut obj = Vec::new();
        for gy in 0..6 {
            for gx in 0..6 {
                let x = (f64::from(gx) - 2.5) * 0.06;
                let y = (f64::from(gy) - 2.5) * 0.06;
                obj.push(vec3(x, y, 0.0));
            }
        }
        let rot = rotation_from_scaled_axis(vec3(50.0_f64.to_radians(), 0.0, 0.0));
        let gt = Pose::new(rot, vec3(0.05, 0.0, 0.7));
        let clean: Vec<[f64; 2]> = obj.iter().map(|p| gt.project(p, &intr)).collect();
        let noise = 0.3_f64;

        // Reference: far tighter than any gate; the board pose is fully converged
        // by ~20 iters, so a 60-iter / 1e-13-grad cap is exact for the deviation.
        let ref_cfg = NielsenConfig {
            max_iters: 60,
            grad_tol: 1e-13,
            ..NielsenConfig::POSE
        };

        // Trial-outer: the converged reference is computed ONCE per trial and shared
        // by both gates (no per-gate recompute).
        let mut rng = XRng(0xB0A4_D123_4567_89AB);
        let (mut l2_gt, mut l2_it) = (Vec::new(), 0u64);
        let (mut fr_gt, mut fr_dev, mut fr_it) = (Vec::new(), Vec::new(), 0u64);
        let mut ref_gt = Vec::new();
        for _ in 0..200 {
            let mut obs: Vec<[f64; 2]> = clean
                .iter()
                .map(|c| [c[0] + noise * rng.normal(), c[1] + noise * rng.normal()])
                .collect();
            // Inject two gross outliers (±40 px) to inflate the robust cost and
            // exercise the high-residual exit regime (indices vary per trial).
            let o0 = (rng.unif() * 36.0) as usize;
            let o1 = (rng.unif() * 36.0) as usize;
            obs[o0][0] += 40.0;
            obs[o1][1] -= 40.0;
            let axis = vec3(rng.normal(), rng.normal(), rng.normal());
            let axis = if axis.norm() > 1e-9 {
                normalize3(axis)
            } else {
                vec3(0.0, 0.0, 1.0)
            };
            let seed = Pose::new(
                rotation_from_axis_angle(axis, 4f64.to_radians()) * gt.rotation_matrix(),
                gt.translation()
                    + vec3(
                        0.02 * rng.normal(),
                        0.02 * rng.normal(),
                        0.03 * rng.normal(),
                    ),
            );
            let ne = |p: &Pose| multipoint_normal_equations(&intr, &obs, &obj, p, 1.5);
            let (converged, _) = nielsen_lm_gated(seed, &ref_cfg, Gate::Never, ne);
            let (l2_pose, it_l2) = nielsen_lm_gated(seed, &NielsenConfig::POSE, Gate::L2(1e-7), ne);
            let (fr_pose, it_fr) =
                nielsen_lm_gated(seed, &NielsenConfig::POSE, Gate::FuncRel(1e-6), ne);
            ref_gt.push(rot_err_deg(
                &converged.rotation_matrix(),
                &gt.rotation_matrix(),
            ));
            l2_gt.push(rot_err_deg(
                &l2_pose.rotation_matrix(),
                &gt.rotation_matrix(),
            ));
            l2_it += u64::from(it_l2);
            fr_gt.push(rot_err_deg(
                &fr_pose.rotation_matrix(),
                &gt.rotation_matrix(),
            ));
            fr_dev.push(rot_err_deg(
                &fr_pose.rotation_matrix(),
                &converged.rotation_matrix(),
            ));
            fr_it += u64::from(it_fr);
        }
        let sorted = |mut v: Vec<f64>| {
            v.sort_by(|a, b| a.partial_cmp(b).unwrap());
            v
        };
        let (l2_gt, fr_gt, fr_dev, ref_gt) =
            (sorted(l2_gt), sorted(fr_gt), sorted(fr_dev), sorted(ref_gt));
        let n = ref_gt.len() as f64;
        let (l2_gt99, fr_gt99, fr_dev99, ref_gt99) = (
            percentile(&l2_gt, 0.99),
            percentile(&fr_gt, 0.99),
            percentile(&fr_dev, 0.99),
            percentile(&ref_gt, 0.99),
        );
        println!("\n== EXPERIMENT 3: board (36 pts, 2 outliers) battery ==");
        println!(
            "  {:>18} | {:>9} | {:>11} | {:>7}",
            "gate", "rotGT_p99", "dev_ref_p99", "mean_it"
        );
        println!(
            "  {:>18} | {l2_gt99:>9.5} | {:>11} | {:>7.2}",
            "L2(1e-7) old",
            "-",
            l2_it as f64 / n
        );
        println!(
            "  {:>18} | {fr_gt99:>9.5} | {fr_dev99:>11.2e} | {:>7.2}",
            "FuncRel(1e-6) new",
            fr_it as f64 / n
        );
        println!(
            "  {:>18} | {ref_gt99:>9.5} | {:>11} | {:>7}",
            "reference", "-", "60"
        );
        // Regression guard: even with gross outliers the new gate reaches the
        // converged (robust) rotation (p99 deviation ≪ the real corner-noise floor)
        // and matches the reference's GT accuracy on the wide-baseline board regime.
        assert!(
            fr_dev99 < 5e-3,
            "FuncRel board rotation p99 deviates {fr_dev99:.2e}° from converged"
        );
        assert!(
            (fr_gt99 - ref_gt99).abs() < 5e-3,
            "FuncRel board GT p99 {fr_gt99:.5} vs reference {ref_gt99:.5}"
        );
    }

    // The corner-LM normal equations must satisfy `jtr = -∂cost/∂ξ` for the LM
    // step `δ = (JᵀWJ)⁻¹ jtr` to be a descent direction (identical convention to
    // the weighted LM's `test_weighted_jacobian_matches_finite_difference`). A
    // sign error in any row flips `jtr[k]` vs the true gradient → relative_err ≈ 2.
    #[test]
    fn corner_normal_equations_gradient_is_descent() {
        let intrinsics = CameraIntrinsics::new(600.0, 600.0, 320.0, 240.0);
        let rot = rotation_from_scaled_axis(vec3(0.2, -0.15, 0.1));
        let pose = Pose::new(rot, vec3(0.15, 0.12, 0.5));
        let obj_pts = centered_tag_corners(0.04);
        // Non-zero residuals so the gradient exposes a sign error.
        let mut corners: [[f64; 2]; 4] =
            core::array::from_fn(|i| pose.project(&obj_pts[i], &intrinsics));
        corners[0][0] += 3.0;
        corners[0][1] -= 2.0;
        corners[1][0] -= 1.5;
        corners[2][1] += 1.2;
        let huber = 1e9; // pure L2 so cost is smooth for the finite difference

        let (_jtj, jtr, cost) =
            corner_normal_equations(&intrinsics, &corners, &obj_pts, &pose, huber);
        // The returned cost must be bit-identical to a standalone `huber_cost` at
        // the same pose, since the LM reuses it as the linearization-point cost.
        // Compare raw bits: this is an exact-equality contract, not an approximation.
        assert_eq!(
            cost.to_bits(),
            huber_cost(&intrinsics, &corners, &obj_pts, &pose, huber).to_bits()
        );
        let eps = 1e-6;
        for dof in 0..6 {
            let mut dp = zeros_vec();
            dp.0[dof] = eps;
            let cf = huber_cost(&intrinsics, &corners, &obj_pts, &pose.retract(&dp), huber);
            dp.0[dof] = -eps;
            let cb = huber_cost(&intrinsics, &corners, &obj_pts, &pose.retract(&dp), huber);
            let num_grad = (cf - cb) / (2.0 * eps);
            let scale = jtr.0[dof].abs().max(num_grad.abs()).max(1.0);
            let rel = (jtr.0[dof] + num_grad).abs() / scale;
            assert!(
                rel < 1e-3,
                "DOF {dof}: jtr={:.4} -grad={:.4} rel={rel:.3}",
                jtr.0[dof],
                -num_grad
            );
        }
    }

    // Demonstrates the sign fix: with the pre-fix (negated) rotation rows the
    // trust region rejected every rotation step, so `refine_pose_lm` returned the
    // init rotation. With the corrected rows it converges to the true rotation
    // from a perturbed init. (Would fail before the fix; passes after.)
    #[test]
    fn refine_pose_lm_recovers_rotation() {
        let intrinsics = CameraIntrinsics::new(700.0, 700.0, 320.0, 240.0);
        let true_rot = rotation_from_scaled_axis(vec3(0.25, -0.18, 0.12));
        let true_pose = Pose::new(true_rot, vec3(0.03, -0.02, 0.6));
        let obj_pts = centered_tag_corners(0.05);
        let corners: [[f64; 2]; 4] =
            core::array::from_fn(|i| true_pose.project(&obj_pts[i], &intrinsics));

        // Perturb the init rotation by ~5° and translation slightly.
        let perturbed_rot = rotation_from_scaled_axis(vec3(0.06, 0.05, -0.04)) * true_rot;
        let init = Pose::new(perturbed_rot, vec3(0.05, 0.0, 0.62));

        let refined = refine_pose_lm(&intrinsics, &corners, 0.05, init, 1.5);

        let ang = |a: &Mat3<f64>, b: &Mat3<f64>| {
            ((mat3_trace(&(a.transpose() * *b)) - 1.0) * 0.5)
                .clamp(-1.0, 1.0)
                .acos()
        };
        let init_err = ang(&init.rotation_matrix(), &true_rot);
        let refined_err = ang(&refined.rotation_matrix(), &true_rot);
        assert!(
            refined_err < 0.1 * init_err,
            "rotation not refined: init_err={init_err:.4} refined_err={refined_err:.4}"
        );
    }

    // The rotation-Jacobian fix makes the fallback LM actually move rotation, so a
    // rank-deficient corner configuration now drives the Hessian singular along the
    // rotation DOFs. The Cholesky-failure / λ-backoff path must keep the solver
    // bounded — it must never emit a NaN/∞ pose (which would poison downstream PnP
    // and any covariance extraction). Guards the now-active path against degenerate
    // inputs reachable through `estimate_tag_pose(corners, None)`.
    #[test]
    fn refine_pose_lm_stays_finite_on_degenerate_corners() {
        let intrinsics = CameraIntrinsics::new(600.0, 600.0, 320.0, 240.0);
        let init = Pose::new(Mat3::identity(), vec3(0.0, 0.0, 0.5));

        let finite = |p: &Pose| {
            crate::linalg::vec_all_finite(&p.translation()) && mat_all_finite(&p.rotation_matrix())
        };

        // Case 1: all four corners coincident (zero-area quad, fully rank-deficient).
        let coincident = [[300.0, 250.0]; 4];
        let r1 = refine_pose_lm(&intrinsics, &coincident, 0.05, init, 1.5);
        assert!(
            finite(&r1),
            "coincident-corner refine produced a non-finite pose"
        );

        // Case 2: four collinear corners (rank-1 spatial support → rotation DOFs
        // about the line are unobservable).
        let collinear = [
            [100.0, 250.0],
            [200.0, 250.0],
            [300.0, 250.0],
            [400.0, 250.0],
        ];
        let r2 = refine_pose_lm(&intrinsics, &collinear, 0.05, init, 1.5);
        assert!(
            finite(&r2),
            "collinear-corner refine produced a non-finite pose"
        );
    }

    // `Pose::adjoint` must satisfy the defining identity relating the body-frame
    // (right) and camera-frame (left) tangents: `exp(Ad_T·δ)·T = T·exp(δ)`. We
    // verify it by comparing the right retract `T·exp(δ)` against the explicit
    // left update `exp(Ad_T·δ)·T` for a small twist (agreement to O(δ²)).
    #[test]
    fn adjoint_relates_body_and_camera_tangents() {
        let r = rotation_from_scaled_axis(vec3(0.3, -0.2, 0.15));
        let pose = Pose::new(r, vec3(0.12, -0.05, 0.7));
        let delta_body = Vector([2e-4, -1.5e-4, 3e-4, 1e-4, -2e-4, 1.5e-4]);

        // Right: T·exp(δ_body).
        let right = pose.retract(&delta_body);

        // Left: exp(Ad_T·δ_body)·T, built explicitly (rotation on the left, its
        // translation part added, matching the SE(3) left perturbation to O(δ²)).
        let delta_cam = pose.adjoint() * delta_body;
        let rot_l = rotation_from_scaled_axis(vec3(delta_cam.0[0], delta_cam.0[1], delta_cam.0[2]));
        let t_l = vec3(delta_cam.0[3], delta_cam.0[4], delta_cam.0[5]);
        let left = Pose::new(
            rot_l * pose.rotation_matrix(),
            rot_l * pose.translation() + t_l,
        );

        let r_diff = mat_max_abs(&(right.rotation_matrix() - left.rotation_matrix()));
        assert!(r_diff < 1e-7, "rotation mismatch: {r_diff}");
        assert!(
            (right.translation() - left.translation()).norm() < 1e-7,
            "translation mismatch: {}",
            (right.translation() - left.translation()).norm()
        );
    }

    // `add_along` is `add` with the rank-1 weight `W = w·n nᵀ`, up to rounding.
    #[test]
    fn add_along_is_add_with_the_rank_one_weight() {
        let r = rotation_from_scaled_axis(vec3(0.2, 0.5, -0.3));
        let (mut full, mut along) = (
            BodyFrameNormalEquations::new(&r),
            BodyFrameNormalEquations::new(&r),
        );
        for k in 0..32 {
            let s = f64::from(k);
            let pb = vec3((0.7 * s).sin(), (1.3 * s).cos(), 0.0).scale(0.05);
            let du = vec3(900.0 + s, 0.3 * s, -250.0 + 2.0 * s);
            let dv = vec3(-0.2 * s, 880.0 - s, 310.0 - s);
            let (sin, cos) = (0.37 * s).sin_cos();
            let n = [cos, sin];
            let (res_u, res_v) = ((0.9 * s).sin(), (0.4 * s).cos());
            let w = 0.25 + 0.02 * s;
            let res = n[0] * res_u + n[1] * res_v;
            let wm = mat2(n[0] * n[0], n[0] * n[1], n[0] * n[1], n[1] * n[1]).scale(w);
            full.add(&pb, &du, &dv, res_u, res_v, &wm);
            along.add_along(&pb, &du, &dv, n, res, w);
        }
        let ((jtj_a, jtr_a), (jtj_b, jtr_b)) = (full.finish(), along.finish());
        assert!(mat_frobenius(&(jtj_a - jtj_b)) <= 1e-13 * mat_frobenius(&jtj_a));
        assert!((jtr_a - jtr_b).norm() <= 1e-13 * jtr_a.norm());
    }

    // `Pose::adjoint` is `helicoid`'s, the one the covariance reframes apply. Pin it to the
    // closed form for this crate's rotation-first tangent, `[[R, 0], [[t]_× R, R]]`, and the
    // reframe to the dense `Ad Σ Adᵀ`: a different tangent order or perturbation side in a
    // `helicoid` release fails here, where the round trip below cannot see it.
    #[test]
    fn adjoint_is_the_rotation_first_closed_form() {
        let r = rotation_from_scaled_axis(vec3(0.3, -0.2, 0.15));
        let t = vec3(0.12, -0.05, 0.7);
        let pose = Pose::new(r, t);
        let (r, t) = (pose.rotation_matrix(), pose.translation());

        let mut want: Mat6 = zeros_mat();
        let tx_r = cross_matrix(t) * r;
        for row in 0..3 {
            for col in 0..3 {
                want.set(row, col, r.get(row, col));
                want.set(row + 3, col, tx_r.get(row, col));
                want.set(row + 3, col + 3, r.get(row, col));
            }
        }
        let ad = pose.adjoint();
        assert!(mat_max_abs(&(ad - want)) < 1e-15, "{ad:?}\nvs\n{want:?}");

        let a: Mat6 = Matrix::from_cols(core::array::from_fn(|j| {
            Vector(core::array::from_fn(|i| {
                ((i * 7 + j * 3) % 11) as f64 - 5.0
            }))
        }));
        let cov = a * a.transpose() + Mat6::identity();
        let cov_rows: [[f64; 6]; 6] =
            core::array::from_fn(|i| core::array::from_fn(|j| cov.get(i, j)));
        let dense = want * cov * want.transpose();
        let dense_max = mat_max_abs(&dense);
        let got = pose.covariance_body_to_camera(&cov_rows);
        for (i, row) in got.iter().enumerate() {
            for (j, &val) in row.iter().enumerate() {
                assert!(
                    (val - dense.get(i, j)).abs() < 1e-12 * dense_max,
                    "({i},{j}): {val} vs {}",
                    dense.get(i, j)
                );
            }
        }
    }

    // Reframing a covariance camera→body→camera must be the identity (the two
    // adjoint maps are exact inverses), and a body-frame covariance built from a
    // real (body-frame) Hessian must reframe to a valid camera-frame one.
    #[test]
    #[allow(clippy::needless_range_loop)]
    fn covariance_reframe_roundtrips() {
        let r = rotation_from_scaled_axis(vec3(-0.25, 0.1, 0.4));
        let pose = Pose::new(r, vec3(-0.08, 0.2, 0.55));

        // A representative SPD covariance (body frame).
        let intrinsics = CameraIntrinsics::new(700.0, 700.0, 320.0, 240.0);
        let obj_pts = centered_tag_corners(0.05);
        let corners: [[f64; 2]; 4] =
            core::array::from_fn(|i| pose.project(&obj_pts[i], &intrinsics));
        let (jtj, _, _) = corner_normal_equations(&intrinsics, &corners, &obj_pts, &pose, 1e9);
        let cov_body_m = chol_inverse(&jtj).expect("SPD Hessian invertible");
        let cov_body: [[f64; 6]; 6] =
            core::array::from_fn(|i| core::array::from_fn(|j| cov_body_m.get(i, j)));

        let cov_cam = pose.covariance_body_to_camera(&cov_body);
        let back = pose.covariance_camera_to_body(&cov_cam);
        for i in 0..6 {
            for j in 0..6 {
                assert!(
                    (back[i][j] - cov_body[i][j]).abs() < 1e-9,
                    "roundtrip mismatch at ({i},{j}): {} vs {}",
                    back[i][j],
                    cov_body[i][j]
                );
            }
        }

        // The camera-frame covariance is a different matrix (frames differ) but
        // stays symmetric.
        for i in 0..6 {
            for j in 0..6 {
                assert!((cov_cam[i][j] - cov_cam[j][i]).abs() < 1e-12);
            }
        }
    }

    // The packed layout is `[tx, ty, tz, qw, qx, qy, qz]`: a quarter turn about z puts
    // `cos 45°` at index 3 and `sin 45°` at index 6, and reading the row back gives the pose.
    #[test]
    fn pose6d_is_translation_then_scalar_first_quaternion() {
        let r = rotation_from_scaled_axis(vec3(0.0, 0.0, core::f64::consts::FRAC_PI_2));
        let pose = Pose::new(r, vec3(0.1, -0.2, 0.9));
        let d = pose.to_pose6d();
        let h = core::f32::consts::FRAC_1_SQRT_2;
        let want = [0.1, -0.2, 0.9, h, 0.0, 0.0, h];
        for (got, want) in d.iter().zip(want) {
            assert!((got.abs() - want.abs()).abs() < 1e-6, "{d:?}");
        }
        assert!(
            d[3] * d[6] > 0.0,
            "qw and qz share a sign for +90° about z: {d:?}"
        );
        let back = Pose::try_from_pose6d(&d).expect("a row with tz > 0 holds a pose");
        assert!(mat_max_abs(&(back.rotation_matrix() - r)) < 1e-6);
    }

    // `q` and `−q` are one rotation: the row carries the `qw ≥ 0` one whichever the pose
    // stores, so the same rotation always packs to the same row.
    #[test]
    fn pose6d_quaternion_is_in_the_nonnegative_hemisphere() {
        let t = vec3(0.1, -0.2, 0.9);
        let q = quat_from_so3(rotation_from_euler_xyz(0.4, -1.1, 2.9));
        let neg = Quat {
            w: -q.w,
            x: -q.x,
            y: -q.y,
            z: -q.z,
        };
        let (a, b) = (
            Pose::from_quaternion(&q, t).to_pose6d(),
            Pose::from_quaternion(&neg, t).to_pose6d(),
        );
        assert!(a[3] >= 0.0, "{a:?}");
        assert_eq!(a.map(f32::to_bits), b.map(f32::to_bits));
    }

    // `tz > 0` marks a row as holding a pose; a row without one — the all-zero row of a
    // rejected pose, a translation-only row, a non-finite quaternion — reads as `None`
    // instead of reaching the quaternion normalization (a debug-build panic on zero).
    #[test]
    fn pose6d_without_a_pose_reads_as_none() {
        let rows = [
            [0.0; 7],
            [0.1, 0.2, 1.0, 0.0, 0.0, 0.0, 0.0],
            [0.1, 0.2, -1.0, 1.0, 0.0, 0.0, 0.0],
            [0.1, 0.2, f32::NAN, 1.0, 0.0, 0.0, 0.0],
            [0.1, 0.2, 1.0, f32::NAN, 0.0, 0.0, 0.0],
            [0.1, 0.2, 1.0, f32::INFINITY, 0.0, 0.0, 0.0],
        ];
        for row in rows {
            assert!(Pose::try_from_pose6d(&row).is_none(), "{row:?}");
        }
        // Off-unit by `f32` rounding is still a pose.
        assert!(Pose::try_from_pose6d(&[0.0, 0.0, 1.0, 0.5, 0.5, 0.5, 0.5001]).is_some());
    }

    #[test]
    fn test_pose_projection() {
        let intrinsics = CameraIntrinsics::new(500.0, 500.0, 320.0, 240.0);
        let rotation = Mat3::identity();
        let translation = vec3(0.0, 0.0, 2.0); // 2 meters away
        let pose = Pose::new(rotation, translation);

        let p_world = vec3(0.1, 0.1, 0.0);
        let p_img = pose.project(&p_world, &intrinsics);

        // x = (0.1 / 2.0) * 500 + 320 = 0.05 * 500 + 320 = 25 + 320 = 345
        // y = (0.1 / 2.0) * 500 + 240 = 265
        assert!((p_img[0] - 345.0).abs() < 1e-6);
        assert!((p_img[1] - 265.0).abs() < 1e-6);
    }

    #[test]
    fn test_pose_point_transforms_and_inverses() {
        let r = rotation_from_scaled_axis(vec3(0.2, -0.3, 0.4));
        let t = vec3(1.2, -0.5, 3.0);
        let pose = Pose::new(r, t);

        let pt = vec3(0.05, -0.08, 0.02);

        // Forward transform: R * p + t
        let p_cam = pose.transform_point(&pt);
        let expected = r * pt + t;
        assert!(
            (p_cam - expected).norm() < 1e-14,
            "transform_point mismatch: {p_cam:?} vs {expected:?}"
        );

        // Inverse transform: Rᵀ * (p_cam - t)
        let p_body = pose.inverse_transform_point(&p_cam);
        assert!(
            (p_body - pt).norm() < 1e-14,
            "round trip failed: {p_body:?} vs {pt:?}"
        );

        // Stability when ‖t‖ ≫ ‖p‖ (where naive T⁻¹ * p cancels digits)
        let far_t = vec3(1e6, -2e6, 5e6);
        let far_pose = Pose::new(r, far_t);
        let far_cam = far_pose.transform_point(&pt);
        let far_recovered = far_pose.inverse_transform_point(&far_cam);
        assert!(
            (far_recovered - pt).norm() < 1e-8,
            "large-translation inverse transform stability failed: {far_recovered:?} vs {pt:?}"
        );
    }

    #[test]
    fn test_nearest_rotation_and_pose_from_nearest() {
        // A slightly noisy/sheared matrix
        let mut noisy = rotation_from_scaled_axis(vec3(0.1, 0.2, -0.3));
        noisy.set(0, 1, noisy.get(0, 1) + 0.05);
        noisy.set(1, 2, noisy.get(1, 2) - 0.03);
        noisy.set(2, 0, noisy.get(2, 0) + 0.02);

        let r_proj = nearest_rotation(&noisy);

        // r_proj must be orthogonal: R * Rᵀ = I
        let diff = r_proj * r_proj.transpose() - Mat3::identity();
        assert!(
            mat_frobenius(&diff) < 1e-12,
            "R * Rᵀ not identity: {diff:?}"
        );
        assert!(
            (r_proj.inverse_adj().1 - 1.0).abs() < 1e-12,
            "det R not 1: {}",
            r_proj.inverse_adj().1
        );

        let t = vec3(0.1, 0.2, 0.3);
        let pose = Pose::from_matrix_nearest(&noisy, t);
        let r_pose = pose.rotation_matrix();
        assert!(
            mat_frobenius(&(r_pose - r_proj)) < 1e-12,
            "pose rotation differs from nearest_rotation"
        );
    }

    #[test]
    fn quaternion_extraction_does_not_hang_on_near_singular_input() {
        // Regression for the latent `UnitQuaternion::from_matrix` Müller-iteration hang.
        // That function delegates to `Rotation3::from_matrix_eps` with `max_iter = 0`,
        // which nalgebra treats as `usize::MAX` ("loop until convergence"). On a
        // matrix that is one cosmic-ray bit off SO(3), the iteration can fail to
        // converge — wedging the thread. `quat_from_so3` uses the closed-form
        // analytic extraction instead and must return promptly with a unit-norm
        // quaternion on the same input.
        let mut r = Mat3::identity();
        // Perturb off-diagonal entries by 1e-12 — orders of magnitude below the
        // floating-point round-off floor for `R R^T - I` produced by any LM
        // exp-map step, yet representative of "near-orthogonal but not exact".
        r.set(0, 1, 1e-12);
        r.set(1, 0, -1e-12);
        r.set(0, 2, 1e-12);
        r.set(2, 0, -1e-12);

        let start = std::time::Instant::now();
        let q = quat_from_so3(r);
        let elapsed = start.elapsed();

        assert!(
            elapsed < std::time::Duration::from_millis(1),
            "quat_from_so3 took {elapsed:?} — expected sub-millisecond closed-form extraction",
        );
        assert!(
            (quat_norm(&q) - 1.0).abs() < 1e-9,
            "quat_from_so3 result is not unit-norm: |q| = {}",
            quat_norm(&q),
        );
    }

    #[test]
    fn test_perfect_pose_estimation() {
        let intrinsics = CameraIntrinsics::new(800.0, 800.0, 400.0, 300.0);
        let gt_rot = Mat3::identity(); // Facing straight
        let gt_t = vec3(0.1, -0.2, 1.5);
        let gt_pose = Pose::new(gt_rot, gt_t);

        let tag_size = 0.16; // 16cm
        let obj_pts = centered_tag_corners(tag_size);

        let mut img_pts = [[0.0, 0.0]; 4];
        for i in 0..4 {
            img_pts[i] = gt_pose.project(&obj_pts[i], &intrinsics);
        }

        let (est_pose, _) = estimate_tag_pose(&intrinsics, &img_pts, tag_size, None);
        let est_pose = est_pose.expect("Pose estimation failed");

        // Check translation
        assert!((est_pose.translation().0[0] - gt_t.0[0]).abs() < 1e-3);
        assert!((est_pose.translation().0[1] - gt_t.0[1]).abs() < 1e-3);
        assert!((est_pose.translation().0[2] - gt_t.0[2]).abs() < 1e-3);

        // Check rotation (identity)
        let diff_rot = est_pose.rotation_matrix() - gt_rot;
        assert!(mat_frobenius(&diff_rot) < 1e-3);
    }

    proptest! {
        #[test]
        fn prop_intrinsics_inversion(
            fx in 100.0..2000.0f64,
            fy in 100.0..2000.0f64,
            cx in 0.0..1000.0f64,
            cy in 0.0..1000.0f64
        ) {
            let intrinsics = CameraIntrinsics::new(fx, fy, cx, cy);
            let k = intrinsics.as_matrix();
            let k_inv = intrinsics.inv_matrix();
            let identity = k * k_inv;

            let expected: Mat3<f64> = Mat3::identity();
            for i in 0..3 {
                for j in 0..3 {
                    prop_assert!((identity.get(i, j) - expected.get(i, j)).abs() < 1e-9);
                }
            }
        }

        #[test]
        fn prop_pose_recovery_stability(
            tx in -0.5..0.5f64,
            ty in -0.5..0.5f64,
            tz in 0.5..5.0f64, // Tag must be in front of camera
            roll in -0.5..0.5f64,
            pitch in -0.5..0.5f64,
            yaw in -0.5..0.5f64,
            noise in 0.0..0.1f64 // pixels of noise
        ) {
            let intrinsics = CameraIntrinsics::new(800.0, 800.0, 400.0, 300.0);
            let translation = vec3(tx, ty, tz);

            let rotation = rotation_from_euler_xyz(roll, pitch, yaw);
            let gt_pose = Pose::new(rotation, translation);

            let tag_size = 0.16;
            let obj_pts = centered_tag_corners(tag_size);

            let mut img_pts = [[0.0, 0.0]; 4];
            for i in 0..4 {
                let p = gt_pose.project(&obj_pts[i], &intrinsics);
                // Add tiny bit of noise
                img_pts[i] = [p[0] + noise, p[1] + noise];
            }

            if let (Some(est_pose), _) = estimate_tag_pose(&intrinsics, &img_pts, tag_size, None) {
                // Check if recovered pose is reasonably close
                // Note: noise decreases accuracy, so we use a loose threshold
                let t_err = (est_pose.translation() - translation).norm();
                prop_assert!(t_err < 0.1 + noise * 0.1, "Translation error {} too high for noise {}", t_err, noise);

                let r_err = mat_frobenius(&(est_pose.rotation_matrix() - rotation));
                prop_assert!(r_err < 0.1 + noise * 0.1, "Rotation error {} too high for noise {}", r_err, noise);
            }
        }
    }

    /// Project the centred tag corners under a known pose with no noise.
    /// Tests then perturb individual corners to drive the outlier-drop policy.
    fn synthetic_scene() -> (CameraIntrinsics, Pose, f64, [[f64; 2]; 4]) {
        let intrinsics = CameraIntrinsics::new(800.0, 800.0, 400.0, 300.0);
        let pose = Pose::new(Mat3::identity(), vec3(0.0, 0.0, 1.5));
        let tag_size = 0.16;
        let obj_pts = centered_tag_corners(tag_size);
        let mut corners = [[0.0_f64; 2]; 4];
        for i in 0..4 {
            corners[i] = pose.project(&obj_pts[i], &intrinsics);
        }
        (intrinsics, pose, tag_size, corners)
    }

    /// `Σ_c⁻¹ = σ⁻²·I` for all four corners — the info matrices the
    /// outlier helper consumes directly.
    fn isotropic_info(sigma_sq: f64) -> [Mat2<f64>; 4] {
        let inv = 1.0 / sigma_sq;
        let m = mat2(inv, 0.0, 0.0, inv);
        [m, m, m, m]
    }

    /// Converge the 4-corner weighted LM seeded at GT pose. Shared by all
    /// outlier-drop tests; the helper then runs on this output.
    fn seed_with_lm(
        intrinsics: &CameraIntrinsics,
        corners: &[[f64; 2]; 4],
        tag_size: f64,
        gt_pose: Pose,
        info: &[Mat2<f64>; 4],
    ) -> Pose {
        let (pose, _) = crate::pose_weighted::refine_pose_lm_weighted_with_info(
            intrinsics, corners, tag_size, gt_pose, info,
        );
        pose
    }

    #[test]
    fn outlier_drop_fires_on_single_dominant_outlier() {
        let (intrinsics, gt_pose, tag_size, mut corners) = synthetic_scene();
        // +25 px outlier on corner 0. The Huber kernel attenuates the LM
        // pull (weight ≈ k/s = 1.345/12.5 ≈ 0.11), so post-LM corner 0's
        // residual stays large enough that d²_0 ≫ 25 with σ²=4.
        corners[0][0] += 25.0;
        let info = isotropic_info(4.0);
        let pose_4 = seed_with_lm(&intrinsics, &corners, tag_size, gt_pose, &info);

        let dropped =
            maybe_drop_outlier_corner(&intrinsics, &corners, tag_size, &info, pose_4, 25.0);

        let (idx, pose_3, _cov_3) = dropped.expect("drop should fire on +25 px outlier");
        assert_eq!(idx, 0, "expected to drop corner 0");
        let err_dropped = (pose_3.translation() - gt_pose.translation()).norm();
        let err_full = (pose_4.translation() - gt_pose.translation()).norm();
        assert!(
            err_dropped < err_full,
            "drop should improve translation error: dropped={err_dropped} full={err_full}",
        );
    }

    #[test]
    fn outlier_drop_skips_clean_corners() {
        let (intrinsics, gt_pose, tag_size, mut corners) = synthetic_scene();
        // Sub-pixel noise on all four — no corner should trigger 5σ² = 25.
        let noise = [(0.3, -0.2), (-0.15, 0.25), (0.1, -0.05), (-0.2, 0.18)];
        for i in 0..4 {
            corners[i][0] += noise[i].0;
            corners[i][1] += noise[i].1;
        }
        let info = isotropic_info(4.0);
        let pose_4 = seed_with_lm(&intrinsics, &corners, tag_size, gt_pose, &info);

        let dropped =
            maybe_drop_outlier_corner(&intrinsics, &corners, tag_size, &info, pose_4, 25.0);

        assert!(
            dropped.is_none(),
            "no outlier should be dropped on sub-pixel noise"
        );
    }

    #[test]
    fn outlier_drop_dominance_check_rejects_two_outliers() {
        let (intrinsics, gt_pose, tag_size, mut corners) = synthetic_scene();
        // Two comparable +10 px outliers — neither dominates the other by 2×.
        corners[0][0] += 10.0;
        corners[1][0] += 10.0;
        let info = isotropic_info(4.0);
        let pose_4 = seed_with_lm(&intrinsics, &corners, tag_size, gt_pose, &info);

        let dropped =
            maybe_drop_outlier_corner(&intrinsics, &corners, tag_size, &info, pose_4, 25.0);

        assert!(
            dropped.is_none(),
            "two correlated outliers must fail dominance check"
        );
    }

    #[test]
    fn refine_pose_lm_with_info_handles_zero_info_on_one_corner() {
        // Locks the masking contract: a zero info matrix on one corner
        // makes its contribution to JᵀWJ, JᵀWr, and the Huber cost
        // identically zero, so the LM converges as if that corner were
        // absent — even when its residual would otherwise dominate.
        let (intrinsics, gt_pose, tag_size, mut corners) = synthetic_scene();
        corners[0][0] += 50.0;

        let mut info = isotropic_info(4.0);
        info[0] = zeros_mat();

        let (pose, _) = crate::pose_weighted::refine_pose_lm_weighted_with_info(
            &intrinsics,
            &corners,
            tag_size,
            gt_pose,
            &info,
        );

        let err = (pose.translation() - gt_pose.translation()).norm();
        assert!(
            err < 1e-3,
            "masked LM should ignore corner 0 outlier; translation error {err}",
        );
    }

    fn assert_so3(r: &Mat3<f64>, what: &str) {
        let ortho = mat_frobenius(&(r.transpose() * *r - Mat3::identity()));
        assert!(ortho < 1e-12, "{what}: ‖RᵀR − I‖ = {ortho:e}");
        let det = r.inverse_adj().1;
        assert!((det - 1.0).abs() < 1e-12, "{what}: det R = {det}");
    }

    /// The metric homography of a camera-from-tag pose: `h = [r1 r2 t] / t_z`.
    fn ippe_homography(rot: &Mat3<f64>, t: &Vec3<f64>) -> Mat3<f64> {
        Matrix::from_cols([rot.col(0), rot.col(1), *t]).scale(1.0 / t.0[2])
    }

    proptest! {
        /// Both IPPE branches are rotations, and one of them is the pose that made `h`,
        /// frontal (the single-solution path) and oblique alike.
        #[test]
        fn ippe_square_recovers_the_pose(
            roll in -1.2f64..1.2,
            pitch in -1.2f64..1.2,
            yaw in -3.1f64..3.1,
            frontal in proptest::bool::ANY,
            tx in -0.5f64..0.5,
            ty in -0.5f64..0.5,
            tz in 0.2f64..5.0,
        ) {
            let rot = if frontal {
                rotation_from_euler_xyz(0.0, 0.0, yaw)
            } else {
                rotation_from_euler_xyz(roll, pitch, yaw)
            };
            let t = vec3(tx, ty, tz);
            let [a, b] = solve_ippe_square(&ippe_homography(&rot, &t))
                .expect("a pose homography decomposes");
            assert_so3(&a.r, "branch A");
            assert_so3(&b.r, "branch B");
            let err = mat_frobenius(&(a.r - rot)).min(mat_frobenius(&(b.r - rot)));
            prop_assert!(err < 1e-9, "neither branch is the true rotation: {err:e}");
            prop_assert!((a.t - t).norm() < 1e-9 * t.norm());
        }
    }

    #[test]
    fn ippe_square_rejects_non_finite_and_degenerate_homographies() {
        let mut h = ippe_homography(&Mat3::identity(), &vec3(0.0, 0.0, 1.0));
        h.set(1, 2, f64::NAN);
        assert!(
            solve_ippe_square(&h).is_none(),
            "NaN must not become a pose"
        );
        h.set(1, 2, f64::INFINITY);
        assert!(solve_ippe_square(&h).is_none(), "∞ must not become a pose");
        assert!(solve_ippe_square(&zeros_mat()).is_none());
    }
}
