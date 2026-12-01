# Algorithms & Mathematical Foundations

This document provides rigorous mathematical descriptions of the core solvers in Locus. For the pipeline data flow, see [Pipeline](pipeline.md). For memory layout, see [Memory Model](memory_model.md).

---

## 1. Homography Estimation (DLT)

**Module:** `decoder.rs` (`Homography`, `HomographyDda`)

A homography $\mathbf{H} \in \mathbb{R}^{3 \times 3}$ is the projective transformation mapping points from canonical tag space to image pixels:

$$\tilde{\mathbf{p}}_{\text{img}} = \mathbf{H} \, \tilde{\mathbf{p}}_{\text{tag}}$$

where $\tilde{\mathbf{p}} = [x, y, 1]^T$ are homogeneous coordinates.

### 1.1 General DLT (`from_pairs`)

Given 4 point correspondences $(\mathbf{s}_i, \mathbf{d}_i)$, the Direct Linear Transform constructs an $8 \times 9$ matrix $\mathbf{A}$ where each correspondence contributes two rows:

$$\mathbf{A}_{2i} = \begin{bmatrix} -s_x & -s_y & -1 & 0 & 0 & 0 & s_x d_x & s_y d_x & d_x \end{bmatrix}$$

$$\mathbf{A}_{2i+1} = \begin{bmatrix} 0 & 0 & 0 & -s_x & -s_y & -1 & s_x d_y & s_y d_y & d_y \end{bmatrix}$$

Setting $h_{33} = 1$ (dehomogenization), the remaining 8 parameters are solved via LU decomposition of the reduced $8 \times 8$ system:

$$\mathbf{M} \mathbf{h} = \mathbf{b}$$

A post-hoc reprojection check validates $\|\mathbf{H} \tilde{\mathbf{s}}_i - \tilde{\mathbf{d}}_i\|^2 < 10^{-4}$ for all 4 points, rejecting degenerate configurations.

### 1.2 Optimized Square-to-Quad (`square_to_quad`)

When the source points are the canonical unit square $\{(-1,-1), (1,-1), (1,1), (-1,1)\}$, the coefficient matrix $\mathbf{M}$ has a fixed sparsity pattern. The implementation hardcodes these coefficients, eliminating the generic source-point loop while producing an identical $8 \times 8$ LU solve.

### 1.3 Digital Differential Analyzer (DDA)

For grid-based sampling (decoding), recomputing $\mathbf{H} \tilde{\mathbf{p}}$ per pixel is wasteful. The DDA exploits the linearity of the homogeneous numerators:

$$n_x(u,v) = h_{00} u + h_{01} v + h_{02}, \quad n_y(u,v) = h_{10} u + h_{11} v + h_{12}, \quad d(u,v) = h_{20} u + h_{21} v + h_{22}$$

Stepping by $(\Delta u, \Delta v)$ in tag space requires only 3 additions per pixel:

$$n_x \mathrel{+}= h_{00} \Delta u, \quad n_y \mathrel{+}= h_{10} \Delta u, \quad d \mathrel{+}= h_{20} \Delta u$$

The perspective divide $\mathbf{p}_{\text{img}} = (n_x/d, \; n_y/d)$ is computed using a hardware reciprocal approximation (`rcp_nr`) with one Newton-Raphson refinement step for ~23-bit accuracy.

---

## 2. Sub-pixel Corner Refinement

Two corner estimators run in sequence on the default path. The ERF edge fit (§2.1–2.4) refines quad corners during extraction or, under decode-first ordering, on the candidates that decode. On every decoded marker, `decoder.corner_subpix` (`standard`, `grid`) then re-estimates the corners from junctions and whole-edge lines (§2.5) and removes the photometric inset the marker's own bit edges measure (§2.6).

**Module (ERF):** `edge_refinement.rs`

### 2.1 Intensity Model

The observed intensity along the normal to a tag edge is modeled as a PSF-blurred step function:

$$I(x,y) = \frac{A+B}{2} + \frac{B-A}{2} \cdot \operatorname{erf}\!\left(\frac{d}{\sigma}\right)$$

where:

- $A, B$ are the dark and light intensities on either side of the edge.
- $d$ is the signed perpendicular distance from the sample point to the edge line.
- $\sigma$ is the Gaussian blur parameter (PSF width).
- $\operatorname{erf}(x) = \frac{2}{\sqrt{\pi}} \int_0^x e^{-t^2} dt$ is the error function.

### 2.2 Edge Parameterization

The edge line is parameterized by its perpendicular offset $\rho$ from an initial estimate:

$$d_i = \mathbf{n} \cdot (\mathbf{p}_i - \mathbf{p}_0) - \rho$$

where $\mathbf{n}$ is the unit normal to the edge and $\mathbf{p}_0$ is a point on the initial edge estimate.

### 2.3 Gauss-Newton Optimization

The scalar parameter $\rho$ is refined by minimizing the sum of squared residuals:

$$\min_\rho \sum_i \left[ I_i - \frac{A+B}{2} - \frac{B-A}{2} \cdot \operatorname{erf}\!\left(\frac{d_i - \rho}{\sigma}\right) \right]^2$$

The Jacobian for each sample is:

$$J_i = \frac{\partial r_i}{\partial \rho} = \frac{B-A}{\sigma} \cdot \frac{1}{\sqrt{\pi}} \exp\!\left(-\left(\frac{d_i - \rho}{\sigma}\right)^2\right)$$

The Gauss-Newton update is:

$$\Delta\rho = \frac{\sum_i J_i \, r_i}{\sum_i J_i^2}$$

with convergence when $|\Delta\rho| < 10^{-4}$ or after 15 iterations.

### 2.4 Configuration Variants

| Variant | A/B Estimation | Min Contrast | Use Case |
| :--- | :--- | :--- | :--- |
| **Quad-style** | Once before GN loop | None | Quad corner refinement |
| **Decoder-style** | Per iteration | Early exit if $|B-A|$ too low | Edge refinement during decoding |

The `erf_approx` function is shared across both variants and has a SIMD-vectorized 4-wide version (`erf_approx_v4`) for batch evaluation.

### 2.5 Gradient-orthogonality corners and whole-edge fusion

**Module:** `refinement.rs` (`subpix_marker_corners`)

**Junction estimate.** At a corner $\mathbf{c}$, every image gradient in the neighbourhood is orthogonal to $\mathbf{p} - \mathbf{c}$: zero on flat patches, normal to the edge on an edge through $\mathbf{c}$. The corner therefore solves the `cv::cornerSubPix` normal equations over a Gaussian-weighted window,

$$\Big(\sum_\mathbf{p} w\, \nabla I \nabla I^\top\Big)\, \mathbf{c} = \sum_\mathbf{p} w\, \nabla I \nabla I^\top \mathbf{p},$$

re-centred until the step is below 0.005 px. A sandwich covariance from the residual gives each solution an uncertainty. The window half-width is tried at 0.3, 0.5 and 0.75 of the marker cell (clamped to 2–4 px: past the blur, inside the border cell). The largest window whose uncertainty is within a factor of 2 of the best is kept. The estimator converges on *any* junction in its window, so a solution is kept only if the image around it still shows the corner of this marker's black border: the inward diagonal is darker than the two quiet-zone side probes.

**Small markers.** At an L-corner the model holds only within the black border, so markers whose border is under ~3.3 px wide get no window (one cell by default, `marker_border_bits` cells otherwise). An X-junction's model does not need the cell (gradient orthogonality is unbiased on a point-symmetric window), so under the floor a corner whose seed looks like an X-junction (an AprilGrid connector touching it) is tried with the 2 px window. The solution is kept only if that window is point-symmetric: its asymmetry $\sum w\,(I(\mathbf{c} + \mathbf{r}) - I(\mathbf{c} - \mathbf{r}))^2 / 2\sum w\,(I - \bar I)^2$, read on the estimator's own patch and weights, must be at most 0.1 (0 for an ideal X-junction, 4/3 for an L-corner, 2 for a straight edge). On Kalibr's 2-bit border this holds down to 12 px tags; on a one-cell border the window reaches the data bits on the smallest tags, and those corners keep their seed. Such markers are not fused with their edge lines, whose bands would span the bits.

**Gross-corner repair.** A corner the junction model rejects while both neighbours pass is usually not near the marker corner at all: quad extraction cut across a blurred apex or a touching square. Its two edges still run straight from the good neighbours. Each is refitted on its half next to the good neighbour, the corner is re-placed at their crossing (iterated, at most a quarter side), and the result must pass the junction model. A repaired corner can make its neighbour repairable, so the sweep repeats until nothing changes.

**Whole-edge fusion** *(undistorted images)*. The junction sees only the corner's neighbourhood; each edge carries information along its whole length. Each side is fitted as a straight line through gradient-weighted edge stations over its middle 70 %, with $\operatorname{Var}(\text{offset}) = s^2/N$ and $\operatorname{Var}(\text{angle}) = s^2/\sum t^2$ from the stations' own scatter, so bit edges or clutter in the band inflate the line's uncertainty. Two adjacent lines give a line corner and its covariance. At an L-corner the junction and line corners are fused by inverse covariance when they agree (Mahalanobis $d^2 \le 9.21$, the $\chi^2_2$ 99 % point). Fusion is all-or-nothing per marker: mixing estimators with different apex biases would turn the square into rotation error. At an X-junction (an AprilGrid connector touching the corner) the edge lines carry the photometric edge offset and the junction point does not, so the edges are not used; such a marker is placed by the model fit below.

**X-junction model fit.** Module `xjunction.rs`. Gradient orthogonality reads its window from a bilinearly resampled patch, and on edges blurred by less than a pixel the resampling error depends on where the corner falls within its pixel: measured against rendered truth, its median error is 13x the Cramér–Rao bound whatever the noise. A marker whose four corners are X-junctions is therefore re-placed by fitting

$$\mu(\mathbf{p}) = A + B\,\operatorname{erf}\!\big(\mathbf{n}_1\cdot(\mathbf{p}-\mathbf{c})/s\big)\,\operatorname{erf}\!\big(\mathbf{n}_2\cdot(\mathbf{p}-\mathbf{c})/s\big)$$

(junction $\mathbf{c}$, line normals $\mathbf{n}_i(t_i)$, blur scale $s$, levels $A \pm B$) to the raw pixel values by weighted Levenberg–Marquardt. The model is point-symmetric about $\mathbf{c}$, and so is any X-junction under any point-symmetric PSF and any per-pixel tone curve, so the cost is even in the corner offset and a wrong edge profile does not move its minimum. The product form drops the correlation a blur puts between two non-orthogonal lines; it is point-symmetric too, and measured equal to the exact bivariate-normal model up to 70° incidence. The window is the ellipse spanned by the black border along each edge (the image of a disk on the board, so it narrows with foreshortening) plus 0.75 px of blur, clipped to the frame (a clipped window loses only the robustness to a wrong edge profile, not consistency); pixels more than 2 px from both lines inform only $A$ and $B$ and are left out. A fit refused only by the move limit or the residual gate, after landing more than 0.5 px from its start, is refitted once over a window centred where it landed, and only the refit is judged: a window half a pixel or more off-centre holds the junction but describes it badly, so its fit fails the residual gate or the move limit. A fit is rejected if it moves more than 1 px (or half the window's shorter reach), leaves the image, turns a line more than 0.35 rad, makes the wedge between the edges bright, or leaves a residual RMS above 0.35 $|B|$ (an L-corner). All four corners or none, as for fusion. Under the cell floor a corner can still sit at its quad seed, up to about 1 px inside the junction, so the X-junction test reaches 0.5 px further than the half-border and the move limit scales with the window. The board pose gives fitted corners their own estimator class with no inset (`corner_refined` bits 4–7). Against rendered truth the median error falls to about 3x the bound.

**Polish: the pixel's aperture and the lens's bend.** The fit above samples the model at each pixel's centre and draws straight lines. Both are approximations that cost more than the noise does, so the four accepted fits of a marker are polished together by one Gauss–Newton step each, of the model

$$\mu(\mathbf{p}) = A + B\,\big(E_1 E_2 + \rho\,E_1' E_2'\big), \qquad h_i = \big(\mathbf{n}_i\cdot\mathbf{e} - \tfrac12\kappa_i\,(\mathbf{u}_i\cdot\mathbf{e})^2\big)/s .$$

- **Aperture.** A pixel integrates the light over its square. Along a line's normal the square projects to the convolution of two boxes of widths $|n_x|$ and $|n_y|$, so the profile averaged over the pixel is $E(h) = \big(F_2(h{+}a{+}b) - F_2(h{+}a{-}b) - F_2(h{-}a{+}b) + F_2(h{-}a{-}b)\big)/4ab$ with $a = |n_x|/2s$, $b = |n_y|/2s$ and $F_2$ the second antiderivative of $\operatorname{erf}$: exact at any blur, at four $\operatorname{erf}$ per line. The two profiles vary together over the pixel with covariance $\rho = \mathbf{n}_1\cdot\mathbf{n}_2/12s^2$, kept to first order. A quadrature over the pixel is not exact once $s$ is under the spacing of its points: 3 × 3 Gauss–Legendre points leave 2.11x the bound at a 0.2 px PSF, against 1.51x, at more than twice the cost.
- **Curvature.** A lens images a marker's side as an arc. A straight line fitted to it over a window is parallel to the arc's tangent abreast of the window's centre, so the turn between the tangents that the two end fits report, over the distance between their windows, is the side's curvature $\kappa$: no pixel is read for it. Only half the difference between opposite sides is used. A lens bends parallel sides alike, which along the contour is opposite turns; what the sides share is mostly ink spread, which staggers each line at the junction and reads as every side bowing the same way. Fitting $\kappa$ per line inside the window was measured and dropped (it trades off with $\mathbf{c}$: median error up 60 %).
- **One step.** The centre-sampled $s^2$ holds the box's variance, $1/6$ in these units, so the step starts from $s^2 - 1/6$ on a window re-centred on the fit, and from there is as accurate as iterating. It is one pass over the window, about half of a fit's time. All four corners or none, as for the fit: a polish that does not factor, moves a corner more than 0.5 px or off the image, or lands where the marker model no longer accepts it, is dropped for the whole marker, whose four fits then stand.

Measured on AprilGrids rendered through a 195° fisheye with exact image formation (box ⊗ Gaussian PSF per pixel, sensor noise; 24 frames of 36 tags per case), as the median corner error over the Cramér–Rao bound, at identical recall:

| Case | centre-sampled fit | aperture only | aperture and curvature |
|---|---|---|---|
| 20 px tags, image centre | 1.80 | 1.47 | 1.20 |
| 0.2 px PSF | 4.81 | 1.73 | 1.51 |
| 12 px tags | 1.71 | 1.16 | 1.16 |
| 32 px tags | 3.51 | 3.23 | 1.74 |
| 50° incidence | 1.93 | 1.64 | 1.31 |
| 40° / 70° off axis | 2.79 / 4.12 | 2.56 / 4.02 | 1.52 / 1.86 |
| without noise | 1.53 | 1.07 | 0.71 |
| geometric mean, 13 cases | 2.30 | 1.79 | 1.32 |

On the pinhole hub AprilGrid the median corner error goes from 0.0085 to 0.0079 px and its 95th percentile from 0.063 to 0.046 px. Real images have no corner truth. On EuRoC and TUM-VI calibration sequences the decoded tags are unchanged, and the residual of each tag against a homography through its 8 nearest tags falls 1–3.5 %, all from the aperture: a lens's bend shifts neighbouring tags alike, which no consistency measure sees. What they do show is that the bend the fits measure is the lens's: the curvature correction applied on TUM-VI's 195° fisheye correlates at r = 0.996 with the bend computed from the published lens model. An earlier finding that box-integration changes nothing came from renders whose blur was a Gaussian sampled at whole pixels, which is not a box aperture.

### 2.6 Marker photometric inset calibration

**Module:** `marker_inset.rs`

**Why.** A camera blurs in linear light and then applies its tone curve. On the recorded intensities every blurred edge is therefore shifted by some $\delta$ toward its **dark side** — 0.3–0.5 px on sRGB images, growing with blur. Every gradient corner estimator (Locus's, OpenCV's, aruco_nano's) reports a marker's corners 0.4–0.7 px inside the printed ones. On a single tag that inset reads as depth (centimetres of translation), and under perspective it is not even the image of a smaller square, so it becomes rotation error too. Since $\delta$ depends on blur, which varies with depth along an oblique edge, it cannot be a detector constant.

**Fit per marker.** The decoded marker measures $\delta$ itself. Its bit boundaries come in both polarities; each shifts toward its dark side by the same $\delta$, and the decoded layout says where each boundary should be. For each boundary station, the measured edge offset from where the corners' homography puts it is modelled as

$$e = \delta\,\sigma + (s - 1)(u - N/2)\,c + \operatorname{shrink}(u; \varepsilon) + \operatorname{bow}(u, w; q),$$

with $\sigma = \pm 1$ the side that is dark, $s$ a scale of the interior layout about the marker centre, $\varepsilon$ per side how far the detected corners sit inside the true outline, and an optional bow term (added only when an F-test supports it) for lens distortion the pinhole model does not describe. Polarity separates $\delta$; the outer boundaries, which carry no $s$ term, pin $\varepsilon$. The ten-parameter robust (Huber IRLS) fit needs no tone curve, blur model or camera knowledge, and the corners move outward by $\varepsilon$ per side. Guards (enough boundaries found, small residual scale, $|s - 1| \le 0.05$, inset $\le 1.5$ px, cells ≥ ~3.3 px) leave a marker whose layout does not match with its corners unchanged. The bit reading also declines a layout whose ring inside the border reads uniformly dark: no codeword of a supported family has a uniform outer ring, so that ring is more border, e.g. a 2-bit Kalibr border decoded as a 1-bit tag. It reads the ring a quarter cell inside the border's edge rather than at the cell centres: a 2-bit border over $d \ge 4$ data bits reads $2(d+2)/(d+4) \ge 1.5$ cells wide, so a centre (1.5) can lie a tenth of a cell from its edge (Kalibr's, 1.6), within blur and lens bow. The other guards pass that misreading about one time in eight, and its fit pushes the corners 0.3–0.4 px outward. See the [rotation-tail lessons](../engineering/lessons/rotation-tail-and-edge-refinement.md#2026-10-04-the-marker-calibrates-its-own-photometric-inset).

### 2.7 Board-level inset (`BoardEstimator`)

**Module:** `board.rs`

On a board the pose is shared, so the inset is estimated jointly instead: the board LM alternates with a per-frame Huber estimate of the marker-corner inset along each corner's edge-offset direction. Each **corner estimator** gets its own $\delta$ — corners placed by the junction pass (`corner_refined` bit `j`) and corners from the ERF edge fit carry different photometric offsets (equal on L-corners, not on AprilGrid's X-junctions). Corners from the X-junction fit (bit `4 + j`) are a third class with no inset: a point of symmetry has none, and pooling them with the junction pass would fit one inset to two populations. An inset is modelled only when it exceeds three standard errors.

---

## 3. IPPE-Square Pose Estimation

**Module:** `pose.rs`

### 3.1 Homography Normalization

The pixel-space homography $\mathbf{H}_\text{pixel}$ from `square_to_quad` is normalized by the inverse intrinsics:

$$\mathbf{H}_\text{norm} = \mathbf{K}^{-1} \mathbf{H}_\text{pixel}$$

The metric homography accounting for tag size $s$ and the modern OpenCV top-left origin convention:

$$\mathbf{H}_\text{metric} = \left[\frac{2}{s}\mathbf{h}_1, \; \frac{2}{s}\mathbf{h}_2, \; \mathbf{h}_3 - \mathbf{h}_1 - \mathbf{h}_2\right]$$

### 3.2 Jacobian SVD Decomposition

The Jacobian $\mathbf{J} = [\mathbf{h}_1, \mathbf{h}_2]$ encodes the image-plane stretch. Its $2 \times 2$ Gram matrix:

$$\mathbf{B} = \mathbf{J}^T \mathbf{J} = \begin{bmatrix} a & c \\ c & b \end{bmatrix}$$

has eigenvalues $\sigma_1^2, \sigma_2^2$ (singular values squared) computed analytically:

$$\sigma_{1,2}^2 = \frac{\text{tr}(\mathbf{B}) \pm \sqrt{\text{tr}(\mathbf{B})^2 - 4 \det(\mathbf{B})}}{2}$$

### 3.3 Dual Pose Solutions

IPPE-Square produces **two** candidate poses from the SVD, corresponding to the two minima of the planar PnP error surface (the "Necker reversal" ambiguity). The candidate with the lower reprojection error is selected.

**Frontal degeneracy:** When $|\sigma_1 - \sigma_2| < 10^{-4} \sigma_1$, the two solutions collapse. In this case, Gram-Schmidt orthonormalization of $[\mathbf{h}_1, \mathbf{h}_2, \mathbf{h}_1 \times \mathbf{h}_2]$ produces the rotation, and the translation scale $\gamma = (\sigma_1 + \sigma_2)/2$.

A non-finite homography is rejected before any of this; it has no pose.

### 3.4 Orthogonalization

The raw rotation estimate from the SVD is projected onto $SO(3)$ via polar decomposition:

$$\mathbf{R} = \mathbf{U} \mathbf{V}^T, \quad \text{from SVD}(\mathbf{R}_\text{raw}) = \mathbf{U} \boldsymbol{\Sigma} \mathbf{V}^T$$

ensuring $\det(\mathbf{R}) = +1$.

---

## 4. Levenberg-Marquardt Pose Refinement

The LM stage selects its cost surface from the availability of per-corner
covariances — *not* a user mode flag. When covariances are present (image
view supplied to the detector, or external covariances passed by a direct
caller of `pose::estimate_tag_pose_with_config`),
the weighted-Mahalanobis path (§4.2) runs and returns a 6×6 pose
covariance. When the caller skips both (e.g. a pure pose-only refit from
pre-extracted corners), the LM falls back to the unweighted Huber path
(§4.1) and reports no covariance. Both paths share the same IPPE-Square
seed and the same Marquardt / Nielsen trust-region machinery.

### 4.1 Unweighted Huber LM (fallback when covariances unavailable)

**Module:** `pose.rs` | **Function:** `refine_pose_lm`

#### Objective

Minimize Huber-robust geometric reprojection error:

$$\min_{\boldsymbol{\xi}} \sum_{i=1}^{4} \rho_H\!\left(\|\mathbf{r}_i\|, \delta\right)$$

where $\mathbf{r}_i = \mathbf{p}_i^\text{obs} - \pi(\mathbf{R} \mathbf{P}_i + \mathbf{t})$ is the 2D reprojection residual and $\pi$ is the pinhole projection.

#### Huber Loss

$$\rho_H(r, \delta) = \begin{cases} \frac{1}{2} r^2 & r \leq \delta \\ \delta(r - \frac{1}{2}\delta) & r > \delta \end{cases}$$

Applied per corner as an IRLS weight: $w_i = \min(1, \; \delta / \|\mathbf{r}_i\|)$.

#### Jacobian Structure

The $2 \times 6$ Jacobian for corner $i$ with respect to the $\mathfrak{se}(3)$ twist $\boldsymbol{\xi} = [\mathbf{t}, \boldsymbol{\omega}]^T$:

$$\mathbf{J}_i = \frac{\partial \pi}{\partial \mathbf{P}_\text{cam}} \cdot \frac{\partial \mathbf{P}_\text{cam}}{\partial \boldsymbol{\xi}}$$

where:

$$\frac{\partial \pi}{\partial \mathbf{P}_\text{cam}} = \begin{bmatrix} f_x/z & 0 & -f_x x/z^2 \\ 0 & f_y/z & -f_y y/z^2 \end{bmatrix}$$

$$\frac{\partial \mathbf{P}_\text{cam}}{\partial \boldsymbol{\xi}} = \begin{bmatrix} \mathbf{I}_3 & -[\mathbf{P}_\text{cam}]_\times \end{bmatrix}$$

#### Normal Equations with Marquardt Scaling

$$({\mathbf{J}^T \mathbf{W} \mathbf{J} + \lambda \cdot \text{diag}(\mathbf{J}^T \mathbf{W} \mathbf{J})}) \, \boldsymbol{\delta} = \mathbf{J}^T \mathbf{W} \mathbf{r}$$

Marquardt diagonal scaling damps each DOF proportionally to its own curvature, correcting the scale mismatch between translational and rotational gradient magnitudes. Solved via Cholesky decomposition.

#### Trust-Region (Nielsen Schedule)

- **Accept:** Gain ratio $\rho = \text{actual}/\text{predicted} > 0$ triggers $\lambda \leftarrow \lambda \cdot \max(1/3, \; 1 - (2\rho-1)^3)$, $\nu \leftarrow 2$.
- **Reject:** $\lambda \leftarrow \lambda \cdot \nu$, $\nu \leftarrow 2\nu$.

#### Manifold Update

The $\mathfrak{se}(3)$ increment is applied via the exponential map:

$$\mathbf{R} \leftarrow \exp([\boldsymbol{\omega}]_\times) \cdot \mathbf{R}, \qquad \mathbf{t} \leftarrow \mathbf{t} + \boldsymbol{\delta}_t$$

The rotation update uses `UnitQuaternion::from_scaled_axis` for numerically stable $SO(3)$ integration.

#### Convergence

- Gradient convergence (primary): $\|\mathbf{J}^T \mathbf{W} \mathbf{r}\|_\infty < 10^{-8}$
- Function convergence (secondary): relative cost reduction
  $(c_\text{prev} - c_\text{new}) / c_\text{prev} < 10^{-6}$ — a unit-free,
  scale-invariant gate (replacing a mixed-unit $\|\boldsymbol{\delta}\|$ step gate
  that summed rad² and m²).
- Maximum 20 iterations (typically exits in 3-6).

---

### 4.2 Weighted LM (Mahalanobis Distance)

**Module:** `pose_weighted.rs` | **Function:** `refine_pose_lm_weighted`

#### Objective

Minimize Huber-robust Mahalanobis distance using per-corner information matrices:

$$\min_{\boldsymbol{\xi}} \sum_{i=1}^{4} \rho_H\!\left(s_i, k\right)$$

where:

$$s_i = \sqrt{\mathbf{r}_i^T \mathbf{W}_i \mathbf{r}_i}$$

is the Mahalanobis distance and $\mathbf{W}_i = \boldsymbol{\Sigma}_i^{-1}$ is the information matrix (inverse of the $2 \times 2$ corner covariance from the image Structure Tensor, or the caller-supplied external covariances).

#### Huber-on-Mahalanobis IRLS

The IRLS weight in the Mahalanobis metric:

$$w(s_i) = \min\!\left(1, \; \frac{k}{s_i}\right), \quad k = 1.345$$

The augmented information matrix: $\tilde{\mathbf{W}}_i = w(s_i) \cdot \mathbf{W}_i$

The threshold $k = 1.345$ provides 95% asymptotic efficiency under Gaussian noise.

#### Normal Equations

$$\left(\sum_i \mathbf{J}_i^T \tilde{\mathbf{W}}_i \mathbf{J}_i + \lambda \mathbf{D}\right) \boldsymbol{\delta} = \sum_i \mathbf{J}_i^T \tilde{\mathbf{W}}_i \mathbf{r}_i$$

The Jacobian $\mathbf{J}_i$ has the same structure as in Fast mode.

#### Corner Uncertainty Sources

| Source | Method | Module |
| :--- | :--- | :--- |
| **Structure Tensor** | $\boldsymbol{\Sigma}_c \approx \sigma_n^2 \mathbf{S}^{-1}$ where $\mathbf{S}$ is the Sobel-based structure tensor | `pose_weighted.rs` |
| **External** | Caller-supplied $2 \times 2$ covariances (direct `pose::estimate_tag_pose_with_config` callers only; the detector pipeline always uses the Structure Tensor) | `pose.rs` |

#### Gain-Scheduled Tikhonov Regularization

For severely foreshortened tags (grazing angles), the structure tensor becomes ill-conditioned. A gain-scheduled regularizer prevents the information matrix from exploding:

$$\boldsymbol{\Sigma}_{\text{reg}} = \sigma_n^2 \mathbf{S}^{-1} + \alpha(R) \cdot \mathbf{I}$$

where the anisotropy ratio $R = \lambda_{\min} / \lambda_{\max}$ and:

$$\alpha(R) = \alpha_{\max} \cdot (1 - R)^2$$

The quadratic transfer function keeps $\alpha \approx 0$ for well-conditioned frontal tags ($R \to 1$) and smoothly ramps to $\alpha_{\max}$ for degenerate configurations ($R \to 0$).

#### Covariance Output

At convergence, the $6 \times 6$ pose covariance (Cramer-Rao lower bound) is extracted from the final normal equations:

$$\boldsymbol{\Sigma}_\text{pose} = \left(\sum_i \mathbf{J}_i^T \tilde{\mathbf{W}}_i \mathbf{J}_i\right)^{-1}$$

This encodes the full translational and rotational uncertainty and is returned alongside the refined pose.

---

## 5. Decoding Strategies

**Module:** `decoder.rs`, `strategy.rs`, `dictionaries.rs`

Each bit cell is sampled at its grid center via the homography DDA. The sampled intensity is compared against a per-cell adaptive threshold to produce a binary code (`strategy::bits_from_intensities`).

**Border width.** The detected quad is the outline of the black border, and a family's sample points are laid out for a one-bit border: $d$ data cells plus one border cell per side. A marker printed with a $b$-bit border (`decoder.marker_border_bits`, OpenCV's `markerBorderBits`) holds that layout in the inner $s = (d + 2)/(d + 2b)$ of its outline, so its points are sampled through $H \cdot \operatorname{diag}(s, s, 1)$: exact under perspective, where scaling the corners about their centroid is not. The scale retries (1.0, 0.9, 1.1) apply to that lattice, and the border evidence covers all $(d + 2b)^2 - d^2$ border cells. Kalibr's AprilGrid prints tag36h11 with $b = 2$, a 10-cell tag. Read with the default $b = 1$, it decoded only at the 0.9 retry, about 0.3 bit from its cells' edges. On a physically based render of it (σ 0.5 px blur, 0.2 mm ink, 20 px tags), declaring $b = 2$ takes recall from 54 % to 78 %. Undecodable candidates fall from 32 % to 8 % of the tags; the rest are fused with their connector squares.

**Nearest codeword.** The code is matched against all four rotations of every codeword in one branch-free pass: each entry yields the key $(\operatorname{popcount}(b \oplus c_i) \ll 16) \,|\, i$, and the minimum key is the nearest codeword, lowest index on ties. The pass is a vectorizable popcount-and-min, dispatched at runtime to `popcnt`/AVX2 or NEON; it is $O(\text{codes})$ per candidate, not a table lookup. (A multi-index-hash path exists for payloads above 36 bits; no shipped family uses it.)

**Acceptance.** A match stands when its distance is within the family budget (`decoder.max_hamming_error`, else the family default) and the marker's dark border ring passes its error budget (see [Pipeline §4d](pipeline.md#4d-border-ring-evidence)). A match past that budget but within half the family's minimum distance stands when its contradicting evidence is under 2 % of the marker's total (soft acceptance, [Pipeline §4e](pipeline.md#4e-soft-acceptance-within-unique-decoding)). Near misses within the family's recovery window — the largest distance random bits reach with probability ≤ 0.1 — get a refinement retry when the seed shows a dark ring.

---

## 6. Board-Level Pose Estimation

**Module:** `board.rs`, `charuco.rs`

Board pose estimation aggregates evidence from multiple detected tags into a single, more precise 6-DOF board pose. The solver backend (`RobustPoseSolver`) is shared by both board types; the two paths differ only in how they assemble the point correspondences.

---

### 6.1 AprilGrid: Tag-Corner Correspondences

**Struct:** `BoardEstimator`

Each visible tag contributes 4 point correspondences: its refined image corners paired with pre-computed 3D board-frame coordinates from `AprilGridTopology::obj_points`.

The board LM also estimates a **per-frame photometric inset** for each corner estimator (junction-pass corners vs. ERF corners), alternating with the pose; see §2.7.

The `group_size=4` parameter tells `RobustPoseSolver` that these 4 points belong to a rigid group — RANSAC hypotheses are drawn from whole tags, not individual corners, preventing degenerate single-tag hypotheses.

**Seed poses** are derived from each tag's individual Stage-5 pose by subtracting the tag's board-frame origin:

$$\mathbf{t}_{\text{board}} = \mathbf{t}_{\text{tag}} - \mathbf{R}_{\text{tag}} \, \mathbf{o}_{\text{tag}}$$

where $\mathbf{o}_{\text{tag}}$ is the tag's top-left corner in board coordinates.

---

### 6.2 ChAruco: Saddle-Point Correspondences

**Struct:** `CharucoRefiner`

ChAruco boards embed ArUco markers in alternating cells of a checkerboard. The interior checkerboard corners — *saddle points* — are sharper, more photometrically stable features than tag corners and are used as the primary measurement for board pose.

#### Board Geometry (Two-Layer Model)

| Layer | Feature | Coordinate Source |
| :--- | :--- | :--- |
| **A — Tags** | ArUco markers occupying cells where $(r+c)$ is even. Each tag fills `marker_length × marker_length` within its `square_length × square_length` cell. | `CharucoTopology::obj_points` |
| **B — Saddles** | Interior checkerboard corners at the outer corners of each square. Indexed as `sr*(cols-1)+sc` for grid position `(sr, sc)`. | `CharucoTopology::saddle_points` |

The white padding margin between a tag edge and its enclosing square corner is:

$$\delta = \frac{\text{square\_length} - \text{marker\_length}}{2}$$

This means saddle points are **outside** the tag's physical boundary — they cannot be obtained by interpolating the tag's own corners.

#### Saddle Prediction via Homography Extrapolation

Each tag stores a $3 \times 3$ homography mapping canonical coordinates $[-1, 1]^2$ to the tag's image corners. The canonical coordinates of a saddle at board position $(s_x, s_y)$ relative to a tag with top-left corner $(t_x, t_y)$ are:

$$u = \frac{2(s_x - t_x)}{\text{marker\_length}} - 1, \qquad v = \frac{2(s_y - t_y)}{\text{marker\_length}} - 1$$

Because the saddle is at the outer corner of the *enclosing square* (not the marker), $|u| > 1$ or $|v| > 1$ — the homography is evaluated *outside* its training domain. This is a valid linear extrapolation for the projective model and correctly maps to the saddle's image location.

The predicted image coordinates are:

$$\begin{bmatrix} x_h \\ y_h \\ w_h \end{bmatrix} = \mathbf{H} \begin{bmatrix} u \\ v \\ 1 \end{bmatrix}, \qquad (p_x, p_y) = (x_h / w_h, \; y_h / w_h)$$

#### Structure-Tensor Gate (saddle iteration deliberately omitted)

Sub-pixel refinement of the homography-predicted saddle was tried (Gauss-Newton on the structure-tensor / gradient pair, Förstner direct-solve) and **empirically falsified on this corpus** — the Newton step is quenched by structure-tensor scaling (`|step| ~ |∇I|/det(S) ~ 10⁻⁵ px`, below `f32` precision after the downstream cast), and applying Förstner regresses pose by ~4.5× on the `regression_board_hub::board_charuco_v1_golden_forstner` snapshot. The principled finding (the AprilGrid saddle-refinement negative is discussed in `docs/engineering/lessons/rotation-tail-and-edge-refinement.md`) is that the homography projection of step (1) is already as good as it gets on this dataset.

What survives is a determinant-based rejection of degenerate windows. The structure tensor $\mathbf{S}$ is accumulated over a $(2r+1) \times (2r+1)$ window using 3×3 Sobel kernels:

$$\mathbf{S} = \sum_{\mathbf{q} \in \mathcal{W}} \begin{bmatrix} g_x^2 & g_x g_y \\ g_x g_y & g_y^2 \end{bmatrix}\bigg|_\mathbf{q}, \qquad \det(\mathbf{S} + \mathbf{I}) < 10^{-3} \Rightarrow \text{reject}$$

The Tikhonov-regularised determinant $\det(\mathbf{S} + \mathbf{I})$ catches flat or low-conditioning neighborhoods (corners obscured by occlusion, motion blur, or grazing-angle foreshortening) before they reach the LO-RANSAC stage.

#### LO-RANSAC + AW-LM

Accepted saddles feed `RobustPoseSolver` with `group_size=1` (each saddle is independent). The solver runs LO-RANSAC followed by anisotropically-weighted Levenberg-Marquardt using the inverse structure tensor as the per-point information matrix. Returns `None` if fewer than 4 saddles survive.

**Memory model**: all scratch buffers (`img`, `obj`, `info`, `seeds`, `seen`, `touched`) are pre-allocated in `CharucoRefiner::new()`. `estimate()` performs zero heap allocations.
