use crate::core::constraint::BoxConstraints;
use crate::core::inner::InitialState;
use crate::core::math::{
    AddDiagonalVectorInPlace, BoxAffineScaling, ComponentDivAssign, ComponentMapInPlace,
    ComponentMulAssign, Dot, GramMatrix, LinearSolveSpd, MatTransposeVec, MaxDiagonal,
    NegInPlace, NormSquared, Scalar, ScaledAdd,
};
use crate::core::problem::{Jacobian, Problem, Residual};
use crate::core::solver::Solver;
use crate::core::state::NllsState;
use crate::core::termination::TerminationReason;

/// Levenberg-Marquardt with box bounds (TRF, trust-region-reflective)
/// for nonlinear least-squares problems `min ½‖r(x)‖²` subject to
/// `lower ≤ x ≤ upper`. The first n-D box-constrained NLLS solver in
/// basin and the natural extension of [`LevenbergMarquardt`](super::LevenbergMarquardt)
/// to bounded problems.
///
/// # Algorithm
///
/// At each iteration the solver computes the Coleman-Li affine scaling
/// from Branch-Coleman-Li 1999: a diagonal trust-region matrix
/// `D = diag(|v|^{-1/2})` and a diagonal curvature correction
/// `C = D · diag(g) · J^v · D` (also diagonal, non-negative), and
/// solves the damped, scaled normal equations
///
/// ```text
/// (JᵀJ + diag(c) + μ · diag(d²)) h = −g
/// ```
///
/// via Cholesky on the SPD Gram. The unconstrained step `h` is then
/// scaled back into the open feasible region by the largest
/// `α ∈ (0, 1]` such that `x + α·h` stays inside `(lower, upper)`,
/// multiplied by a strict-interior factor `θ ≈ 0.99995`. The damping
/// `μ` adapts via the Nielsen smooth cubic gain-ratio update (the same
/// machinery as [`LevenbergMarquardt`](super::LevenbergMarquardt)), and
/// initial `μ₀ = τ · max diag(JᵀJ + diag(c))`.
///
/// The four-case dispatch defining `v(x)` and the elementwise diagonals
/// `d²[i] = 1/|v_i|` and `c[i] = |g_i|/|v_i|` (or 0 for infinite bounds)
/// follow Branch-Coleman-Li 1999 eqs (i)–(iv); see
/// `references/branch-coleman-li-1999/source.marker.md:43-72` and
/// `references/branch-coleman-li-1999/NOTES.md`.
///
/// # Reduction to LM
///
/// When `lower = -∞` and `upper = +∞` element-wise, the BCL scaling
/// reduces to `D = I`, `C = 0`, the step-back is a no-op, and the
/// algorithm becomes exactly Levenberg-Marquardt with Nielsen's μ-update:
/// same iterates, same convergence. `Trf` strictly subsumes
/// [`LevenbergMarquardt`](super::LevenbergMarquardt) at the trait-bound
/// level (the reverse is a compile error: LM bounds on
/// `Residual + Jacobian` only, not [`BoxConstraints`]).
///
/// # What basin's S6 ships, and what it doesn't
///
/// Basin's `Trf` is a deliberate simplification of the full STIR
/// algorithm in BCL §4. It ships:
///
/// - The Coleman-Li affine scaling matrix `D` and curvature correction
///   `C` (BCL eqs 2.1–2.6).
/// - LM-style μ-adaptation via Nielsen smooth cubic, in lieu of the
///   explicit trust-region radius `Δ` of BCL FIG.6.
/// - Strict-interior step-back to keep iterates in the *open* box
///   (`D` is undefined on a finite face).
/// - Optional bound handling behind
///   [`with_reflection`](Self::with_reflection) (default **off**). When
///   `x + h` would leave the open box (`τ_max < 1`; TR 93-1342 p.11 /
///   BCL FIG.2), contest truncated Newton, hat-space bounce, and
///   Cauchy `-D⁻²g`; pick by the cheap M-model (no extra `MatVec`);
///   one residual per attempt. Accept on Nielsen `ρ > 0`, or, when
///   `ρ ≤ 0` but `½‖r‖²` strictly falls, accept anyway (`μ` unchanged):
///   the cheap predicted reduction / `C`-numerator can be unusable near
///   a face. Unsuccessful trials multiply `μ` and re-solve `h` at the
///   same `x` in this `next_iter`. Cap:
///   [`with_max_inner_attempts`](Self::with_max_inner_attempts).
/// - First-order optimality termination via `‖v ⊙ Jᵀr‖_∞ ≤ tol_grad`.
///
/// What it does **not** ship:
///
/// - **STIR 2D subspace** (BCL FIG.5). The full-space subproblem is
///   solved each iteration. Adequate for small and medium dense and
///   sparse problems; large-scale Krylov inner solves wait for a
///   future session.
/// - **Explicit trust-region radius `Δ`** with Moré-Sorensen-style
///   λ-adaptation (BCL FIG.6). The LM-style μ-update is simpler and
///   reuses [`LevenbergMarquardt`](super::LevenbergMarquardt)'s
///   machinery.
/// - **Negative-curvature termination clause** (BCL §6). The
///   `‖D·g‖_∞ ≤ τ` clause alone is used; the curvature test would need
///   an eigendecomposition or Lanczos pass that isn't worth the
///   surface before STIR lands.
///
/// # Failure modes
///
/// - **Cholesky failure or unsuccessful-ρ exhaustion (reflection).**
///   The damped Gram is SPD for `μ > 0`; Cholesky retries bump
///   `μ ← μ·ν, ν ← 2ν`. With reflection on, `ρ ≤ 0` uses the same bump
///   and re-solves `h` (Coleman–Li: shrink the region, new subproblem
///   at the same iterate). Both share
///   [`with_max_inner_attempts`](Self::with_max_inner_attempts)
///   (default 50). Cap exhaustion or `μ` overflowing to `inf` returns
///   [`TerminationReason::SolverFailed`].
/// - **Boundary starting point.** `D` is undefined where `v_i = 0`
///   (i.e. on a finite face). [`init`](Solver::init) projects the
///   starting iterate strictly into `(lower, upper)` via
///   `BoxAffineScaling::project_strictly_inside`, so feasible-but-
///   on-boundary starts are silently corrected.
///
/// # Termination
///
/// Beyond the framework criteria
/// ([`MaxIter`](crate::core::termination::MaxIter),
/// [`CostTolerance`](crate::core::termination::CostTolerance),
/// [`ParamTolerance`](crate::core::termination::ParamTolerance), …),
/// the solver emits [`TerminationReason::SolverConverged`] when
/// `‖v ⊙ Jᵀr‖_∞ ≤ tol_grad` (equivalently `max_i |g_i| · |v_i|`,
/// where `v_i` is BCL's signed distance-to-bound). The metric goes to
/// zero at any KKT point (interior *or* face-active), so it works
/// uniformly across the corner/edge/interior cases. Collapses to
/// LM's `‖Jᵀr‖_∞` when no constraint is active. Default
/// `tol_grad = 1e-8`; set to `0.0` to disable the check.
///
/// TRF runs on [`NllsState`], which does
/// **not** impl [`GradientState`](crate::core::state::GradientState), so the
/// framework gradient criteria are a **compile error** rather than a silent
/// no-op; use [`with_tol_grad`](Self::with_tol_grad) above. This is the same
/// choice as [`LevenbergMarquardt`](super::LevenbergMarquardt): the L2-squared
/// [`GradientTolerance`](crate::core::termination::GradientTolerance) is the
/// wrong metric for NLLS, and
/// [`ProjectedGradientTolerance`](crate::core::termination::ProjectedGradientTolerance)
/// uses the unscaled projected-gradient measure rather than the scaled one
/// TRF's KKT test uses.
///
/// # Backends
///
/// LA-heavy: the default `Vec<f64>` backend (over the hand-rolled
/// [`DenseMatrix<f64>`](crate::DenseMatrix), via a pure-Rust Cholesky),
/// nalgebra (`DVector<f64>`/`DMatrix<f64>`), faer (`Col<f64>` /
/// `Mat<f64>`), and ndarray (`Array1<f64>`/`Array2<f64>`, the latter over
/// the same pure-Rust Cholesky) at the dense tier; nalgebra-sparse
/// (`DVector<f64>`/`CscMatrix<f64>`) and faer-sparse (`Col<f64>` /
/// `SparseColMat<usize, f64>`) at the sparse tier.
///
/// The sparse damping path requires the diagonal of `JᵀJ` to be in the
/// CSC pattern (always true when `J` has no zero columns); see
/// `AddDiagonalVectorInPlace`.
///
/// # State convention
///
/// Same as [`LevenbergMarquardt`](super::LevenbergMarquardt):
/// `state.cost` carries the LM convention `½‖r‖²`. The bound on `P`
/// includes [`BoxConstraints`] (which inherits
/// [`CostFunction`](crate::core::problem::CostFunction)) but the solver
/// never calls `cost()`; it computes `½‖r‖²` from the residual it
/// evaluates itself. Problems whose user-facing `cost()` uses an
/// unscaled `Σ rᵢ²` form (e.g.
/// [`BoothBoxedResiduals`](crate::problems::BoothBoxedResiduals)) will
/// see `state.cost()` differ from `problem.cost(state.param())` by a
/// factor of two; both go to zero at the optimum.
///
/// # Examples
///
/// See [`LevenbergMarquardt`](crate::LevenbergMarquardt) for the
/// `Residual` + `Jacobian` least-squares pattern; `Trf` additionally
/// requires the problem to implement `BoxConstraints` and is constructed
/// with `Trf::new()`.
pub struct Trf<V, M, F = f64> {
    tol_grad: F,
    tau: F,
    rstep: F,
    theta: F,
    reflection: bool,
    max_inner_attempts: u32,

    // Runtime state, populated by `init` and mutated by `next_iter`
    // through `&mut self`.
    mu: Option<F>,
    nu: F,

    // Residual and Jacobian caches across iterations, same shape as
    // [`LevenbergMarquardt`](super::LevenbergMarquardt). On accept the
    // trial residual is at the new iterate (so it's stashed) but the
    // Jacobian there is unknown (so it's cleared); on reject both are
    // unchanged at the current iterate (both stashed).
    r_cache: Option<V>,
    j_cache: Option<M>,
}

impl<V, M> Default for Trf<V, M> {
    fn default() -> Self {
        Self::new()
    }
}

impl<V, M> Trf<V, M> {
    /// `Trf` with the canonical defaults: `tol_grad = 1e-8`,
    /// `tau = 1e-3`, `rstep = 1e-10`, `theta = 0.99995`,
    /// `reflection = false`, `max_inner_attempts = 50`.
    pub fn new() -> Self {
        Self {
            tol_grad: 1e-8,
            tau: 1e-3,
            rstep: 1e-10,
            theta: 0.99995,
            reflection: false,
            max_inner_attempts: 50,
            mu: None,
            nu: 2.0,
            r_cache: None,
            j_cache: None,
        }
    }
}

impl<V, M, F: Scalar> Trf<V, M, F> {
    /// First-order optimality tolerance: emit
    /// [`TerminationReason::SolverConverged`] when
    /// `‖D · Jᵀr‖_∞ ≤ tol`. Set to `0.0` to disable. Default `1e-8`.
    pub fn with_tol_grad(mut self, tol: F) -> Self {
        assert!(tol >= F::zero(), "tol_grad must be ≥ 0");
        self.tol_grad = tol;
        self
    }

    /// Initial damping scale `τ` in `μ₀ = τ · max diag(JᵀJ + diag(c))`.
    /// Smaller (e.g. `1e-6`) when `x₀` is believed close to the
    /// optimum; larger (e.g. `1.0`) when far from it. Default `1e-3`.
    pub fn with_tau(mut self, tau: F) -> Self {
        assert!(tau > F::zero(), "tau must be > 0");
        self.tau = tau;
        self
    }

    /// Strict-interior projection scale at `init`. Components within
    /// `rstep · max(1, |bound|)` of a finite bound are nudged inward.
    /// Default `1e-10` is a small relative nudge off a finite face.
    pub fn with_rstep(mut self, rstep: F) -> Self {
        assert!(rstep > F::zero(), "rstep must be > 0");
        self.rstep = rstep;
        self
    }

    /// Strict-interior step-back factor: when the unconstrained step
    /// would land on or beyond a face, the actual step is scaled by
    /// `theta · τ_max` instead of `τ_max` to keep the iterate strictly
    /// inside. Must be in `(0, 1)`. Default `0.99995`.
    pub fn with_theta(mut self, theta: F) -> Self {
        assert!(
            theta > F::zero() && theta < F::one(),
            "theta must be in (0, 1), got {:?}",
            theta
        );
        self.theta = theta;
        self
    }

    /// Bound-constrained trial selection (BCL §2 / TR 93-1342). Default
    /// `false` keeps the historical straight-line `θ τ_max` step-back.
    ///
    /// Enable when some coordinates hit a finite face while others
    /// still have large scaled KKT residuals. With this on: contest
    /// only if `τ_max < 1`; pick truncated / bounce / Cauchy by the
    /// M-model; accept if `ρ > 0`, or if `½‖r‖²` strictly decreases
    /// when `ρ` is unusable; otherwise bump `μ` and re-solve `h` here.
    /// Cap: [`with_max_inner_attempts`](Self::with_max_inner_attempts).
    pub fn with_reflection(mut self, enabled: bool) -> Self {
        self.reflection = enabled;
        self
    }

    /// Maximum number of damping bumps inside a single outer iteration
    /// before giving up with [`TerminationReason::SolverFailed`]. Each
    /// bump multiplies μ by ν (initially 2) and doubles ν. Counts
    /// Cholesky retries and, with reflection on, `ρ ≤ 0` re-solves of
    /// `h`. Default `50`.
    pub fn with_max_inner_attempts(mut self, n: u32) -> Self {
        assert!(n > 0, "max_inner_attempts must be > 0");
        self.max_inner_attempts = n;
        self
    }
}

/// Largest `α ∈ (0, 1]` (times `theta` if a bound is hit) keeping
/// `x + α dir` in the open box, then nudge off any face by `rstep`.
fn trf_open_box_trial<V, F>(
    x: &V,
    dir: &V,
    lower: &V,
    upper: &V,
    theta: F,
    rstep: F,
) -> V
where
    F: Scalar,
    V: Clone + ScaledAdd<F> + BoxAffineScaling<F>,
{
    let tau = x.max_feasible_step(dir, lower, upper);
    let alpha = if tau >= F::one() {
        F::one()
    } else {
        theta * tau
    };
    let mut y = x.clone();
    y.scaled_add(alpha, dir);
    y.project_strictly_inside(lower, upper, rstep);
    y
}

/// True when BCL §2 step contest applies: reflection on and `x + h`
/// would leave the open box.
fn trf_should_contest_reflection<F: Scalar>(reflection: bool, tau_max: F) -> bool {
    reflection && tau_max < F::one()
}

/// Cheap M-model predicted decrease for bound-limited step selection
/// (no JᵀJ MatVec): `−gᵀs − ½μ‖Ds‖² − ½sᵀCs`. Larger is better.
fn trf_m_model_score<V, F>(
    g: &V,
    d_sq: &V,
    c_diag: &V,
    step: &V,
    mu: F,
    half: F,
) -> F
where
    F: Scalar,
    V: Dot<F> + BoxAffineScaling<F>,
{
    -g.dot(step)
        - half * mu * step.weighted_norm_squared(d_sq)
        - half * step.weighted_norm_squared(c_diag)
}

/// Constrained Cauchy direction `−g ⊘ d²` (BCL / SciPy `ag`).
fn trf_cauchy_direction<V, F>(g: &V, d_sq: &V) -> V
where
    V: Clone + ComponentDivAssign + NegInPlace,
{
    let mut ag = g.clone();
    ag.component_div_assign(d_sq);
    ag.neg_in_place();
    ag
}

/// Reflected search direction in original space: flip `p_h = D h` at the
/// first face hit, return `r = D⁻¹ p_h`.
fn trf_hat_bounce_direction<V, F>(
    h: &V,
    x: &V,
    d_sq: &V,
    lower: &V,
    upper: &V,
    tau_max: F,
) -> V
where
    F: Scalar,
    V: Clone
        + ComponentMulAssign
        + ComponentDivAssign
        + ComponentMapInPlace<F>
        + BoxAffineScaling<F>,
{
    let mut sqrt_d = d_sq.clone();
    sqrt_d.component_map_in_place(|d| d.sqrt());
    let mut p_h = h.clone();
    p_h.component_mul_assign(&sqrt_d);
    p_h.negate_hitting_components(x, lower, upper, tau_max);
    let mut r = p_h;
    r.component_div_assign(&sqrt_d);
    r
}

/// Among truncated Newton, hat bounce, and Cauchy trials, pick the largest
/// [`trf_m_model_score`]. Falls back to truncated Newton if none are finite.
fn trf_select_reflection_trial<V, F>(
    x: &V,
    h: &V,
    g: &V,
    d_sq: &V,
    c_diag: &V,
    lower: &V,
    upper: &V,
    tau_max: F,
    theta: F,
    rstep: F,
    mu: F,
    half: F,
) -> V
where
    F: Scalar,
    V: Clone
        + ScaledAdd<F>
        + ComponentDivAssign
        + ComponentMulAssign
        + ComponentMapInPlace<F>
        + NegInPlace
        + Dot<F>
        + BoxAffineScaling<F>
        + NormSquared<F>,
{
    let mut best: Option<(V, F)> = None;
    let consider = |x_trial: V, best: &mut Option<(V, F)>| {
        let s = trf_step_displacement(x, &x_trial);
        let score = trf_m_model_score(g, d_sq, c_diag, &s, mu, half);
        if score.is_finite() && best.as_ref().is_none_or(|(_, bs)| score > *bs) {
            *best = Some((x_trial, score));
        }
    };

    let truncated = trf_open_box_trial(x, h, lower, upper, theta, rstep);
    consider(truncated.clone(), &mut best);

    let h_sq = h.norm_squared();
    if h_sq > F::zero() && h_sq.is_finite() {
        let r = trf_hat_bounce_direction(h, x, d_sq, lower, upper, tau_max);
        let mut x_on_bound = x.clone();
        x_on_bound.scaled_add(tau_max, h);
        consider(
            trf_open_box_trial(&x_on_bound, &r, lower, upper, theta, rstep),
            &mut best,
        );
    }

    let ag = trf_cauchy_direction::<V, F>(g, d_sq);
    consider(
        trf_open_box_trial(x, &ag, lower, upper, theta, rstep),
        &mut best,
    );

    best.map(|(x_trial, _)| x_trial).unwrap_or(truncated)
}

/// Default TRF: Nielsen `ρ > 0`. Reflection: also accept a strict
/// decrease in `½‖r‖²` when `ρ ≤ 0` (face-active `C` / cheap predicted
/// can make the ratio unusable). Stationary `f_trial == prev_cost` is
/// still a reject so the iterate cannot freeze on a no-op.
fn trf_accepts_trial<F: Scalar>(
    rho: F,
    f_trial: F,
    prev_cost: F,
    reflection: bool,
) -> bool {
    if rho > F::zero() {
        return true;
    }
    reflection && f_trial < prev_cost
}

/// Predicted reduction and `½ sᵀ C s` for the Nielsen gain ratio.
/// Straight-line `s = α h` uses the `(M + μ D²) h = −g` identity (no
/// MatVec). A reflected / Cauchy `s` uses `−gᵀs − ½ μ ‖D·s‖²`.
fn trf_gain_terms<V, F>(
    used_reflection: bool,
    x: &V,
    x_trial: &V,
    h: &V,
    g: &V,
    d_sq: &V,
    c_diag: &V,
    tau_max: F,
    theta: F,
    mu: F,
    half: F,
) -> (F, F)
where
    F: Scalar,
    V: Clone + ScaledAdd<F> + Dot<F> + BoxAffineScaling<F>,
{
    if used_reflection {
        let s = trf_step_displacement(x, x_trial);
        let predicted =
            -g.dot(&s) - half * mu * s.weighted_norm_squared(d_sq);
        let half_s_t_c_s = half * s.weighted_norm_squared(c_diag);
        (predicted, half_s_t_c_s)
    } else {
        let alpha = if tau_max >= F::one() {
            F::one()
        } else {
            theta * tau_max
        };
        let h_t_g = h.dot(g);
        let dh_norm_sq = h.weighted_norm_squared(d_sq);
        let predicted = -alpha * (F::one() - half * alpha) * h_t_g
            + half * alpha * alpha * mu * dh_norm_sq;
        let half_s_t_c_s =
            half * alpha * alpha * h.weighted_norm_squared(c_diag);
        (predicted, half_s_t_c_s)
    }
}

/// BCL quadratic model `ψ(s) = gᵀs + ½ sᵀ C s` (TR 93-1342 p.11). Unit-tested
/// alongside the M-model score used for step selection.
#[allow(dead_code)]
fn trf_psi_model<V, F>(g: &V, c_diag: &V, step: &V, half: F) -> F
where
    F: Scalar,
    V: Dot<F> + BoxAffineScaling<F>,
{
    g.dot(step) + half * step.weighted_norm_squared(c_diag)
}

/// Displacement `s = x_trial − x`.
fn trf_step_displacement<V, F>(x: &V, x_trial: &V) -> V
where
    F: Scalar,
    V: Clone + ScaledAdd<F>,
{
    let mut s = x_trial.clone();
    s.scaled_add(-F::one(), x);
    s
}

impl<V, M, F> InitialState<V> for Trf<V, M, F>
where
    F: Scalar,
    V: Clone,
{
    type State = NllsState<V, F>;
    fn seed(&self, x: &V) -> Self::State {
        NllsState::new(x.clone())
    }
}

impl<P, V, M, F> Solver<P, NllsState<V, F>> for Trf<V, M, F>
where
    F: Scalar,
    P: Residual<Param = V, Output = V>
        + Jacobian<Jacobian = M>
        + BoxConstraints<Param = V>,
    V: ScaledAdd<F>
        + ComponentDivAssign
        + ComponentMulAssign
        + ComponentMapInPlace<F>
        + NormSquared<F>
        + NegInPlace
        + Dot<F>
        + BoxAffineScaling<F>
        + Clone,
    M: GramMatrix
        + MatTransposeVec<V>
        + LinearSolveSpd<V>
        + AddDiagonalVectorInPlace<V>
        + MaxDiagonal<F>
        + Clone,
{
    type Error = <P as Residual>::Error;

    fn init(
        &mut self,
        problem: &mut Problem<P>,
        mut state: NllsState<V, F>,
    ) -> Result<NllsState<V, F>, Self::Error> {
        // Project the starting iterate strictly into (lower, upper).
        // D is undefined where v_i = 0 (a finite face), so an
        // on-boundary or infeasible start is silently corrected.
        state.param.project_strictly_inside(
            problem.inner().lower(),
            problem.inner().upper(),
            self.rstep,
        );

        let (r, j) = problem.residual_and_jacobian(&state.param)?;
        state.cost = Some(F::from_f64(0.5).unwrap() * r.norm_squared());

        // μ₀ = τ · max diag(JᵀJ + diag(c)). The C-correction is
        // typically small; the τ · max diag scaling matches Nielsen's
        // recommendation for LM, generalized to the BCL M-matrix.
        let g = j.mat_transpose_vec(&r);
        let mut d_sq = state.param.clone();
        let mut c_diag = state.param.clone();
        state.param.compute_cl_scaling(
            &g,
            problem.inner().lower(),
            problem.inner().upper(),
            &mut d_sq,
            &mut c_diag,
        );

        let mut a = j.gram();
        a.add_diagonal_vector_in_place(&c_diag);
        let max_diag = a.max_diagonal().max(F::one());
        self.mu = Some(self.tau * max_diag);
        self.nu = F::from_f64(2.0).unwrap();
        self.r_cache = Some(r);
        self.j_cache = Some(j);
        Ok(state)
    }

    fn next_iter(
        &mut self,
        problem: &mut Problem<P>,
        mut state: NllsState<V, F>,
    ) -> Result<(NllsState<V, F>, Option<TerminationReason>), Self::Error> {
        // Use cached `r`/`J` when available (set by init or by the
        // previous accept-or-reject branch). Only count an eval when the
        // cache misses.
        let r = match self.r_cache.take() {
            Some(r) => r,
            None => problem.residual(&state.param)?,
        };
        let j = match self.j_cache.take() {
            Some(j) => j,
            None => problem.jacobian(&state.param)?,
        };

        let g = j.mat_transpose_vec(&r);

        // Compute the Coleman-Li affine scaling diagonals at the
        // current iterate. d_sq[i] = 1/|v_i|, c_diag[i] = |g_i|/|v_i|
        // (or 0 for infinite bounds).
        let mut d_sq = state.param.clone();
        let mut c_diag = state.param.clone();
        state.param.compute_cl_scaling(
            &g,
            problem.inner().lower(),
            problem.inner().upper(),
            &mut d_sq,
            &mut c_diag,
        );

        // First-order optimality: ‖v ⊙ Jᵀr‖_∞ ≤ tol_grad, equal to
        // `max_i |g_i| / d_sq_i` in our representation (since
        // `d_sq[i] = 1/|v_i|`). Goes to zero at any KKT point, interior
        // *or* face-active. Collapses to LM's `‖Jᵀr‖_∞` when bounds are
        // infinite (then `|v_i| = 1`, `d_sq = 1`, division is identity).
        if self.tol_grad > F::zero()
            && g.cl_kkt_inf_norm(&d_sq) <= self.tol_grad
        {
            // Restore caches; init resets them on each reuse, but
            // mirroring LM's pattern keeps the contract uniform.
            self.r_cache = Some(r);
            self.j_cache = Some(j);
            return Ok((state, Some(TerminationReason::SolverConverged)));
        }

        let mut neg_g = g.clone();
        neg_g.neg_in_place();

        let m = j.gram();

        let mut mu = self
            .mu
            .expect("mu not set: Solver::init must run before next_iter");
        let mut nu = self.nu;

        // Solve (JᵀJ + diag(c) + μ·diag(d_sq)) h = −g. With reflection
        // on, unsuccessful ρ bumps μ and repeats here (TR 93-1342 /
        // BCL: shrink the region, new subproblem at the same x). Default
        // TRF still takes one trial per next_iter.
        let two = F::from_f64(2.0).unwrap();
        let half = F::from_f64(0.5).unwrap();
        let one_third = F::from_f64(1.0 / 3.0).unwrap();
        let prev_cost = state
            .cost
            .expect("cost not set: Solver::init must run before next_iter");
        let lower = problem.inner().lower().clone();
        let upper = problem.inner().upper().clone();
        let mut attempts: u32 = 0;

        loop {
            let h = loop {
                let mut a_damped = m.clone();
                let mut damping_vec = c_diag.clone();
                damping_vec.scaled_add(mu, &d_sq);
                a_damped.add_diagonal_vector_in_place(&damping_vec);
                match a_damped.solve_spd(&neg_g) {
                    Ok(step) => break step,
                    Err(_) => {
                        attempts += 1;
                        if attempts >= self.max_inner_attempts
                            || !mu.is_finite()
                        {
                            self.mu = Some(mu);
                            self.nu = nu;
                            self.r_cache = Some(r);
                            self.j_cache = Some(j);
                            return Ok((
                                state,
                                Some(TerminationReason::SolverFailed),
                            ));
                        }
                        mu = mu * nu;
                        nu = nu * two;
                    }
                }
            };

            // Default: θ τ_max. Reflection: contest only if x+h leaves
            // the box (τ_max < 1).
            let tau_max = state.param.max_feasible_step(&h, &lower, &upper);
            let used_reflection =
                trf_should_contest_reflection(self.reflection, tau_max);
            let x_trial = if used_reflection {
                trf_select_reflection_trial(
                    &state.param,
                    &h,
                    &g,
                    &d_sq,
                    &c_diag,
                    &lower,
                    &upper,
                    tau_max,
                    self.theta,
                    self.rstep,
                    mu,
                    half,
                )
            } else {
                trf_open_box_trial(
                    &state.param,
                    &h,
                    &lower,
                    &upper,
                    self.theta,
                    self.rstep,
                )
            };

            let r_trial = problem.residual(&x_trial)?;
            let f_trial = half * r_trial.norm_squared();

            // BCL gain ratio: actual = Δf − ½ sᵀ C s. Straight-line
            // s = α h uses (M + μ D²) h = −g so JᵀJ never needs MatVec.
            let (predicted, half_s_t_c_s) = trf_gain_terms(
                used_reflection,
                &state.param,
                &x_trial,
                &h,
                &g,
                &d_sq,
                &c_diag,
                tau_max,
                self.theta,
                mu,
                half,
            );
            let actual = prev_cost - f_trial - half_s_t_c_s;
            let rho = if predicted > F::zero() {
                actual / predicted
            } else {
                F::zero()
            };

            if trf_accepts_trial(rho, f_trial, prev_cost, self.reflection) {
                state.param = x_trial;
                state.cost = Some(f_trial);
                if rho > F::zero() {
                    let factor = F::one() - (two * rho - F::one()).powi(3);
                    mu = mu * factor.max(one_third);
                }
                nu = two;
                self.r_cache = Some(r_trial);
                self.j_cache = None;
                self.mu = Some(mu);
                self.nu = nu;
                return Ok((state, None));
            }

            mu = mu * nu;
            nu = nu * two;
            if !self.reflection {
                self.r_cache = Some(r);
                self.j_cache = Some(j);
                self.mu = Some(mu);
                self.nu = nu;
                return Ok((state, None));
            }
            attempts += 1;
            if attempts >= self.max_inner_attempts || !mu.is_finite() {
                self.mu = Some(mu);
                self.nu = nu;
                self.r_cache = Some(r);
                self.j_cache = Some(j);
                return Ok((state, Some(TerminationReason::SolverFailed)));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const THETA: f64 = 0.99995;
    const RSTEP: f64 = 1e-10;

    #[test]
    fn should_contest_reflection_only_when_enabled_and_tau_below_one() {
        assert!(!trf_should_contest_reflection(false, 0.5));
        assert!(!trf_should_contest_reflection(true, 1.0));
        assert!(!trf_should_contest_reflection(true, 1.0001));
        assert!(trf_should_contest_reflection(true, 0.999));
    }

    #[test]
    fn m_model_score_matches_hand_formula() {
        let g = vec![2.0, -1.0];
        let d_sq = vec![4.0, 1.0];
        let c_diag = vec![0.5, 2.0];
        let s = vec![0.3, -0.4];
        let mu = 0.1;
        let half = 0.5;
        let expected: f64 = -g.dot(&s)
            - half * mu * s.weighted_norm_squared(&d_sq)
            - half * s.weighted_norm_squared(&c_diag);
        assert!(
            (trf_m_model_score(&g, &d_sq, &c_diag, &s, mu, half) - expected).abs()
                < 1e-12
        );
    }

    #[test]
    fn psi_model_matches_hand_formula() {
        let g = vec![1.0, 2.0];
        let c_diag = vec![0.25, 0.5];
        let s = vec![-0.2, 0.3];
        let half = 0.5;
        let expected: f64 = g.dot(&s) + half * s.weighted_norm_squared(&c_diag);
        assert!((trf_psi_model(&g, &c_diag, &s, half) - expected).abs() < 1e-12);
    }

    #[test]
    fn open_box_trial_uses_full_step_when_tau_ge_one() {
        let x = vec![0.0, 0.0];
        let dir = vec![0.1, 0.1];
        let lower = vec![-1.0, -1.0];
        let upper = vec![1.0, 1.0];
        let y = trf_open_box_trial(&x, &dir, &lower, &upper, THETA, RSTEP);
        assert!((y[0] - 0.1).abs() < 1e-12);
        assert!((y[1] - 0.1).abs() < 1e-12);
    }

    #[test]
    fn open_box_trial_scales_by_theta_tau_when_face_limited() {
        // x = 0, dir = (1, 2), box [-1, 1]² → τ = 0.5, α = θ·τ.
        let x = vec![0.0, 0.0];
        let dir = vec![1.0, 2.0];
        let lower = vec![-1.0, -1.0];
        let upper = vec![1.0, 1.0];
        let tau = x.max_feasible_step(&dir, &lower, &upper);
        let y = trf_open_box_trial(&x, &dir, &lower, &upper, THETA, RSTEP);
        let alpha = THETA * tau;
        assert!((y[0] - alpha).abs() < 1e-12);
        assert!((y[1] - 2.0 * alpha).abs() < 1e-12);
    }

    #[test]
    fn open_box_trial_stays_strictly_below_upper_bound() {
        let x = vec![0.0];
        let dir = vec![1.0];
        let lower = vec![0.0];
        let upper = vec![1.0];
        let y = trf_open_box_trial(&x, &dir, &lower, &upper, THETA, RSTEP);
        assert!(y[0] < upper[0]);
        assert!(y[0] > x[0]);
    }

    #[test]
    fn cauchy_direction_is_minus_g_over_d_sq() {
        let g = vec![2.0, -4.0];
        let d_sq = vec![0.5, 2.0];
        let ag = trf_cauchy_direction::<Vec<f64>, f64>(&g, &d_sq);
        assert!((ag[0] + 4.0).abs() < 1e-12);
        assert!((ag[1] - 2.0).abs() < 1e-12);
    }

    #[test]
    fn accepts_trial_when_rho_positive_or_reflection_f_decreases() {
        assert!(trf_accepts_trial(0.5, 2.0, 1.0, false));
        assert!(!trf_accepts_trial(0.0, 2.0, 1.0, false));
        assert!(!trf_accepts_trial(0.0, 1.0, 1.0, true));
        assert!(trf_accepts_trial(0.0, 0.9, 1.0, true));
        assert!(!trf_accepts_trial(0.0, 0.9, 1.0, false));
    }

    #[test]
    fn select_reflection_trial_picks_highest_m_model_score() {
        let x = vec![0.5, 0.0];
        let h = vec![1.0, 2.0];
        let g = vec![-1.0, -1.0];
        let lower = vec![0.0, -2.0];
        let upper = vec![1.0, 2.0];
        let mut d_sq = x.clone();
        let mut c_diag = x.clone();
        x.compute_cl_scaling(&g, &lower, &upper, &mut d_sq, &mut c_diag);
        let tau = x.max_feasible_step(&h, &lower, &upper);

        let truncated =
            trf_open_box_trial(&x, &h, &lower, &upper, THETA, RSTEP);
        let cauchy = trf_open_box_trial(
            &x,
            &trf_cauchy_direction::<Vec<f64>, f64>(&g, &d_sq),
            &lower,
            &upper,
            THETA,
            RSTEP,
        );
        let s_trunc = trf_step_displacement(&x, &truncated);
        let s_cauchy = trf_step_displacement(&x, &cauchy);
        let score_trunc =
            trf_m_model_score(&g, &d_sq, &c_diag, &s_trunc, 0.01, 0.5);
        let score_cauchy =
            trf_m_model_score(&g, &d_sq, &c_diag, &s_cauchy, 0.01, 0.5);

        let picked = trf_select_reflection_trial(
            &x, &h, &g, &d_sq, &c_diag, &lower, &upper, tau, THETA, RSTEP,
            0.01, 0.5,
        );
        let s_picked = trf_step_displacement(&x, &picked);
        let score_picked =
            trf_m_model_score(&g, &d_sq, &c_diag, &s_picked, 0.01, 0.5);
        let best = score_trunc.max(score_cauchy);
        assert!((score_picked - best).abs() < 1e-9, "score_picked = {score_picked}, best = {best}");
    }

    #[test]
    fn hat_bounce_uses_hat_stride_for_binding_set() {
        // With anisotropic d², the first face hit is determined from p_h = D h,
        // not h. Here p_h = (2, 2) so both components bind at τ = 0.5; an
        // x-space flip would only negate component 1.
        let x = vec![0.0, 0.0];
        let h = vec![1.0, 2.0];
        let lower = vec![-1.0, -1.0];
        let upper = vec![1.0, 1.0];
        let tau = x.max_feasible_step(&h, &lower, &upper);
        let d_sq = vec![4.0, 1.0];

        let mut x_flip = h.clone();
        x_flip.negate_hitting_components(&x, &lower, &upper, tau);
        let hat = trf_hat_bounce_direction(&h, &x, &d_sq, &lower, &upper, tau);

        assert!((x_flip[0] - 1.0_f64).abs() < 1e-12);
        assert!((x_flip[1] + 2.0_f64).abs() < 1e-12);
        assert!((hat[0] + 1.0_f64).abs() < 1e-12);
        assert!((hat[1] + 2.0_f64).abs() < 1e-12);
    }

    #[test]
    fn hat_bounce_matches_x_flip_when_d_sq_is_uniform() {
        let x = vec![0.0, 0.0];
        let h = vec![1.0, 2.0];
        let lower = vec![-1.0, -1.0];
        let upper = vec![1.0, 1.0];
        let tau = x.max_feasible_step(&h, &lower, &upper);
        let d_sq = vec![1.0, 1.0];

        let mut x_flip = h.clone();
        x_flip.negate_hitting_components(&x, &lower, &upper, tau);
        let hat = trf_hat_bounce_direction(&h, &x, &d_sq, &lower, &upper, tau);
        assert_eq!(hat, x_flip);
    }

    #[test]
    fn reflected_trial_differs_from_truncated_newton_on_face_limited_step() {
        let x = vec![0.5, 0.0];
        let h = vec![1.0, 2.0];
        let g = vec![-1.0, -1.0];
        let lower = vec![0.0, -2.0];
        let upper = vec![1.0, 2.0];
        let mut d_sq = x.clone();
        let mut c_diag = x.clone();
        x.compute_cl_scaling(&g, &lower, &upper, &mut d_sq, &mut c_diag);
        let tau = x.max_feasible_step(&h, &lower, &upper);
        assert!(tau < 1.0);

        let truncated =
            trf_open_box_trial(&x, &h, &lower, &upper, THETA, RSTEP);
        let r = trf_hat_bounce_direction(&h, &x, &d_sq, &lower, &upper, tau);
        let mut x_on_bound = x.clone();
        x_on_bound[0] += tau * h[0];
        x_on_bound[1] += tau * h[1];
        let reflected = trf_open_box_trial(
            &x_on_bound, &r, &lower, &upper, THETA, RSTEP,
        );

        assert_ne!(truncated, reflected);
    }
}
