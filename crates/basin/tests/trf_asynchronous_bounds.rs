//! Box-constrained TRF: some `x_i` reach `lower_i`/`upper_i` before
//! `max_k |g_k| · dist_k < tol_grad`.
//!
//! `x[0]` has unconstrained minimizer outside `[0, 1]` (`r₀ = x₀ − 2`), so
//! Newton is bound-limited and each accept multiplies `dist_0` by `≈ (1 − θ)`.
//! `x[1], x[2]` are independent 2D Rosenbrock (start `(−1.2, 1)`), so TRF
//! keeps iterating. Desired: [`TerminationReason::SolverConverged`] with
//! `x[0] ∈ (0, 1)` and `(x[1], x[2]) ≈ (1, 1)`. Straight-line `θ`-steps
//! (default `Trf`) drive `dist_0` toward underflow; `d²_0 = 1/dist_0`
//! diverges. Vec dense Cholesky does not reject `+∞` pivots, so that
//! backend typically stalls (`MaxIter`) rather than `SolverFailed`.
//! BCL first-hit reflection ([`Trf::with_reflection`]) leaves the bound
//! coordinate on the face without collapsing `dist` every accept.
//!
//! The exterior pull on `x[0]` is mild (`2`, not e.g. `100`) so face
//! Coleman–Li scaling stays finite enough for scaled-KKT to fire once
//! Rosenbrock is done; a harder pull can exhaust reflection `μ` retries
//! after the constrained min is already found.
//!
//! [`trf_without_reflection_stalls_when_some_coords_hit_bounds_before_others`]
//! locks in that default `Trf` (reflection off) does **not** solve this
//! instance: a stall or solver failure is a pass; unexpected KKT success
//! fails the test. [`trf_with_reflection_converges_when_some_coords_hit_bounds_before_others`]
//! is the opposite polarity.

use basin::problems::rosenbrock_residuals;
use basin::{
    BoxConstraints, CostFunction, DenseMatrix, Executor, Jacobian, NllsState,
    OptimizationResult, Residual, TerminationReason, Trf,
};

fn run_bound_then_rosenbrock(
    reflection: bool,
) -> OptimizationResult<NllsState<Vec<f64>>> {
    Executor::from_start(
        BoundThenRosenbrock::new(),
        Trf::new().with_reflection(reflection),
        vec![0.5, -1.2, 1.0],
    )
    .max_iter(200)
    .run()
    .unwrap()
}

/// Scaled-KKT stop with `x[0]` on the active upper face and Rosenbrock at `(1, 1)`.
fn mixed_bound_success(
    result: &OptimizationResult<NllsState<Vec<f64>>>,
) -> bool {
    if result.reason != TerminationReason::SolverConverged {
        return false;
    }
    let x = result.param();
    (x[0] - 1.0).abs() < 1e-3
        && (x[1] - 1.0).abs() < 1e-3
        && (x[2] - 1.0).abs() < 1e-3
}

/// `r = (x₀ − 2, 10(x₂ − x₁²), 1 − x₁)`. Bounds `[0,1] × [−2,2]²`.
struct BoundThenRosenbrock {
    lower: Vec<f64>,
    upper: Vec<f64>,
}

impl BoundThenRosenbrock {
    fn new() -> Self {
        Self {
            lower: vec![0.0, -2.0, -2.0],
            upper: vec![1.0, 2.0, 2.0],
        }
    }
}

impl CostFunction for BoundThenRosenbrock {
    type Param = Vec<f64>;
    type Output = f64;
    type Error = std::convert::Infallible;
    fn cost(&self, x: &Vec<f64>) -> Result<f64, std::convert::Infallible> {
        let r = self.residual(x)?;
        Ok(0.5 * r.iter().map(|v| v * v).sum::<f64>())
    }
}

impl Residual for BoundThenRosenbrock {
    type Param = Vec<f64>;
    type Output = Vec<f64>;
    type Error = std::convert::Infallible;
    fn residual(
        &self,
        x: &Vec<f64>,
    ) -> Result<Vec<f64>, std::convert::Infallible> {
        let mut rb = [0.0; 2];
        rosenbrock_residuals(&[x[1], x[2]], &mut rb);
        Ok(vec![x[0] - 2.0, rb[0], rb[1]])
    }
}

impl Jacobian for BoundThenRosenbrock {
    type Jacobian = DenseMatrix<f64>;
    fn jacobian(
        &self,
        x: &Vec<f64>,
    ) -> Result<DenseMatrix<f64>, std::convert::Infallible> {
        // Row-major 3×3: ∂r/∂x.
        // r0 = x0 − 2
        // r1 = 10(x2 − x1²), r2 = 1 − x1  (Rosenbrock in (x1, x2))
        let x1 = x[1];
        Ok(DenseMatrix::from_row_slice(
            3,
            3,
            &[1.0, 0.0, 0.0, 0.0, -20.0 * x1, 10.0, 0.0, -1.0, 0.0],
        ))
    }
}

impl BoxConstraints for BoundThenRosenbrock {
    fn lower(&self) -> &Vec<f64> {
        &self.lower
    }
    fn upper(&self) -> &Vec<f64> {
        &self.upper
    }
}

#[test]
fn trf_without_reflection_stalls_when_some_coords_hit_bounds_before_others() {
    let result = run_bound_then_rosenbrock(false);
    assert!(
        !mixed_bound_success(&result),
        "default step-back (reflection off) unexpectedly solved mixed \
         bounds; reason = {:?}; param = {:?}",
        result.reason,
        result.param()
    );
}

#[test]
fn trf_with_reflection_converges_when_some_coords_hit_bounds_before_others() {
    let result = run_bound_then_rosenbrock(true);
    assert!(
        mixed_bound_success(&result),
        "bound-limited x[0] while (x[1], x[2]) still far from (1, 1); \
         expected scaled-KKT stop with x ≈ (1, 1, 1), got {:?}; \
         param = {:?}; iters = {}",
        result.reason,
        result.param(),
        result.iter()
    );
    assert!(
        result.iter() < 100,
        "expected KKT stop well before max_iter=200; used {} iters",
        result.iter()
    );
}
