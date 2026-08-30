//! Small Vec TRF cases for [`Trf::with_reflection`]: Booth-style corners
//! live in `trf_vec.rs`. This file covers a 2-D face-plus-interior
//! residual, a first-step bound hit, and a start already on a face.
//! Default TRF already solves the separable 2-D instance below. The
//! 3-D Rosenbrock stall (`trf_asynchronous_bounds.rs`) documents why
//! default step-back fails; it is not a reflection convergence target.

use basin::{
    BoxConstraints, CostFunction, DenseMatrix, Executor, Jacobian, NllsState,
    OptimizationResult, Residual, TerminationReason, Trf,
};

/// `r = (x₀ − 100, x₁ − 0.3)` on `[0, 1] × [−2, 2]`. Constrained min is
/// the face-interior point `(1, 0.3)`.
struct BoundThenInterior {
    lower: Vec<f64>,
    upper: Vec<f64>,
}

impl BoundThenInterior {
    fn new() -> Self {
        Self {
            lower: vec![0.0, -2.0],
            upper: vec![1.0, 2.0],
        }
    }
}

impl CostFunction for BoundThenInterior {
    type Param = Vec<f64>;
    type Output = f64;
    type Error = std::convert::Infallible;
    fn cost(&self, x: &Vec<f64>) -> Result<f64, std::convert::Infallible> {
        let r = self.residual(x)?;
        Ok(0.5 * r.iter().map(|v| v * v).sum::<f64>())
    }
}

impl Residual for BoundThenInterior {
    type Param = Vec<f64>;
    type Output = Vec<f64>;
    type Error = std::convert::Infallible;
    fn residual(
        &self,
        x: &Vec<f64>,
    ) -> Result<Vec<f64>, std::convert::Infallible> {
        Ok(vec![x[0] - 100.0, x[1] - 0.3])
    }
}

impl Jacobian for BoundThenInterior {
    type Jacobian = DenseMatrix<f64>;
    fn jacobian(
        &self,
        _x: &Vec<f64>,
    ) -> Result<DenseMatrix<f64>, std::convert::Infallible> {
        Ok(DenseMatrix::from_row_slice(2, 2, &[1.0, 0.0, 0.0, 1.0]))
    }
}

impl BoxConstraints for BoundThenInterior {
    fn lower(&self) -> &Vec<f64> {
        &self.lower
    }
    fn upper(&self) -> &Vec<f64> {
        &self.upper
    }
}

fn run(
    reflection: bool,
    x0: Vec<f64>,
    max_iter: u64,
) -> OptimizationResult<NllsState<Vec<f64>>> {
    Executor::from_start(
        BoundThenInterior::new(),
        Trf::new().with_reflection(reflection),
        x0,
    )
    .max_iter(max_iter)
    .run()
    .unwrap()
}

fn at_face_and_interior(x: &[f64]) -> bool {
    (x[0] - 1.0).abs() < 1e-3 && (x[1] - 0.3).abs() < 1e-3
}

#[test]
fn trf_with_reflection_reaches_2d_face_plus_interior() {
    let result = run(true, vec![0.5, 0.0], 2000);
    assert!(
        at_face_and_interior(result.param()),
        "expected x ≈ (1, 0.3); reason = {:?}; param = {:?}",
        result.reason,
        result.param()
    );
}

#[test]
fn trf_with_reflection_first_step_moves_free_coordinate() {
    // One `next_iter` after init: stay strictly inside and move both
    // the active-face coordinate and the free coordinate.
    let start = vec![0.5, 0.0];
    let off = Executor::from_start(
        BoundThenInterior::new(),
        Trf::new(),
        start.clone(),
    )
    .max_iter(1)
    .run()
    .unwrap();
    let on = Executor::from_start(
        BoundThenInterior::new(),
        Trf::new().with_reflection(true),
        start.clone(),
    )
    .max_iter(1)
    .run()
    .unwrap();

    assert_eq!(off.reason, TerminationReason::MaxIter);
    assert_eq!(on.reason, TerminationReason::MaxIter);
    assert!(
        on.param()[0] > start[0] && on.param()[0] < 1.0,
        "first reflected step should move x[0] toward the active face \
         while staying strictly inside; got {:?}",
        on.param()
    );
    assert!(
        on.param()[1] > start[1],
        "first reflected step should not freeze the free coordinate; \
         off = {:?}, on = {:?}",
        off.param(),
        on.param()
    );
}

#[test]
fn trf_with_reflection_reaches_optimum_from_near_face() {
    let result = run(true, vec![1.0 - 1e-8, -1.0], 2000);
    assert!(
        at_face_and_interior(result.param()),
        "expected x ≈ (1, 0.3); reason = {:?}; param = {:?}",
        result.reason,
        result.param()
    );
}
