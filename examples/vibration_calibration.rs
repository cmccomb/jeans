//! Fit a two-mode vibration model to a synthetic frequency sweep.
//!
//! Run with `cargo run --release --example vibration_calibration`.

use async_trait::async_trait;
use jeans::ops::{AsyncProblem, ProblemBounds, ProblemResult};
use jeans::r#async::AsyncBatchEvaluator;
use jeans::{RealGa, StopCondition};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use std::error::Error;
use std::time::Duration;

// Each mode has a natural frequency in Hz, a damping ratio, and a static gain.
// The frequency bounds keep the first and second resonances in distinct bands.
const REFERENCE: [f64; 6] = [9.4, 0.038, 0.84, 20.1, 0.062, 0.43];
const LOWER: [f64; 6] = [7.0, 0.015, 0.25, 17.0, 0.020, 0.15];
const UPPER: [f64; 6] = [12.0, 0.10, 1.50, 24.0, 0.14, 0.90];
const CONCURRENT_EVALUATIONS: usize = 12;

struct Sample {
    frequency_hz: f64,
    amplitude: f64,
}

struct Calibration {
    training: Vec<Sample>,
}

impl ProblemBounds for Calibration {
    fn dimensions(&self) -> usize {
        LOWER.len()
    }

    fn lower_bounds(&self) -> &[f64] {
        &LOWER
    }

    fn upper_bounds(&self) -> &[f64] {
        &UPPER
    }
}

#[async_trait]
impl AsyncProblem for Calibration {
    async fn evaluate_async(&self, parameters: &[f64]) -> ProblemResult<f64> {
        self.validate_candidate_length(parameters.len())?;
        // Simulated solver-service latency varies by candidate. The modal
        // response below is computed locally, with no network calls.
        let latency_ms = 1.0 + 0.6 * (parameters[0] - LOWER[0]);
        tokio::time::sleep(Duration::from_secs_f64(latency_ms / 1_000.0)).await;
        Ok(relative_squared_error(parameters, &self.training))
    }
}

fn modal_response(frequency_hz: f64, natural_hz: f64, damping: f64, gain: f64) -> (f64, f64) {
    let ratio = frequency_hz / natural_hz;
    let real = 1.0 - ratio.powi(2);
    let imag = 2.0 * damping * ratio;
    let denominator = real.powi(2) + imag.powi(2);
    (gain * real / denominator, -gain * imag / denominator)
}

fn amplitude(parameters: &[f64], frequency_hz: f64) -> f64 {
    let first = modal_response(frequency_hz, parameters[0], parameters[1], parameters[2]);
    let second = modal_response(frequency_hz, parameters[3], parameters[4], parameters[5]);
    (first.0 + second.0).hypot(first.1 + second.1)
}

fn relative_squared_error(parameters: &[f64], samples: &[Sample]) -> f64 {
    let total: f64 = samples
        .iter()
        .map(|sample| {
            let predicted = amplitude(parameters, sample.frequency_hz);
            ((predicted - sample.amplitude) / sample.amplitude).powi(2)
        })
        .sum();
    #[allow(clippy::cast_precision_loss)]
    let count = samples.len() as f64;
    total / count
}

fn main() -> Result<(), Box<dyn Error>> {
    let mut noise = StdRng::seed_from_u64(79);
    let training = (0..=48)
        .map(|index| {
            let frequency_hz = 4.0 + 0.5 * f64::from(index);
            Sample {
                frequency_hz,
                amplitude: amplitude(&REFERENCE, frequency_hz)
                    * (1.0 + noise.gen_range(-0.01, 0.01)),
            }
        })
        .collect::<Vec<_>>();
    // Check the fit on separate frequencies with clean synthetic responses.
    let holdout = (0..48)
        .map(|index| {
            let frequency_hz = 4.25 + 0.5 * f64::from(index);
            Sample {
                frequency_hz,
                amplitude: amplitude(&REFERENCE, frequency_hz),
            }
        })
        .collect::<Vec<_>>();
    println!(
        "Fitting {} noisy measurements with {CONCURRENT_EVALUATIONS} concurrent evaluations",
        training.len()
    );
    let evaluator = AsyncBatchEvaluator::with_max_concurrency(
        Calibration { training },
        CONCURRENT_EVALUATIONS,
    )?;
    let mut engine = RealGa::builder(evaluator)
        .population_size(72)
        .stop_condition(StopCondition::max_generations(100))
        .build()?;
    let mut rng = StdRng::seed_from_u64(1_137);
    let report = engine.run(&mut rng)?;

    let baseline: [f64; LOWER.len()] =
        std::array::from_fn(|index| LOWER[index].midpoint(UPPER[index]));
    let baseline_error = relative_squared_error(&baseline, &holdout).sqrt() * 100.0;
    let holdout_error = relative_squared_error(&report.best_solution, &holdout).sqrt() * 100.0;
    println!("Parameter               Reference    Fitted");
    for ((name, reference), fitted) in [
        "First resonance (Hz)",
        "First damping ratio",
        "First static gain",
        "Second resonance (Hz)",
        "Second damping ratio",
        "Second static gain",
    ]
    .iter()
    .zip(REFERENCE)
    .zip(&report.best_solution)
    {
        println!("{name:22}  {reference:9.4}  {fitted:8.4}");
    }
    println!(
        "Training relative RMS error {:5.2}%",
        100.0 * report.best_fitness.sqrt()
    );
    println!(
        "Holdout relative RMS error {holdout_error:5.2}% over {} frequencies",
        holdout.len()
    );
    println!("Midpoint baseline holdout error {baseline_error:5.2}%");
    Ok(())
}
