//! The options of the class [`Mppi`](super::Mppi).

use evolutionary_planning::mppi::{
    Annealing, Config, Curvature, Guide, ModelUse, Mppi, Noise, Points,
};
use serde::Deserialize;

use super::check_definite;
use crate::bridge::ensure;
use crate::options::{BoundsInput, Extended, at_least, positive, probability, set};

/// All options of a controller.
#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct MppiOptions {
    /// See [`Config::steps`].
    steps: usize,
    /// See [`Config::sigma`].
    sigma: Vec<f64>,
    /// See [`Config::samples`].
    samples: Option<usize>,
    /// See [`Config::lambda`].
    lambda: Option<f64>,
    /// See [`Config::persistence`].
    persistence: Option<f64>,
    /// See [`Config::exploration`].
    exploration: Option<f64>,
    /// See [`Config::smoothing`].
    smoothing: Option<usize>,
    /// See [`Config::bounds`].
    bounds: Option<BoundsInput>,
    /// See [`Mppi::set_noise`].
    noise: Option<NoiseInput>,
    /// See [`Mppi::set_control_correlation`].
    control_correlation: Option<Vec<f64>>,
    /// See [`Mppi::set_annealing`].
    annealing: Option<AnnealingInput>,
    /// See [`Mppi::set_curvature`].
    curvature: Option<CurvatureInput>,
    /// See [`Mppi::set_guide`].
    guide: Option<GuideInput>,
    /// See [`Mppi::set_points`].
    points: Option<PointsInput>,
    /// See [`Mppi::set_elites`].
    elites: Option<usize>,
    /// See [`Mppi::set_weight_range`].
    weight_range: Option<(f64, f64)>,
    /// See [`Mppi::set_variance_momentum`].
    variance_momentum: Option<f64>,
}

/// The JSON form of [`Noise`].
#[derive(Debug, Clone, Copy, Deserialize)]
#[serde(tag = "type", rename_all = "camelCase", deny_unknown_fields)]
enum NoiseInput {
    /// See [`Noise::White`].
    White {},
    /// See [`Noise::LowPass`].
    LowPass {
        /// The cutoff frequency.
        cutoff: f64,
        /// The order of the filter.
        order: u32,
    },
    /// See [`Noise::Colored`].
    Colored {
        /// The exponent of the spectrum.
        exponent: f64,
    },
}

/// The JSON form of [`Annealing`].
#[derive(Debug, Clone, Copy, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct AnnealingInput {
    /// See [`Annealing::stages`].
    stages: Option<usize>,
    /// See [`Annealing::stage_decay`].
    stage_decay: Option<Extended>,
    /// See [`Annealing::horizon_decay`].
    horizon_decay: Option<Extended>,
}

/// The JSON form of [`Curvature`].
#[derive(Debug, Clone, Copy, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct CurvatureInput {
    /// See [`Curvature::usage`].
    usage: Option<ModelUseInput>,
    /// See [`Curvature::pairs`].
    pairs: Option<usize>,
    /// See [`Curvature::spread`].
    spread: Option<f64>,
    /// See [`Curvature::smoothing`].
    smoothing: Option<f64>,
}

/// The JSON form of [`ModelUse`].
#[derive(Debug, Clone, Copy, Deserialize)]
#[serde(rename_all = "camelCase")]
enum ModelUseInput {
    /// See [`ModelUse::Covariance`].
    Covariance,
    /// See [`ModelUse::Proposal`].
    Proposal,
}

/// The JSON form of [`Guide`].
#[derive(Debug, Clone, Copy, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct GuideInput {
    /// See [`Guide::particles`].
    particles: Option<usize>,
    /// See [`Guide::iterations`].
    iterations: Option<usize>,
    /// See [`Guide::samples`].
    samples: Option<usize>,
    /// See [`Guide::step`].
    step: Option<f64>,
    /// See [`Guide::deviations`].
    deviations: Option<(f64, f64)>,
}

/// The JSON form of [`Points`].
#[derive(Debug, Clone, Copy, Deserialize)]
#[serde(rename_all = "camelCase")]
enum PointsInput {
    /// See [`Points::Random`].
    Random,
    /// See [`Points::Fixed`].
    Fixed,
}

/// Checks that the deviations called `name` are finite and positive.
///
/// # Errors
///
/// Returns a message if one is not.
pub fn check_deviations(name: &str, values: &[f64]) -> Result<(), String> {
    ensure(
        !values.is_empty() && values.iter().all(|s| s.is_finite() && *s > 0.0),
        &format!("{name} must hold finite, positive numbers"),
    )
}

impl MppiOptions {
    /// Builds the controller.
    ///
    /// # Errors
    ///
    /// Returns a message if an option is out of range.
    pub fn build(self) -> Result<Mppi, String> {
        let config = self.config()?;
        let (samples, controls) = (config.samples, config.sigma.len());
        let mut mppi = Mppi::new(config);

        if let Some(noise) = self.noise {
            mppi.set_noise(noise.build()?);
        }
        if let Some(correlation) = &self.control_correlation {
            check_correlation(correlation, controls)?;
            mppi.set_control_correlation(correlation);
        }
        if let Some(annealing) = self.annealing {
            mppi.set_annealing(annealing.build()?);
        }
        if let Some(curvature) = self.curvature {
            mppi.set_curvature(Some(curvature.build()?));
        }
        if let Some(guide) = self.guide {
            mppi.set_guide(Some(guide.build()?));
        }
        if let Some(elites) = self.elites {
            ensure(
                elites < samples,
                "option elites must be less than the samples",
            )?;
            mppi.set_elites(elites);
        }
        if let Some((low, high)) = self.weight_range {
            check_weight_range(low, high, samples)?;
            mppi.set_weight_range(Some((low, high)));
        }
        if let Some(momentum) = self.variance_momentum {
            below_one("varianceMomentum", momentum)?;
            mppi.set_variance_momentum(Some(momentum));
        }
        if let Some(points) = self.points {
            mppi.set_points(match points {
                PointsInput::Random => Points::Random,
                PointsInput::Fixed => Points::Fixed,
            });
        }

        Ok(mppi)
    }

    /// Checks the basic parameters.
    fn config(&self) -> Result<Config, String> {
        let controls = self.sigma.len();
        let bounds = self
            .bounds
            .clone()
            .map(|bounds| bounds.check_dimension(controls))
            .transpose()?;
        let mut config = Config {
            steps: self.steps,
            sigma: self.sigma.clone(),
            bounds: bounds.map(|b| {
                std::iter::zip(b.lower(), b.upper())
                    .map(|(l, u)| (*l, *u))
                    .collect()
            }),
            ..Config::default()
        };
        set(&mut config.samples, self.samples);
        set(&mut config.lambda, self.lambda);
        set(&mut config.persistence, self.persistence);
        set(&mut config.exploration, self.exploration);
        set(&mut config.smoothing, self.smoothing);
        at_least("steps", config.steps, 1)?;
        at_least("samples", config.samples, 1)?;
        check_deviations("option sigma", &config.sigma)?;
        positive("lambda", config.lambda)?;
        probability("persistence", config.persistence)?;
        probability("exploration", config.exploration)?;

        Ok(config)
    }
}

/// Checks a correlation matrix.
fn check_correlation(correlation: &[f64], controls: usize) -> Result<(), String> {
    check_definite("option controlCorrelation", correlation, controls)?;

    ensure(
        (0..controls).all(|i| (correlation[i * controls + i] - 1.0).abs() < 1e-9),
        "option controlCorrelation must have ones on its diagonal",
    )
}

/// Checks the range that the summed weights are kept in.
fn check_weight_range(low: f64, high: f64, samples: usize) -> Result<(), String> {
    #[expect(
        clippy::cast_precision_loss,
        reason = "sample counts are far below 2^52"
    )]
    let most = samples as f64;

    ensure(
        1.0 <= low && low <= high && low <= most,
        "option weightRange must be in order, from 1 to at most the number of samples",
    )
}

/// Checks that an option is in `[0, 1)`.
fn below_one(name: &str, value: f64) -> Result<(), String> {
    ensure(
        (0.0..1.0).contains(&value),
        &format!("option {name} must be at least 0 and below 1"),
    )
}

impl NoiseInput {
    /// Checks the parameters.
    fn build(self) -> Result<Noise, String> {
        match self {
            Self::White {} => Ok(Noise::White),
            Self::LowPass { cutoff, order } => {
                ensure(
                    cutoff > 0.0 && cutoff < 1.0 && order > 0,
                    "low-pass noise needs a cutoff between 0 and 1 and an order of at least 1",
                )?;

                Ok(Noise::LowPass { cutoff, order })
            }
            Self::Colored { exponent } => {
                ensure(exponent >= 0.0, "option exponent must not be negative")?;

                Ok(Noise::Colored { exponent })
            }
        }
    }
}

impl AnnealingInput {
    /// Checks the parameters.
    fn build(self) -> Result<Annealing, String> {
        let mut annealing = Annealing::default();
        set(&mut annealing.stages, self.stages);
        set(&mut annealing.stage_decay, self.stage_decay.map(Into::into));
        set(
            &mut annealing.horizon_decay,
            self.horizon_decay.map(Into::into),
        );
        at_least("annealing.stages", annealing.stages, 1)?;
        positive("annealing.stageDecay", annealing.stage_decay)?;
        positive("annealing.horizonDecay", annealing.horizon_decay)?;

        Ok(annealing)
    }
}

impl CurvatureInput {
    /// Checks the parameters.
    fn build(self) -> Result<Curvature, String> {
        let mut curvature = Curvature::default();
        set(
            &mut curvature.usage,
            self.usage.map(|usage| match usage {
                ModelUseInput::Covariance => ModelUse::Covariance,
                ModelUseInput::Proposal => ModelUse::Proposal,
            }),
        );
        set(&mut curvature.pairs, self.pairs);
        set(&mut curvature.spread, self.spread);
        set(&mut curvature.smoothing, self.smoothing);
        at_least("curvature.pairs", curvature.pairs, 2)?;
        positive("curvature.spread", curvature.spread)?;
        below_one("curvature.smoothing", curvature.smoothing)?;

        Ok(curvature)
    }
}

impl GuideInput {
    /// Checks the parameters.
    fn build(self) -> Result<Guide, String> {
        let mut guide = Guide::default();
        set(&mut guide.particles, self.particles);
        set(&mut guide.iterations, self.iterations);
        set(&mut guide.samples, self.samples);
        set(&mut guide.step, self.step);
        set(&mut guide.deviations, self.deviations);
        at_least("guide.particles", guide.particles, 1)?;
        at_least("guide.iterations", guide.iterations, 1)?;
        at_least("guide.samples", guide.samples, 1)?;
        ensure(
            guide.step > 0.0 && guide.step <= 1.0,
            "option guide.step must be above 0 and at most 1",
        )?;
        let (low, high) = guide.deviations;
        ensure(
            low > 0.0 && low <= high,
            "option guide.deviations must be positive and in order",
        )?;

        Ok(guide)
    }
}
