//! Control: MPPI with every option, online planning, rolling horizon, risk and barriers.

mod horizon;

use evolutionary_planning::barrier::{Repair, violation};
use evolutionary_planning::mppi::{
    Annealing, Config, Curvature, Guide, Model, ModelUse, Mppi, Noise, Plan, Points,
    optimal_covariance,
};
use evolutionary_planning::operators::real::Bounds;
use evolutionary_planning::trajectory::{self, OnlineOptimizer, Replan, WarmStart};
use serde_json::{Value, json};

use crate::{Cases, SEED, bounds_json, function, rng};

/// Adds the cases.
pub fn cases(cases: &mut Cases) {
    variants(cases);
    two_controls(cases);
    ask_and_tell(cases);
    distributions(cases);
    models(cases);
    barriers(cases);
    online(cases);
    horizon::cases(cases);
}

/// The steps of a plan.
const STEPS: usize = 6;

/// The same as `trackCost` in JavaScript: drives a position to 1 and keeps it there.
pub fn track_cost(controls: &Vec<f64>) -> f64 {
    let (mut position, mut cost) = (0.0, 0.0);
    for control in controls {
        position += control;
        cost += (position - 1.0) * (position - 1.0);
    }

    cost
}

/// The same as `beyond` in JavaScript: how fast the position approaches 0.8.
fn beyond(controls: &Vec<f64>) -> f64 {
    let mut position = 0.0;
    let mut values = vec![0.8];
    for control in controls {
        position += control;
        values.push(0.8 - position);
    }

    violation(&values, 0.5)
}

/// The JSON form of a plan.
fn plan_json(plan: &Plan) -> Value {
    json!({
        "controls": plan.controls,
        "first": plan.first(),
        "best": plan.best,
        "minCost": plan.min_cost,
        "effectiveSamples": plan.effective_samples,
    })
}

/// The basic parameters with one control.
fn config() -> Config {
    Config {
        steps: STEPS,
        sigma: vec![0.4],
        samples: 24,
        lambda: 0.2,
        ..Config::default()
    }
}

/// The JSON form of [`config`] with more options.
fn options(more: &Value) -> Value {
    let mut options = json!({
        "steps": STEPS,
        "sigma": [0.4],
        "samples": 24,
        "lambda": 0.2,
        "seed": SEED,
    });
    for (name, value) in more.as_object().expect("an object") {
        options[name] = value.clone();
    }

    options
}

/// Changes one setting of a controller.
type Setup = fn(&mut Mppi);

/// Replans three times with every option that is a setter of the crate.
fn variants(cases: &mut Cases) {
    for (more, setup) in noises().into_iter().chain(estimates()) {
        let mut mppi = Mppi::new(config());
        setup(&mut mppi);
        replans(cases, &options(&more), mppi, "trackCost", track_cost);
    }
}

/// The options that change the noise and the samples.
fn noises() -> Vec<(Value, Setup)> {
    vec![
        (json!({}), |_| {}),
        (
            json!({ "noise": { "type": "lowPass", "cutoff": 0.4, "order": 2 } }),
            |mppi| {
                mppi.set_noise(Noise::LowPass {
                    cutoff: 0.4,
                    order: 2,
                });
            },
        ),
        (
            json!({ "noise": { "type": "colored", "exponent": 1.0 } }),
            |mppi| mppi.set_noise(Noise::Colored { exponent: 1.0 }),
        ),
        (
            json!({
                "annealing": { "stages": 3, "stageDecay": 0.8, "horizonDecay": 1.5 },
                "varianceMomentum": 0.3,
            }),
            |mppi| {
                mppi.set_annealing(Annealing {
                    stages: 3,
                    stage_decay: 0.8,
                    horizon_decay: 1.5,
                });
                mppi.set_variance_momentum(Some(0.3));
            },
        ),
        (
            json!({ "points": "fixed", "elites": 2, "weightRange": [3.0, 6.0] }),
            |mppi| {
                mppi.set_elites(2);
                mppi.set_weight_range(Some((3.0, 6.0)));
                mppi.set_points(Points::Fixed);
            },
        ),
        (json!({ "elites": 4 }), |mppi| mppi.set_elites(4)),
        (json!({ "points": "fixed" }), |mppi| {
            mppi.set_points(Points::Fixed);
        }),
    ]
}

/// The options that spend evaluations on an estimate before they sample.
fn estimates() -> Vec<(Value, Setup)> {
    vec![
        (
            json!({ "curvature": { "usage": "covariance", "pairs": 10 } }),
            |mppi| {
                mppi.set_curvature(Some(Curvature {
                    usage: ModelUse::Covariance,
                    pairs: 10,
                    ..Curvature::default()
                }));
            },
        ),
        (
            json!({
                "curvature": { "usage": "proposal", "pairs": 12, "spread": 0.7, "smoothing": 0.4 },
            }),
            |mppi| {
                mppi.set_curvature(Some(Curvature {
                    usage: ModelUse::Proposal,
                    pairs: 12,
                    spread: 0.7,
                    smoothing: 0.4,
                }));
            },
        ),
        (
            json!({
                "guide": {
                    "particles": 3,
                    "iterations": 2,
                    "samples": 8,
                    "step": 0.6,
                    "deviations": [0.2, 1.5],
                },
            }),
            |mppi| {
                mppi.set_guide(Some(Guide {
                    particles: 3,
                    iterations: 2,
                    samples: 8,
                    step: 0.6,
                    deviations: (0.2, 1.5),
                }));
            },
        ),
    ]
}

/// Three control periods of `mppi`, whose options are `options`.
fn replans(
    cases: &mut Cases,
    options: &Value,
    mut mppi: Mppi,
    name: &str,
    cost: fn(&Vec<f64>) -> f64,
) {
    let mut rng = rng();
    let calls: Vec<_> = (0..3)
        .map(|_| {
            let plan = mppi.replan(&mut { cost }, &mut rng);

            ("replan", json!([function(name)]), plan_json(&plan))
        })
        .collect();
    cases.object("Mppi", &json!([options]), &calls);
}

/// Two controls with bounds, correlated noise and the other basic parameters.
fn two_controls(cases: &mut Cases) {
    let mut mppi = Mppi::new(Config {
        steps: 5,
        sigma: vec![0.4, 0.2],
        samples: 24,
        lambda: 0.2,
        persistence: 0.5,
        exploration: 0.1,
        smoothing: 2,
        bounds: Some(vec![(-0.5, 0.5), (-0.1, 0.3)]),
    });
    mppi.set_control_correlation(&[1.0, 0.6, 0.6, 1.0]);
    let options = json!({
        "steps": 5,
        "sigma": [0.4, 0.2],
        "samples": 24,
        "lambda": 0.2,
        "persistence": 0.5,
        "exploration": 0.1,
        "smoothing": 2,
        "bounds": bounds_json(&[-0.5, -0.1], &[0.5, 0.3]),
        "controlCorrelation": [1.0, 0.6, 0.6, 1.0],
        "seed": SEED,
    });

    replans(cases, &options, mppi, "trackCost", track_cost);
}

/// Sampling and weighting apart, with a model in between, and the setters of the plan.
fn ask_and_tell(cases: &mut Cases) {
    let mut mppi = Mppi::new(config());
    let mut rng = rng();
    let mut calls = Vec::new();

    let start = vec![0.3; STEPS];
    mppi.set_nominal(start.clone());
    calls.push(("setNominal", json!([start]), json!(null)));
    let candidates = mppi.ask(&mut rng).to_vec();
    calls.push(("ask", json!([]), json!(candidates)));
    let costs: Vec<f64> = candidates.iter().map(track_cost).collect();
    let plan = mppi.tell(&costs);
    calls.push(("tell", json!([costs]), plan_json(&plan)));
    mppi.advance();
    calls.push(("advance", json!([]), json!(null)));

    let model = Model {
        center: vec![0.1; STEPS],
        gradient: vec![-0.5; STEPS],
        hessian: diagonal(STEPS, 2.0),
    };
    let candidates = mppi.ask_with_model(&model, &mut rng).to_vec();
    calls.push((
        "askWithModel",
        json!([model_json(&model)]),
        json!(candidates),
    ));
    let costs: Vec<f64> = candidates.iter().map(track_cost).collect();
    let plan = mppi.tell(&costs);
    calls.push(("tell", json!([costs]), plan_json(&plan)));

    mppi.reset();
    calls.push(("reset", json!([]), json!(null)));
    let plan = mppi.replan(&mut { track_cost }, &mut rng);
    calls.push(("replan", json!([function("trackCost")]), plan_json(&plan)));

    cases.object("Mppi", &json!([options(&json!({}))]), &calls);
}

/// The setters that change the distribution of a controller.
fn distributions(cases: &mut Cases) {
    let mut mppi = Mppi::new(config());
    let mut rng = rng();
    let mut calls = Vec::new();
    let mut replan = |mppi: &mut Mppi| {
        let plan = mppi.replan(&mut { track_cost }, &mut rng);

        ("replan", json!([function("trackCost")]), plan_json(&plan))
    };

    mppi.set_sigma(vec![0.3]);
    calls.push(("setSigma", json!([[0.3]]), json!(null)));
    mppi.set_lambda(0.5);
    calls.push(("setLambda", json!([0.5]), json!(null)));
    calls.push(replan(&mut mppi));

    let covariance = optimal_covariance(&diagonal(STEPS, 2.0), 0.3);
    mppi.set_covariance(&covariance);
    calls.push(("setCovariance", json!([covariance]), json!(null)));
    calls.push(replan(&mut mppi));
    mppi.clear_covariance();
    calls.push(("clearCovariance", json!([]), json!(null)));

    let reference = vec![0.2; STEPS];
    mppi.set_reference(reference.clone());
    calls.push(("setReference", json!([reference]), json!(null)));
    calls.push(replan(&mut mppi));
    mppi.clear_reference();
    calls.push(("clearReference", json!([]), json!(null)));
    calls.push(replan(&mut mppi));

    let repaired = mppi.repair(&Repair::default(), &mut { beyond });
    calls.push((
        "repair",
        json!([function("beyond")]),
        json!({ "violation": repaired.violation, "evaluations": repaired.evaluations }),
    ));
    calls.push(replan(&mut mppi));

    cases.object("Mppi", &json!([options(&json!({}))]), &calls);
}

/// A symmetric matrix with `value` on the diagonal and a quarter of it next to it.
fn diagonal(n: usize, value: f64) -> Vec<f64> {
    (0..n * n)
        .map(|at| match (at / n).abs_diff(at % n) {
            0 => value,
            1 => value / 4.0,
            _ => 0.0,
        })
        .collect()
}

/// The JSON form of a model.
fn model_json(model: &Model) -> Value {
    json!({ "center": model.center, "gradient": model.gradient, "hessian": model.hessian })
}

/// The functions that work on a model of the cost.
fn models(cases: &mut Cases) {
    let hessian = diagonal(4, 3.0);
    cases.add(
        "optimalCovariance",
        &json!([hessian, 0.5]),
        &optimal_covariance(&hessian, 0.5),
    );

    let (center, deviations) = ([0.1, 0.2, 0.3], [0.5, 0.4, 0.3]);
    let model = Model::estimate(&mut { track_cost }, &center, &deviations, 8, &mut rng());
    cases.add(
        "estimateModel",
        &json!([
            function("trackCost"),
            center,
            deviations,
            { "pairs": 8, "seed": SEED },
        ]),
        &model_json(&model),
    );
}

/// Barrier conditions and the repair of a plan.
fn barriers(cases: &mut Cases) {
    let values = [1.0, 0.9, 0.2, 0.15, -0.1];
    cases.add(
        "barrierViolation",
        &json!([values, 0.5]),
        &violation(&values, 0.5),
    );

    let start = vec![0.5, 0.4, 0.3];
    let mut plan = start.clone();
    let repair = Repair {
        iterations: 12,
        step: 0.3,
        values: 2,
        difference: 1e-5,
    };
    let bounds = Bounds::uniform(3, 0.0, 0.5);
    let repaired = repair.apply(&mut plan, Some(&bounds), &mut { beyond });
    cases.add(
        "repairPlan",
        &json!([start, function("beyond"), {
            "iterations": 12,
            "step": 0.3,
            "values": 2,
            "difference": 1e-5,
            "bounds": bounds_json(bounds.lower(), bounds.upper()),
        }]),
        &json!({
            "plan": plan,
            "violation": repaired.violation,
            "evaluations": repaired.evaluations,
        }),
    );
}

/// The online optimiser with every kind of start.
fn online(cases: &mut Cases) {
    let mut optimizer = OnlineOptimizer::new(trajectory::Config {
        steps: 4,
        controls: 1,
        sigma: 0.4,
        min_sigma: 0.1,
        evaluations: 60,
        lambda: Some(8),
        bounds: Some(vec![(-0.5, 0.5)]),
        library_radius: 0.2,
    });
    let mut rng = rng();
    let mut calls = Vec::new();
    let mut replan = |optimizer: &mut OnlineOptimizer, expected: WarmStart| {
        let replan = optimizer.replan(&mut { track_cost }, Some(&[1.0]), &mut rng);
        assert_eq!(replan.warm_start, expected);

        (
            "replan",
            json!([function("trackCost"), [1.0]]),
            replan_json(&replan),
        )
    };

    calls.push(replan(&mut optimizer, WarmStart::Cold));
    calls.push(replan(&mut optimizer, WarmStart::Shifted));
    optimizer.remember(vec![0.9]);
    calls.push(("remember", json!([[0.9]]), json!(null)));
    optimizer.reset();
    calls.push(("reset", json!([]), json!(null)));
    calls.push(replan(&mut optimizer, WarmStart::Library));

    cases.object(
        "OnlineOptimizer",
        &json!([{
            "steps": 4,
            "controls": 1,
            "sigma": 0.4,
            "minSigma": 0.1,
            "evaluations": 60,
            "lambda": 8,
            "bounds": bounds_json(&[-0.5], &[0.5]),
            "libraryRadius": 0.2,
            "seed": SEED,
        }]),
        &calls,
    );
}

/// The JSON form of a replan.
fn replan_json(replan: &Replan) -> Value {
    json!({
        "controls": replan.controls,
        "first": replan.first(),
        "cost": replan.cost,
        "warmStart": match replan.warm_start {
            WarmStart::Cold => "cold",
            WarmStart::Shifted => "shifted",
            WarmStart::Library => "library",
        },
    })
}
