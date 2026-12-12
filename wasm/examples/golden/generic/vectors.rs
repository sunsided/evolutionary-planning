//! The operators of vectors that keep their length, and of permutations.

use evolutionary_planning::operators::discrete::{
    BitFlip, Creep, Domains, RandomBits, RandomReset,
};
use evolutionary_planning::operators::permutation::{
    Cx, EdgeRecombination, Insertion, Inversion, Ox, Pmx, RandomPermutation, Scramble, Swap,
};
use evolutionary_planning::operators::real::{
    Arithmetic, Blx, Bounds, Clamp, Gaussian, IsoLineDd, Polynomial, Reflect, Sbx, UniformReset,
};
use evolutionary_planning::operators::sequence::{OnePoint, TwoPoint, UniformCrossover};
use evolutionary_planning::operators::{NoCrossover, NoRepair, Sometimes, Then};
use evolutionary_planning::problems::single::{Tour, one_max, rastrigin};
use serde_json::json;

use super::{Subject, genetic};
use crate::Cases;

/// Adds the cases.
pub fn cases(cases: &mut Cases) {
    real_crossovers(cases);
    real_mutations(cases);
    combined_mutations(cases);
    bits(cases);
    integers(cases);
    permutations(cases);
}

/// The box of the real vectors.
fn bounds() -> Bounds {
    Bounds::uniform(3, -3.0, 3.0)
}

/// Real vectors.
fn real() -> Subject<'static, Bounds, fn(&Vec<f64>) -> f64> {
    Subject {
        space: json!({ "type": "real", "lower": [-3.0, -3.0, -3.0], "upper": [3.0, 3.0, 3.0] }),
        init: bounds(),
        function: "rastrigin",
        objective: |x| rastrigin(x),
    }
}

/// The mutation of real vectors if none is given.
fn polynomial() -> Polynomial {
    Polynomial {
        bounds: bounds(),
        eta: 20.0,
        rate: None,
    }
}

/// The crossovers of real vectors.
fn real_crossovers(cases: &mut Cases) {
    let (real, bounds) = (real(), bounds());
    let clamp = || Clamp(bounds.clone());
    genetic(
        cases,
        &real,
        &json!({ "crossover": { "type": "none" } }),
        (NoCrossover, polynomial(), clamp()),
    );
    genetic(
        cases,
        &real,
        &json!({ "crossover": { "type": "sbx", "eta": 5.0 } }),
        (
            Sbx {
                bounds: bounds.clone(),
                eta: 5.0,
            },
            polynomial(),
            clamp(),
        ),
    );
    genetic(
        cases,
        &real,
        &json!({ "crossover": { "type": "blx", "alpha": 0.3 } }),
        (
            Blx {
                bounds: bounds.clone(),
                alpha: 0.3,
            },
            polynomial(),
            clamp(),
        ),
    );
    genetic(
        cases,
        &real,
        &json!({ "crossover": { "type": "arithmetic" }, "repair": "clamp" }),
        (Arithmetic, polynomial(), clamp()),
    );
    genetic(
        cases,
        &real,
        &json!({ "crossover": { "type": "isoLine", "sigmaIso": 0.1, "sigmaLine": 0.2 } }),
        (
            IsoLineDd {
                sigma_iso: 0.1,
                sigma_line: 0.2,
            },
            polynomial(),
            clamp(),
        ),
    );
    genetic(
        cases,
        &real,
        &json!({ "crossover": { "type": "twoPoint" } }),
        (TwoPoint, polynomial(), clamp()),
    );
}

/// The mutations and repairs of real vectors.
fn real_mutations(cases: &mut Cases) {
    let (real, bounds) = (real(), bounds());
    let crossover = json!({ "type": "uniform", "swap": 0.3 });
    let uniform = UniformCrossover { swap: 0.3 };
    genetic(
        cases,
        &real,
        &json!({
            "crossover": crossover,
            "mutation": { "type": "gaussian", "sigma": 0.8, "rate": 0.5 },
            "repair": "reflect",
        }),
        (
            uniform,
            Gaussian {
                sigma: 0.8,
                rate: Some(0.5),
            },
            Reflect(bounds.clone()),
        ),
    );
    genetic(
        cases,
        &real,
        &json!({
            "crossover": crossover,
            "mutation": { "type": "reset", "rate": 0.2 },
            "repair": "none",
        }),
        (
            uniform,
            UniformReset {
                bounds: bounds.clone(),
                rate: Some(0.2),
            },
            NoRepair,
        ),
    );
}

/// Mutations that are made of others.
fn combined_mutations(cases: &mut Cases) {
    let (real, bounds) = (real(), bounds());
    genetic(
        cases,
        &real,
        &json!({
            "crossover": { "type": "uniform", "swap": 0.3 },
            "mutation": {
                "type": "then",
                "of": [
                    {
                        "type": "sometimes",
                        "probability": 0.4,
                        "mutation": { "type": "polynomial", "eta": 8.0, "rate": 0.6 },
                    },
                    { "type": "gaussian", "sigma": 0.05 },
                ],
            },
        }),
        (
            UniformCrossover { swap: 0.3 },
            Then {
                first: Sometimes {
                    inner: Polynomial {
                        bounds: bounds.clone(),
                        eta: 8.0,
                        rate: Some(0.6),
                    },
                    probability: 0.4,
                },
                second: Gaussian {
                    sigma: 0.05,
                    rate: None,
                },
            },
            Clamp(bounds),
        ),
    );
}

/// Bit strings.
fn bits(cases: &mut Cases) {
    let bits = Subject {
        space: json!({ "type": "bits", "length": 24 }),
        init: RandomBits { len: 24 },
        function: "oneMax",
        objective: |x: &Vec<bool>| one_max(x),
    };
    genetic(
        cases,
        &bits,
        &json!({}),
        (UniformCrossover::default(), BitFlip::default(), NoRepair),
    );
    genetic(
        cases,
        &bits,
        &json!({
            "crossover": { "type": "twoPoint" },
            "mutation": { "type": "bitFlip", "rate": 0.1 },
        }),
        (TwoPoint, BitFlip { rate: Some(0.1) }, NoRepair),
    );
}

/// Integer strings.
fn integers(cases: &mut Cases) {
    let sizes = vec![3, 10, 100, 7, 1];
    let domains = Domains(sizes.clone());
    let integers = Subject {
        space: json!({ "type": "integers", "sizes": sizes }),
        init: domains.clone(),
        function: "sum",
        objective: |x: &Vec<u32>| f64::from(x.iter().sum::<u32>()),
    };
    genetic(
        cases,
        &integers,
        &json!({}),
        (
            UniformCrossover::default(),
            RandomReset {
                domains: domains.clone(),
                rate: None,
            },
            domains.clone(),
        ),
    );
    genetic(
        cases,
        &integers,
        &json!({
            "crossover": { "type": "onePoint" },
            "mutation": { "type": "creep", "maxStep": 3, "rate": 0.5 },
        }),
        (
            OnePoint,
            Creep {
                domains: domains.clone(),
                max_step: 3,
                rate: Some(0.5),
            },
            domains,
        ),
    );
}

/// Permutations.
fn permutations(cases: &mut Cases) {
    let tour = Tour::circle(9);
    let tours = Subject {
        space: json!({ "type": "permutation", "length": 9 }),
        init: RandomPermutation { n: 9 },
        function: "tour",
        objective: |order: &Vec<usize>| tour.length(order),
    };
    genetic(cases, &tours, &json!({}), (Ox, Inversion, NoRepair));
    genetic(
        cases,
        &tours,
        &json!({ "crossover": { "type": "pmx" }, "mutation": { "type": "swap" } }),
        (Pmx, Swap, NoRepair),
    );
    genetic(
        cases,
        &tours,
        &json!({ "crossover": { "type": "cx" }, "mutation": { "type": "insertion" } }),
        (Cx, Insertion, NoRepair),
    );
    genetic(
        cases,
        &tours,
        &json!({
            "crossover": { "type": "edgeRecombination" },
            "mutation": { "type": "scramble" },
        }),
        (EdgeRecombination, Scramble, NoRepair),
    );
}
