//! Whole control periods: the options that evaluate rollouts of their own, around the updates.

use alloc::vec::Vec;

use rand_core::Rng;

use super::guide::{Guide, Path};
use super::model::{Curvature, Model, ModelUse, optimal_covariance};
use super::{Mppi, Plan, add, dot, real, softmin, weighted_mean};
use crate::barrier::{Repair, Repaired};
use crate::{Objective, sanitize, standard_normal};

impl Mppi {
    /// Plans one control period: shifts the previous plan by one step, if there is one, and
    /// updates it with exactly [`Config::samples`](super::Config::samples) evaluations of
    /// `objective` per [stage](Mppi::set_annealing), which rolls a control sequence out from the
    /// current state.
    pub fn replan<O, R>(&mut self, objective: &mut O, rng: &mut R) -> Plan
    where
        O: Objective<Vec<f64>> + ?Sized,
        R: Rng + ?Sized,
    {
        if self.stale {
            self.advance();
        }

        self.stage = 0;
        let mut best = (f64::INFINITY, Vec::new());
        if let Some(guide) = self.guide {
            best = (self.follow(guide, objective, rng), self.nominal.clone());
        }
        for _ in 1..self.annealing.stages {
            let plan = self.update(objective, rng);
            if plan.min_cost < best.0 {
                best = (plan.min_cost, plan.best);
            }
        }

        let mut plan = self.update(objective, rng);
        if best.0 < plan.min_cost {
            (plan.min_cost, plan.best) = best;
        }
        self.stale = true;

        plan
    }

    /// Repairs the current plan where it misses a constraint, typically a
    /// [barrier condition](crate::barrier) after a [`Mppi::replan`]; execute the first control of
    /// [`Mppi::nominal`] afterwards, not of the returned [`Plan`]. The repaired plan is also where
    /// the next period starts. Candidates already asked for are discarded.
    ///
    /// `violation` rolls the plan out from the current state and returns zero if it is fine.
    pub fn repair<O>(&mut self, repair: &Repair, violation: &mut O) -> Repaired
    where
        O: Objective<Vec<f64>> + ?Sized,
    {
        self.asked = false;

        repair.apply(&mut self.nominal, self.bounds.as_ref(), violation)
    }

    /// Moves the plan to the best one that a guide particle visited, counting the price of control
    /// effort, and fits the noise to the path of that particle. Returns the rollout cost of the new
    /// plan; if every particle failed, nothing changes.
    ///
    /// The gradient steps are noisy. When effort is expensive they can lead far away from the base
    /// controls, where a few samples get all the weight at any temperature. The first particle
    /// starts at the current plan, so the result is never worse than that.
    pub(super) fn follow<O, R>(&mut self, guide: Guide, objective: &mut O, rng: &mut R) -> f64
    where
        O: Objective<Vec<f64>> + ?Sized,
        R: Rng + ?Sized,
    {
        self.sampler.scales = self.annealing.scales(0, self.config.steps);
        let mut best: Option<Path> = None;
        for particle in 0..guide.particles {
            let mut start = self.nominal.clone();
            if particle > 0 {
                start = self.perturbed(&start, rng);
            }
            let path = self.transport(guide, start, objective, rng);
            if path.best_total() < best.as_ref().map_or(f64::INFINITY, Path::best_total) {
                best = Some(path);
            }
        }

        let Some(path) = best else {
            return f64::INFINITY;
        };
        self.sampler.deviations =
            guide.fit_deviations(&path, &self.config.sigma, self.config.lambda);
        self.nominal = path.best().to_vec();

        path.best_cost()
    }

    /// Moves one guide particle from `plan` towards cheaper plans: gradient steps on the
    /// expected weight `exp(-cost / λ)`, estimated from samples and preconditioned with the
    /// covariance of the noise.
    fn transport<O, R>(
        &self,
        guide: Guide,
        mut plan: Vec<f64>,
        objective: &mut O,
        rng: &mut R,
    ) -> Path
    where
        O: Objective<Vec<f64>> + ?Sized,
        R: Rng + ?Sized,
    {
        let cost = sanitize(objective.evaluate(&plan));
        let mut path = Path::new(plan.clone(), cost, self.effort_cost(&plan));
        for _ in 0..guide.iterations {
            let samples: Vec<Vec<f64>> = (0..guide.samples)
                .map(|_| self.perturbed(&plan, rng))
                .collect();
            let effort = self.effort_gradient(&plan);
            let costs: Vec<f64> = samples
                .iter()
                .map(|sample| sanitize(objective.evaluate(sample)) + dot(&effort, sample))
                .collect();
            if let Some((weights, _)) = softmin(&costs, self.config.lambda) {
                for (u, mean) in plan.iter_mut().zip(weighted_mean(&weights, &samples)) {
                    *u += guide.step * (mean - *u);
                }
            }

            let cost = sanitize(objective.evaluate(&plan));
            path.visit(plan.clone(), cost, self.effort_cost(&plan));
        }

        path
    }

    /// A sample around `plan`, inside the bounds.
    fn perturbed<R: Rng + ?Sized>(&self, plan: &[f64], rng: &mut R) -> Vec<f64> {
        let mut sample: Vec<f64> = plan.iter().map(|_| standard_normal(rng)).collect();
        self.sampler.color(&mut sample);
        add(&mut sample, plan);
        if let Some(bounds) = &self.bounds {
            bounds.clamp(&mut sample);
        }

        sample
    }

    /// One [`Mppi::ask`] and [`Mppi::tell`], with a model if one is to be estimated.
    fn update<O, R>(&mut self, objective: &mut O, rng: &mut R) -> Plan
    where
        O: Objective<Vec<f64>> + ?Sized,
        R: Rng + ?Sized,
    {
        let model = self
            .curvature
            .map(|curvature| self.estimate(curvature, objective, rng));
        let candidates = match model {
            Some((ModelUse::Proposal, model)) => self.ask_with_model(&model, rng),
            Some((ModelUse::Covariance, model)) => {
                self.set_covariance(&self.covariance_for(&model.hessian));
                self.ask(rng)
            }
            None => self.ask(rng),
        };
        let costs: Vec<f64> = candidates
            .iter()
            .map(|candidate| objective.evaluate(candidate))
            .collect();

        self.tell(&costs)
    }

    /// Estimates a model of the cost around the plan, with the Hessian averaged over updates.
    fn estimate<O, R>(
        &mut self,
        curvature: Curvature,
        objective: &mut O,
        rng: &mut R,
    ) -> (ModelUse, Model)
    where
        O: Objective<Vec<f64>> + ?Sized,
        R: Rng + ?Sized,
    {
        let deviations: Vec<f64> = self
            .config
            .sigma
            .iter()
            .map(|sigma| curvature.spread * sigma)
            .collect();
        let bounds = self.bounds.as_ref();
        let mut inside = |plan: &Vec<f64>| {
            let mut plan = plan.clone();
            if let Some(bounds) = bounds {
                bounds.clamp(&mut plan);
            }
            objective.evaluate(&plan)
        };
        let mut model = Model::estimate(
            &mut inside,
            &self.nominal,
            &deviations.repeat(self.config.steps),
            curvature.pairs,
            rng,
        );

        if let Some(previous) = &self.hessian {
            for (new, old) in model.hessian.iter_mut().zip(previous) {
                *new = (1.0 - curvature.smoothing) * *new + curvature.smoothing * old;
            }
        }
        self.hessian = Some(model.hessian.clone());

        (curvature.usage, model)
    }

    /// The [`optimal_covariance`] for a rollout cost with the given Hessian plus the implicit
    /// control cost, with the determinant of the configured independent noise.
    fn covariance_for(&self, hessian: &[f64]) -> Vec<f64> {
        let sigma = &self.config.sigma;
        let n = self.nominal.len();
        let mut total = hessian.to_vec();
        for i in 0..n {
            let deviation = sigma[i % sigma.len()];
            total[i * n + i] += self.config.lambda / (deviation * deviation);
        }
        let mean_log = sigma.iter().map(|&s| libm::log(s)).sum::<f64>() / real(sigma.len());

        optimal_covariance(&total, libm::exp(mean_log))
    }
}
