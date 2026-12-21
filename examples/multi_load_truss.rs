//! Size ten steel tubes for two load cases using NSGA-II and trussx.
//!
//! Run with `cargo run --release --example multi_load_truss`.

use jeans::ops::{ProblemBounds, ProblemResult};
use jeans::{MultiObjectiveProblem, Nsga2};
use rand::rngs::StdRng;
use rand::SeedableRng;
use std::error::Error;
use trussx::{
    force, point, DesignError, Goals, Material, MemberOptimization, OptimizationProblem, Section,
    Truss,
};

const MEMBERS: [(usize, usize); 10] = [
    (0, 1),
    (0, 2),
    (1, 3),
    (2, 3),
    (0, 3),
    (1, 2),
    (2, 4),
    (3, 5),
    (4, 5),
    (2, 5),
];
const LOWER_RADII: [f64; MEMBERS.len()] = [0.012; MEMBERS.len()];
const UPPER_RADII: [f64; MEMBERS.len()] = [0.062; MEMBERS.len()];
const DEFLECTION_LIMIT_M: f64 = 0.006;
const MINIMUM_SAFETY_FACTOR: f64 = 1.5;

struct Performance {
    mass_kg: f64,
    deflection_m: f64,
    buckling_factor: f64,
    yield_factor: f64,
    violation: f64,
}

struct TrussStudy {
    cases: [OptimizationProblem; 2],
    mass_upper_bound_kg: f64,
}

impl TrussStudy {
    fn new() -> Result<Self, Box<dyn Error>> {
        let mut template = Truss::new();
        template.set_gravity([0.0, -9.81, 0.0])?;
        let joints = [
            point(0.0, 0.0, 0.0),
            point(0.0, 1.5, 0.0),
            point(2.0, 0.0, 0.0),
            point(2.0, 1.5, 0.0),
            point(4.0, 0.0, 0.0),
            point(4.0, 1.5, 0.0),
        ]
        .map(|position| template.add_joint(position));
        for (index, &joint) in joints.iter().enumerate() {
            let is_supported = index < 2;
            template.set_support(joint, [is_supported, is_supported, true])?;
        }

        let steel = Material {
            name: "Example steel".into(),
            density: 7_850.0,
            elastic_modulus: 200.0e9,
            yield_strength: 250.0e6,
            source: "Nominal properties for this example".into(),
        };
        for (start, end) in MEMBERS {
            let member = template.add_member(joints[start], joints[end]);
            // Scaled sections preserve the ratio of wall thickness to radius.
            template.set_member_design(
                member,
                steel.clone(),
                Section::Pipe { r: 0.04, t: 0.004 },
            )?;
        }

        let goals = Goals {
            minimum_fos_buckling: MINIMUM_SAFETY_FACTOR,
            minimum_fos_yielding: MINIMUM_SAFETY_FACTOR,
            maximum_deflection: DEFLECTION_LIMIT_M,
            ..Goals::default()
        };
        let [vertical_case, lateral_case] = [
            [force(0.0, -20_000.0, 0.0), force(0.0, -8_000.0, 0.0)],
            [
                force(9_000.0, -3_000.0, 0.0),
                force(12_000.0, -4_000.0, 0.0),
            ],
        ]
        .map(
            |[lower_tip_load, upper_tip_load]| -> Result<_, Box<dyn Error>> {
                let mut truss = template.clone();
                truss.set_load(joints[4], lower_tip_load)?;
                truss.set_load(joints[5], upper_tip_load)?;
                Ok(OptimizationProblem::new(
                    &truss,
                    goals,
                    false,
                    MemberOptimization::Scaled,
                )?)
            },
        );
        let cases = [vertical_case?, lateral_case?];
        let mass_upper_bound_kg = cases[0].objective(&UPPER_RADII)?;
        Ok(Self {
            cases,
            mass_upper_bound_kg,
        })
    }

    fn analyze(&self, radii: &[f64]) -> Result<Performance, DesignError> {
        let first = self.cases[0].evaluate(radii)?;
        let second = self.cases[1].evaluate(radii)?;
        let violation = first
            .constraints
            .iter()
            .chain(&second.constraints)
            .copied()
            .fold(0.0_f64, f64::max);
        Ok(Performance {
            mass_kg: first.mass,
            deflection_m: first.deflection.max(second.deflection),
            buckling_factor: first.fos_buckling.min(second.fos_buckling),
            yield_factor: first.fos_yielding.min(second.fos_yielding),
            violation,
        })
    }
}

impl ProblemBounds for TrussStudy {
    fn dimensions(&self) -> usize {
        MEMBERS.len()
    }

    fn lower_bounds(&self) -> &[f64] {
        &LOWER_RADII
    }

    fn upper_bounds(&self) -> &[f64] {
        &UPPER_RADII
    }
}

impl MultiObjectiveProblem for TrussStudy {
    fn objectives(&self) -> usize {
        2
    }

    fn evaluate(&mut self, radii: &[f64]) -> ProblemResult<Vec<f64>> {
        self.validate_candidate_length(radii.len())?;
        match self.analyze(radii) {
            Ok(performance) if performance.violation == 0.0 => Ok(vec![
                performance.mass_kg / self.mass_upper_bound_kg,
                performance.deflection_m / DEFLECTION_LIMIT_M,
            ]),
            // Feasible objectives are at most one. Every feasible design
            // dominates a design ranked by the size of its constraint violation.
            Ok(performance) => Ok(vec![2.0 + performance.violation; 2]),
            Err(_) => Ok(vec![1.0e6; 2]),
        }
    }
}

fn main() -> Result<(), Box<dyn Error>> {
    let mut study = TrussStudy::new()?;
    let baseline = study.analyze(&UPPER_RADII)?;
    let mut engine = Nsga2::builder(&mut study)
        .population_size(96)
        .generations(140)
        .build()?;
    let mut rng = StdRng::seed_from_u64(183);
    let report = engine.run(&mut rng)?;

    let mut designs = report
        .pareto_solutions
        .iter()
        .map(|radii| Ok((radii, study.analyze(radii)?)))
        .collect::<Result<Vec<_>, DesignError>>()?;
    designs.retain(|(_, performance)| performance.violation == 0.0);
    designs.sort_by(|(_, first), (_, second)| first.mass_kg.total_cmp(&second.mass_kg));
    let Some((lightest_radii, _)) = designs.first() else {
        return Err("The run found no feasible Pareto designs".into());
    };

    println!("Ten-member steel truss under vertical and lateral load cases");
    println!(
        "Limits {:.1} mm worst deflection and {:.1} minimum buckling and yield factors",
        1_000.0 * DEFLECTION_LIMIT_M,
        MINIMUM_SAFETY_FACTOR
    );
    println!(
        "Largest tube baseline {:.2} kg, {:.2} mm worst deflection",
        baseline.mass_kg,
        1_000.0 * baseline.deflection_m
    );
    println!(
        "{} feasible candidates on the final Pareto front after {} generations",
        designs.len(),
        report.generations
    );
    println!("Mass (kg)   Deflection (mm)   Buckling factor   Yield factor");
    let rows = designs.len().min(5);
    for index in 0..rows {
        let (_, design) = &designs[index * (designs.len() - 1) / (rows - 1).max(1)];
        println!(
            "{:9.2}   {:15.2}   {:15.2}   {:12.2}",
            design.mass_kg,
            1_000.0 * design.deflection_m,
            design.buckling_factor,
            design.yield_factor
        );
    }
    let radii_mm: Vec<_> = lightest_radii
        .iter()
        .map(|radius| format!("{:.1}", radius * 1_000.0))
        .collect();
    println!("Lightest design tube radii (mm) [{}]", radii_mm.join(", "));
    Ok(())
}
