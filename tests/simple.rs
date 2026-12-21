use benchfun::*;

#[test]
fn default_fitness_prefers_the_sphere_minimizer() {
    let mut fitness = jeans::Settings::default().fitness_function;

    assert!(fitness(vec![0.0, 0.0]) > fitness(vec![1.0, 1.0]));
}

#[test]
fn simple() {
    // Instantiate and define settings
    let settings = jeans::Settings::default();

    // Create optimizer and solve
    let mut opt = jeans::Optimizer::new(settings);
    opt.solve();
}

#[test]
fn medium() {
    // Instantiate and define settings
    let mut settings = jeans::Settings::default();
    settings.set_fitness_function(benchfun::single::Rastrigin::f);
    settings.number_of_generations = 100;
    settings.population_size = 10;
    settings.lower_bound = vec![0.0, 0.0];

    // Create optimizer and solve
    let mut opt = jeans::Optimizer::new(settings);
    opt.solve();
}
