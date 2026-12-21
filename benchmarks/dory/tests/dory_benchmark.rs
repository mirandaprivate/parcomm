// The real CLI uses harness = false. Include its tests in the normal Cargo
// integration suite so they run without a checkpoint or the formal 64 threads.
#[allow(dead_code)]
#[path = "../benches/experiment.rs"]
mod experiment;
