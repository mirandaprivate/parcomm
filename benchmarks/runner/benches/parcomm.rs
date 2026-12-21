use parcomm_bench::Backend::{Dory, Qafold};

fn main() -> anyhow::Result<()> {
    parcomm_bench::run(&[Dory, Qafold])
}
