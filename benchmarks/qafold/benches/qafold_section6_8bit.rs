#[allow(dead_code)]
#[path = "../../../qafold/f65521/examples/section6.rs"]
mod cli;

fn main() -> parcomm_qafold::Result<()> {
    let mut args: Vec<_> = std::env::args().collect();
    if args.last().is_some_and(|v| v == "--bench") {
        args.pop();
    }
    cli::run(args.into_iter().skip(1))
}
