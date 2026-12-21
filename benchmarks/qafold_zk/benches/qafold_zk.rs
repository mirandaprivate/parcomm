#[allow(dead_code)]
#[path = "../src/main.rs"]
mod cli;

fn main() -> anyhow::Result<()> {
    let mut args: Vec<_> = std::env::args_os().skip(1).collect();
    if args.last().is_some_and(|v| v == "--bench") {
        args.pop();
    }
    if args.is_empty() {
        println!("Pass a section6-zk command after -- (register, prove, verify-registered, ...).");
        return Ok(());
    }
    cli::run(&args)
}
