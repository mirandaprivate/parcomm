fn main() -> anyhow::Result<()> {
    parcomm_bench::run(&[parcomm_bench::Backend::Public])
}
