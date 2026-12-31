// /crates/cocursive-cli/src/main.rs
#![forbid(unsafe_code)]

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let code = cocursive_cli::run_cli_from_args(&args, None);
    if code != 0 {
        std::process::exit(code);
    }
}
