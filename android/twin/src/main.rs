//! `easyscanner-host` with a room's twin to ask: `easyscanner-twin replay <capture> --boardless <file> --room --twin <room>`.
//! It is that program, option for option; only `--twin` has something behind it here.

use std::process::ExitCode;

#[path = "../../core/host/src/main.rs"]
mod host;

fn main() -> ExitCode {
    let _ = easyscanner_host::boardless::OPEN_TWIN.set(easyscanner_twin::open);
    host::main()
}
