//! The scan in a window beside the guide's page: README.md.

// a program with a window opens no console of its own; it speaks in the one it was started from
#![windows_subsystem = "windows"]

use std::process::ExitCode;

use easyscanner_viewer::eye::{self, Eye};
use easyscanner_viewer::stills::Stills;
use easyscanner_viewer::window::{self, Asked};

const HELP: &str = "The room that is being scanned, as it grows.

    easyscanner-viewer                      the scan that goes on, through the guide: http://127.0.0.1:8770/room
    easyscanner-viewer ROOM                 a finished room: its folder, with room.bin and room.json in it

  --room URL       where the feed is (docs/LIVE_FEED.md): the guide's, or a builder's own, http://127.0.0.1:8772
  --host URL       where the scan of a thing is seen, where there is no room (default: http://127.0.0.1:8192)
  --layer URL      what another program wants to see in the room, or a file with it; as often as there are such
  --phone URL      no window: the room as the phone would see it, for its own screen, by way of the host that has it (docs/REMOTE.md, GET /eye), say
                   http://127.0.0.1:8192; --ffmpeg PROGRAM: which one encodes it (default: ffmpeg)
  --led            it closes when its standard input does: so it does not outlive who started it; --stays: but not with a finished room in it
  --light, --dark  the words and the cloud bright or not, whatever the scan does
  --stills FILE    pictures of it without a window, for whoever works on it (src/stills.rs), with
  --out FOLDER, --size WxH, --film PICTURES_A_SECOND
";

fn asked() -> Result<(Asked, Option<Eye>), String> {
    let (mut phone, mut ffmpeg) = (None, None);
    let mut a = Asked { room: "http://127.0.0.1:8770/room".into(), host: Some("http://127.0.0.1:8192".into()), ..Asked::default() };
    let (mut args, mut steps, mut out, mut size, mut film) = (std::env::args().skip(1), None, None, [1280, 900], 0.0);
    while let Some(x) = args.next() {
        let mut value = || args.next().ok_or(format!("{x}: of what?"));
        match x.as_str() {
            "--room" => a.room = value()?,
            "--host" => a.host = Some(value()?).filter(|h| h != "none"),
            "--phone" => phone = Some(value()?),
            "--ffmpeg" => ffmpeg = Some(value()?),
            "--led" => a.led = true,
            "--stays" => a.stays = true,
            "--layer" => a.layers.push(value()?),
            "--light" => a.lit = Some(true),
            "--dark" => a.lit = Some(false),
            "--stills" => {
                let f = value()?;
                let b = std::fs::read(&f).map_err(|e| format!("{f}: {e}"))?;
                steps = Some(serde_json::from_slice(&b).map_err(|e| format!("{f}: {e}"))?);
            }
            "--out" => out = Some(value()?),
            "--size" => {
                let v = value()?;
                size = v.split_once('x').and_then(|(w, h)| Some([w.parse().ok()?, h.parse().ok()?])).ok_or(format!("--size {v}: 1280x900, say"))?;
            }
            "--film" => film = value()?.parse().map_err(|e| format!("--film: {e}"))?,
            "-h" | "--help" => return Err(HELP.into()),
            _ if x.starts_with('-') => return Err(format!("{x} is not known.\n\n{HELP}")),
            _ => a.folder = Some(x.into()),
        }
    }
    a.stills = steps.map(|steps| Stills { size, steps, out: out.unwrap_or_else(|| ".".into()).into(), film });
    let eye = phone.map(|phone| Eye { phone, room: a.room.clone(), ffmpeg: ffmpeg.unwrap_or("ffmpeg".into()).into(), led: a.led });
    Ok((a, eye))
}

/// The console of whoever started it, if there is one: without this what it says there would be lost. Where its words go into a file or to a program they go there.
#[cfg(windows)]
fn speak_there() {
    use std::os::windows::io::AsRawHandle;
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn AttachConsole(process: u32) -> i32;
    }
    const OF_WHO_STARTED_IT: u32 = u32::MAX;
    if std::io::stderr().as_raw_handle().is_null() {
        // SAFETY: it takes a number and gives one back; that there is no console is no error.
        unsafe { AttachConsole(OF_WHO_STARTED_IT) };
    }
}

#[cfg(not(windows))]
fn speak_there() {}

fn main() -> ExitCode {
    speak_there();
    match asked().and_then(|(a, eye)| eye.map_or_else(|| window::run(a), eye::run)) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("{e}");
            ExitCode::FAILURE
        }
    }
}
