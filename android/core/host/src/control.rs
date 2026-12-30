//! A port of 127.0.0.1 on which programs of this PC drive a running
//! `easyscanner-host live` (docs/REMOTE.md): the standard input's commands
//! for a program that did not start it, with their answers.
//!
//! One line in, one line of JSON out, then the connection is closed:
//! `status`, `end`, or an engine command (`SCAN_START`, `EXPORT_PLY <file>`,
//! …). The answer is `{"ok": …}` or `{"error": "<text>"}`. A web page can make
//! a browser send a request to this port, with a method of its choice as the
//! first word: a line that ends as an HTTP request's does is refused, and
//! nothing after the first line is read.

use std::io::{BufRead, BufReader, Read, Write};
use std::net::{Ipv4Addr, TcpListener, TcpStream};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use serde_json::{Value, json};

use crate::live::{Stream, parse_command};

/// The longest line read.
const MAX_LINE: u64 = 64 * 1024;
/// How long a program has to send its line, and to read its answer.
const IO_WAIT: Duration = Duration::from_secs(5);
/// How long an engine command may take: an export or the end of a session writes files.
const ANSWER_WAIT: Duration = Duration::from_secs(60);

/// The listener; dropped, it takes no more.
pub struct Control {
    stop: Arc<AtomicBool>,
    port: u16,
}

impl Control {
    /// Listens on 127.0.0.1:`port` (0: any free one) for `stream`.
    pub fn listen(port: u16, stream: Arc<Stream>) -> Result<Control, String> {
        Control::serve(port, move |line| answer(&stream, line))
    }

    pub(crate) fn serve(port: u16, answer: impl Fn(&str) -> Value + Send + Sync + 'static) -> Result<Control, String> {
        let l = TcpListener::bind((Ipv4Addr::LOCALHOST, port)).map_err(|e| format!("--control {port}: {e}"))?;
        let port = l.local_addr().map_err(|e| e.to_string())?.port();
        let stop = Arc::new(AtomicBool::new(false));
        let stopped = stop.clone();
        let answer = Arc::new(answer);
        std::thread::Builder::new()
            .name("control".into())
            .spawn(move || {
                for s in l.incoming() {
                    if stopped.load(Ordering::SeqCst) {
                        return;
                    }
                    let Ok(s) = s else { continue };
                    // each on its own thread: a status is answered while a long command runs
                    let a = answer.clone();
                    let _ = std::thread::Builder::new().name("control-client".into()).spawn(move || {
                        if let Err(e) = client(s, &*a) {
                            log::debug!("control: {e}");
                        }
                    });
                }
            })
            .map_err(|e| e.to_string())?;
        eprintln!("control: 127.0.0.1:{port}");
        Ok(Control { stop, port })
    }

    /// The port it listens on.
    pub fn port(&self) -> u16 {
        self.port
    }
}

impl Drop for Control {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::SeqCst);
        // wakes the listener, which sees the stop
        let _ = TcpStream::connect((Ipv4Addr::LOCALHOST, self.port));
    }
}

fn client(mut s: TcpStream, answer: &dyn Fn(&str) -> Value) -> std::io::Result<()> {
    s.set_read_timeout(Some(IO_WAIT))?;
    s.set_write_timeout(Some(IO_WAIT))?;
    let mut line = String::new();
    BufReader::new(s.try_clone()?.take(MAX_LINE)).read_line(&mut line)?;
    let line = line.trim();
    let mut out = if is_http(line) { json!({"error": "not over HTTP"}) } else { answer(line) }.to_string();
    out.push('\n');
    s.write_all(out.as_bytes())
}

/// An HTTP request's first line, `<method> <path> HTTP/1.1`.
fn is_http(line: &str) -> bool {
    line.rsplit(char::is_whitespace).next().is_some_and(|w| w.starts_with("HTTP/"))
}

fn answer(stream: &Stream, line: &str) -> Value {
    match line {
        "status" => json!({"ok": stream.status()}),
        "end" => {
            stream.end("done");
            json!({"ok": "ending"})
        }
        _ => match parse_command(line) {
            Some((code, arg)) => match stream.ask(code, &arg, ANSWER_WAIT) {
                // the engine's own words, a refusal among them
                Some(a) if a.starts_with("refused:") => json!({"error": a}),
                Some(a) => json!({"ok": a}),
                None => json!({"error": "the engine did not answer: the stream is over, or it is busy"}),
            },
            None => json!({"error": format!("{line:?}: not status, end or an engine command")}),
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn say(port: u16, text: &str) -> String {
        let mut s = TcpStream::connect((Ipv4Addr::LOCALHOST, port)).unwrap();
        s.write_all(text.as_bytes()).unwrap();
        let mut out = String::new();
        s.read_to_string(&mut out).unwrap();
        out
    }

    #[test]
    fn one_line_is_answered_and_nothing_after_it_is_read() {
        let c = Control::serve(0, |l| json!({"ok": l})).unwrap();
        assert_eq!(say(c.port(), "status\n"), "{\"ok\":\"status\"}\n");
        assert_eq!(say(c.port(), "status\nend\n"), "{\"ok\":\"status\"}\n");
        // a browser's request, whose method a page may choose
        for request in ["POST / HTTP/1.1\r\n\r\nend\n", "CLOUD_CLEAR / HTTP/1.1\r\nHost: x\r\n\r\n"] {
            assert_eq!(say(c.port(), request), "{\"error\":\"not over HTTP\"}\n");
        }
    }

    #[test]
    fn a_port_in_use_is_said_and_a_dropped_control_lets_its_port_go() {
        let c = Control::serve(0, |_| Value::Null).unwrap();
        let port = c.port();
        let e = Control::serve(port, |_| Value::Null).err().unwrap();
        assert!(e.starts_with(&format!("--control {port}: ")), "{e}");
        drop(c);
        let again = (0..50).any(|_| {
            std::thread::sleep(Duration::from_millis(20));
            Control::serve(port, |_| Value::Null).is_ok()
        });
        assert!(again);
    }
}
