//! The PC as the clock reference of a hosted recording (`docs/HOSTED.md`,
//! "Clock"): a small HTTP endpoint the phone sends `GET` to several times a
//! second while a recording is open. It answers `t2_us` (when the request
//! was in) and `t3_us` (just before the answer goes out) on a monotonic
//! clock of its own, and `boot`, which names that clock: another start of
//! the reference is another clock.
//!
//! The reference's clock is the host's: anything else the host does (a
//! turntable's steps, a shot asked for) is stamped with [`ClockServer::now_us`]
//! and lands on the same time line as the phone's frames once the capture's
//! clock exchanges are fitted ([`easyscanner_stream::clock::fits`]).
//!
//! The phone takes only a URL of a host on the local network: an IPv4
//! address in 10/8, 172.16/12, 192.168/16, 169.254/16 or 127/8, `localhost`,
//! or a name ending in `.local` ([`is_local_host`], the app's
//! `LocalAddress`). The endpoint listens on the address of the PC that the
//! phone reaches ([`local_ip_towards`]).

use std::io;
use std::net::{IpAddr, Ipv4Addr, SocketAddr, TcpListener, UdpSocket};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use serde_json::json;

use crate::http::{Answer, Request, Server};

/// The path the reference answers on.
pub const PATH: &str = "/clock";

/// A host on the local network as the phone takes it in a clock URL: an
/// IPv4 address in a private, link-local or loopback range (written without
/// leading zeros), `localhost`, or an mDNS name ending in `.local`.
pub fn is_local_host(host: &str) -> bool {
    let h = host.to_ascii_lowercase();
    let octets: Vec<&str> = h.split('.').collect();
    if octets.len() == 4 && octets.iter().all(|o| !o.is_empty() && o.len() <= 3 && o.bytes().all(|b| b.is_ascii_digit())) {
        if octets.iter().any(|o| o.parse::<u32>().unwrap_or(256) > 255 || (o.len() > 1 && o.starts_with('0'))) {
            return false;
        }
        let a: u32 = octets[0].parse().unwrap_or(0);
        let b: u32 = octets[1].parse().unwrap_or(0);
        return a == 10 || a == 127 || (a == 172 && (16..=31).contains(&b)) || (a == 192 && b == 168) || (a == 169 && b == 254);
    }
    let label = |l: &str| {
        !l.is_empty()
            && l.bytes().all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-')
            && !l.starts_with('-')
            && !l.ends_with('-')
    };
    h == "localhost" || h.strip_suffix(".local").is_some_and(|n| n.split('.').all(label))
}

/// The address of this machine that a packet to `peer` leaves from: the
/// one the phone can reach it on. No packet is sent.
pub fn local_ip_towards(peer: SocketAddr) -> io::Result<IpAddr> {
    let any: SocketAddr = if peer.is_ipv4() { (Ipv4Addr::UNSPECIFIED, 0).into() } else { "[::]:0".parse().expect("an address") };
    let s = UdpSocket::bind(any)?;
    s.connect(peer)?;
    Ok(s.local_addr()?.ip())
}

/// The clock reference, answering until it is dropped.
pub struct ClockServer {
    server: Server,
    url: String,
    epoch: Instant,
    boot: i64,
    answered: Arc<AtomicU64>,
}

impl ClockServer {
    /// Listens on `ip` (port 0: any free one). The URL the phone is given is
    /// `http://<ip>:<port>/clock`; `ip` must be one the phone takes.
    pub fn start(ip: IpAddr, port: u16) -> Result<ClockServer, String> {
        let IpAddr::V4(v4) = ip else {
            return Err(format!("{ip}: the phone takes only an IPv4 address for the clock reference"));
        };
        if !is_local_host(&v4.to_string()) {
            return Err(format!(
                "{ip} is not an address the phone takes for its clock reference (10/8, 172.16/12, 192.168/16, 169.254/16, 127/8): \
                 name another of this PC's addresses on the phone's network"
            ));
        }
        let listener = TcpListener::bind((ip, port)).map_err(|e| format!("the clock reference on {ip}:{port}: {e}"))?;
        let addr = listener.local_addr().map_err(|e| e.to_string())?;
        let epoch = Instant::now();
        // the start's wall time names this clock: another start, another name
        let boot = SystemTime::now().duration_since(UNIX_EPOCH).map_or(1, |d| d.as_millis() as i64);
        let answered = Arc::new(AtomicU64::new(0));
        let count = answered.clone();
        let handler = move |r: &Request| -> Answer {
            if r.path != PATH {
                return Answer::error(404, &format!("no route {}", r.path));
            }
            if r.method != "GET" {
                return Answer::error(405, &format!("{} is not for {PATH}", r.method));
            }
            let t2 = r.arrived.saturating_duration_since(epoch).as_micros() as i64;
            count.fetch_add(1, Ordering::Relaxed);
            let t3 = epoch.elapsed().as_micros() as i64;
            Answer::json(200, &json!({"t2_us": t2, "t3_us": t3, "boot": boot}))
        };
        let server = Server::start(listener, Arc::new(handler)).map_err(|e| e.to_string())?;
        Ok(ClockServer { server, url: format!("http://{}:{}{PATH}", ip, addr.port()), epoch, boot, answered })
    }

    /// The URL to give in `POST /record/open`.
    pub fn url(&self) -> &str {
        &self.url
    }

    pub fn addr(&self) -> SocketAddr {
        self.server.addr()
    }

    /// The reference clock now, µs: the clock of `t2_us` and `t3_us`.
    pub fn now_us(&self) -> i64 {
        self.epoch.elapsed().as_micros() as i64
    }

    /// The `boot` this reference answers.
    pub fn boot(&self) -> i64 {
        self.boot
    }

    /// Exchanges answered so far.
    pub fn answered(&self) -> u64 {
        self.answered.load(Ordering::Relaxed)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::http::Client;
    use std::time::Duration;

    #[test]
    fn the_phones_rule_for_a_reference_url() {
        for ok in ["10.0.0.1", "127.0.0.1", "172.16.5.4", "172.31.255.255", "192.168.0.10", "169.254.1.1", "localhost", "pc.local", "my-pc.lab.local"] {
            assert!(is_local_host(ok), "{ok}");
        }
        for bad in ["8.8.8.8", "172.32.0.1", "192.169.0.1", "010.0.0.1", "10.0.0.256", "example.com", "-pc.local", ".local", "10.0.0", "::1"] {
            assert!(!is_local_host(bad), "{bad}");
        }
    }

    #[test]
    fn the_reference_answers_its_monotonic_clock_and_its_name() {
        let c = ClockServer::start(IpAddr::V4(Ipv4Addr::LOCALHOST), 0).unwrap();
        assert!(c.url().starts_with("http://127.0.0.1:") && c.url().ends_with("/clock"), "{}", c.url());
        let mut client = Client::new(c.addr(), "127.0.0.1".into());
        let t = Duration::from_secs(5);
        let mut last = -1;
        for _ in 0..5 {
            let before = c.now_us();
            let a = client.request("GET", PATH, None, t).unwrap().json().unwrap();
            let after = c.now_us();
            let (t2, t3) = (a["t2_us"].as_i64().unwrap(), a["t3_us"].as_i64().unwrap());
            assert!(before <= t2 && t2 <= t3 && t3 <= after && t2 > last, "{before} {t2} {t3} {after}");
            assert_eq!(a["boot"].as_i64(), Some(c.boot()));
            last = t2;
        }
        assert_eq!(c.answered(), 5);
        assert_eq!(client.request("GET", "/other", None, t).unwrap().status, 404);
        assert_eq!(client.request("POST", PATH, None, t).unwrap().status, 405);
        assert!(ClockServer::start("8.8.8.8".parse().unwrap(), 0).is_err());
    }

    #[test]
    fn the_address_towards_a_peer_on_this_machine_is_loopback() {
        assert_eq!(local_ip_towards("127.0.0.1:8080".parse().unwrap()).unwrap(), IpAddr::V4(Ipv4Addr::LOCALHOST));
    }
}
