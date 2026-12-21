//! Who may connect to `easyscanner-host serve` (docs/STREAM.md, "Host"):
//! networks as `<ip>/<prefix>`, the address this PC reaches its LAN from,
//! and the networks of its interfaces.

use std::fmt;
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, UdpSocket};

/// A network: the addresses that share the first `prefix` bits of `addr`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Net {
    pub addr: IpAddr,
    pub prefix: u8,
}

impl Net {
    /// `<ip>` (that address alone) or `<ip>/<prefix>`.
    pub fn parse(s: &str) -> Result<Net, String> {
        let (ip, prefix) = s.split_once('/').map_or((s, None), |(a, p)| (a, Some(p)));
        let addr: IpAddr = ip.trim().parse().map_err(|_| format!("{s:?}: not an address"))?;
        let max = if addr.is_ipv4() { 32 } else { 128 };
        let prefix = match prefix {
            None => max,
            Some(p) => p.trim().parse::<u8>().ok().filter(|p| *p <= max).ok_or_else(|| format!("{s:?}: a prefix of 0 to {max} bits"))?,
        };
        Ok(Net { addr: addr.to_canonical(), prefix })
    }

    /// `ip` is in the network (an IPv4 address mapped into IPv6 as itself).
    pub fn contains(&self, ip: IpAddr) -> bool {
        match (self.addr, ip.to_canonical()) {
            (IpAddr::V4(n), IpAddr::V4(a)) => {
                let mask = if self.prefix == 0 { 0 } else { u32::MAX << (32 - self.prefix as u32) };
                u32::from(n) & mask == u32::from(a) & mask
            }
            (IpAddr::V6(n), IpAddr::V6(a)) => {
                let mask = if self.prefix == 0 { 0 } else { u128::MAX << (128 - self.prefix as u32) };
                u128::from(n) & mask == u128::from(a) & mask
            }
            _ => false,
        }
    }

    /// The private, link-local and loopback networks: where a phone on the
    /// same LAN is, when the PC's own networks cannot be told.
    pub fn private() -> Vec<Net> {
        ["10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16", "169.254.0.0/16", "127.0.0.0/8", "fc00::/7", "fe80::/10", "::1/128"]
            .iter()
            .map(|s| Net::parse(s).expect("a network"))
            .collect()
    }
}

impl fmt::Display for Net {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}/{}", self.addr, self.prefix)
    }
}

/// The address this PC reaches its LAN from: the one its route to the
/// outside leaves by (no packet is sent), if it has one.
pub fn lan_address() -> Option<IpAddr> {
    let s = UdpSocket::bind((Ipv4Addr::UNSPECIFIED, 0)).ok()?;
    s.connect((Ipv4Addr::new(192, 0, 2, 1), 9)).ok()?;
    let ip = s.local_addr().ok()?.ip();
    (!ip.is_unspecified() && !ip.is_loopback()).then_some(ip)
}

/// The networks of this PC's interfaces, each with its own address; empty
/// where they cannot be told.
pub fn interfaces() -> Vec<Net> {
    #[cfg(unix)]
    {
        unix::interfaces()
    }
    #[cfg(not(unix))]
    {
        Vec::new()
    }
}

/// Who may connect to a host listening on `bind`: the network of the
/// interface that has `bind` (a /24, or a /64, when the interfaces cannot be
/// told); for an unspecified `bind`, the networks of every interface, else
/// [`Net::private`].
pub fn default_allow(bind: IpAddr) -> Vec<Net> {
    let ifs = interfaces();
    if bind.is_unspecified() {
        return if ifs.is_empty() { Net::private() } else { ifs };
    }
    let own: Vec<Net> = ifs.into_iter().filter(|n| n.addr == bind.to_canonical()).collect();
    if !own.is_empty() {
        return own;
    }
    vec![Net { addr: bind.to_canonical(), prefix: if bind.is_ipv4() { 24 } else { 64 } }]
}

#[cfg(unix)]
mod unix {
    use super::*;

    fn ip_of(sa: *const libc::sockaddr) -> Option<IpAddr> {
        if sa.is_null() {
            return None;
        }
        // SAFETY: getifaddrs gives sockaddrs of the size their family says
        unsafe {
            match (*sa).sa_family as i32 {
                libc::AF_INET => Some(IpAddr::V4(Ipv4Addr::from(u32::from_be((*(sa as *const libc::sockaddr_in)).sin_addr.s_addr)))),
                libc::AF_INET6 => Some(IpAddr::V6(Ipv6Addr::from((*(sa as *const libc::sockaddr_in6)).sin6_addr.s6_addr))),
                _ => None,
            }
        }
    }

    pub fn interfaces() -> Vec<Net> {
        let mut out = Vec::new();
        let mut ifap: *mut libc::ifaddrs = std::ptr::null_mut();
        // SAFETY: the list getifaddrs makes is walked, then freed once
        unsafe {
            if libc::getifaddrs(&mut ifap) != 0 {
                return out;
            }
            let mut cur = ifap;
            while !cur.is_null() {
                let ifa = &*cur;
                if let (Some(addr), Some(mask)) = (ip_of(ifa.ifa_addr), ip_of(ifa.ifa_netmask)) {
                    let prefix = match mask {
                        IpAddr::V4(m) => u32::from(m).count_ones(),
                        IpAddr::V6(m) => u128::from(m).count_ones(),
                    };
                    out.push(Net { addr, prefix: prefix as u8 });
                }
                cur = ifa.ifa_next;
            }
            libc::freeifaddrs(ifap);
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn networks_are_read_and_hold_their_addresses() {
        let n = Net::parse("192.168.0.0/24").unwrap();
        assert!(n.contains("192.168.0.215".parse().unwrap()));
        assert!(!n.contains("192.168.1.2".parse().unwrap()));
        assert!(n.contains("::ffff:192.168.0.7".parse().unwrap()), "an IPv4 peer of an IPv6 socket");
        assert!(!n.contains("fe80::1".parse().unwrap()));
        assert_eq!(Net::parse("10.1.2.3").unwrap(), Net { addr: "10.1.2.3".parse().unwrap(), prefix: 32 });
        assert!(Net::parse("0.0.0.0/0").unwrap().contains("8.8.8.8".parse().unwrap()));
        assert!(Net::parse("fe80::/10").unwrap().contains("fe80::abcd".parse().unwrap()));
        for bad in ["192.168.0.0/33", "x", "10.0.0.0/-1", "::/129"] {
            assert!(Net::parse(bad).is_err(), "{bad}");
        }
        assert_eq!(Net::parse("192.168.0.0/24").unwrap().to_string(), "192.168.0.0/24");
    }

    #[test]
    fn a_host_on_the_loopback_takes_the_loopback() {
        let allow = default_allow("127.0.0.1".parse().unwrap());
        assert!(allow.iter().any(|n| n.contains("127.0.0.1".parse().unwrap())), "{allow:?}");
        assert!(!allow.iter().any(|n| n.contains("192.168.0.1".parse().unwrap())), "{allow:?}");
    }
}
