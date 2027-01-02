pub mod bench;
pub mod cache;
pub mod doctor;
pub mod help;
pub mod launch;
pub mod models;
pub mod ops;
pub mod parity;
pub mod speculative;
pub mod ssd;
pub mod zdr;

pub fn parse_flag_value(args: &[String], flag: &str) -> Option<String> {
    args.windows(2).find(|w| w[0] == flag).map(|w| w[1].clone())
}
