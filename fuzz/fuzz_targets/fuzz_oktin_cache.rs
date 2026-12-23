#![no_main]
use libfuzzer_sys::fuzz_target;
use oktin_loader::q4_cache::parse_q4_cache_bytes;

fuzz_target!(|data: &[u8]| {
    if data.len() >= 8 {
        let fp = u64::from_le_bytes(data[0..8].try_into().unwrap());
        let _ = parse_q4_cache_bytes(&data[8..], fp);
    }
    let _ = parse_q4_cache_bytes(data, 0);
});
