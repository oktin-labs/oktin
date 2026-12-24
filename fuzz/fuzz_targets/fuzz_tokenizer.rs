#![no_main]
use libfuzzer_sys::fuzz_target;
use oktin_tokenizer::BpeTokenizer;

fuzz_target!(|data: &[u8]| {
    if let Ok(s) = std::str::from_utf8(data) {
        let tok = BpeTokenizer::from_json_str(s);
        if let Ok(t) = tok {
            let ids = t.encode_with_special("hello <|im_start|>world");
            let _ = t.decode(&ids);
        }
    }
});
