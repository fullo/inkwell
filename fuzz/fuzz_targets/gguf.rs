#![no_main]
#[allow(dead_code)]
#[path = "../../src/gguf.rs"]
mod gguf;

libfuzzer_sys::fuzz_target!(|data: &[u8]| {
    // any input: an error or a header whose tensors all lie inside the input, never a panic
    if let Ok(h) = gguf::parse(data) {
        for t in h.tensors.values() {
            assert!(t.offset + t.size <= data.len());
        }
    }
});
