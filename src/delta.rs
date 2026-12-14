//! Gated DeltaNet over many tokens: 16 of them at a time against the state, as matrix products.
//!
//! One token does S = a S + e k', with e = b (v - a S k), and gives S q / sqrt(128). Over a block, every product with S
//! is a product with the block's first S plus small corrections from the e's so far, weighted by the products of the
//! keys and queries among themselves. So S is read once and written once a block, not three times a token.
use crate::kern::sigmoid;
#[cfg(target_arch = "aarch64")]
#[path = "arm/delta.rs"]
mod arch;
#[cfg(target_arch = "x86_64")]
#[path = "x86/delta.rs"]
mod arch;
pub use arch::*;

pub const B: usize = 16;
/// a key head's block: X' (the keys and queries, [128][32]), their products with the keys ([16][32]), the keys
pub const KB: usize = 128 * 32 + 16 * 32 + 16 * 128;

/// beta and alpha of value head h for the m tokens whose 64 raw values are at ba
pub unsafe fn gates(ba: *const f32, h: usize, dt: f32, a: f32, m: usize) -> ([f32; B], [f32; B]) {
    let (mut be, mut al) = ([0f32; B], [0f32; B]);
    for t in 0..m {
        let (b, x) = unsafe { (*ba.add(t * 64 + h), *ba.add(t * 64 + 32 + h) + dt) };
        be[t] = sigmoid(b);
        al[t] = ((if x > 20.0 { x } else { x.exp().ln_1p() }) * a).exp();
    }
    (be, al)
}
