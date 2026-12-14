//! The vision tower's blocks on the card, in memory that is free between passes. The weights come block by block from the
//! projector file: they take less time to copy than to work out.
use super::cuda::Cu;
use crate::load::{D, P};
use crate::vision::{FF, HW, M4, N, NH, Tower};

const F: usize = 4;
/// bytes kept for the turns and the norms' and products' added rows
const TAIL: usize = 4 << 20;
/// `x`: the n patches' first rows; `cs`: each one's cosines and sines. `room`: two places on the card and their bytes.
/// None if the picture is too large for them.
pub fn see(cu: &Cu, room: [(u64, usize); 2], tw: &Tower, x: P<f32>, n: usize, cs: &[f32]) -> Option<Vec<f32>> {
    // x, its normed rows and the attention's in the one; queries, keys and values and then scores or weights in the other
    let row = n * N * F;
    let ([(r, rn), (z, zn)], w) = (room, room[1].0 + 3 * row as u64);
    if 3 * row > rn || 3 * row + TAIL + (44 << 20) > zn { return None; }
    let (y, att, some) = (r + row as u64, r + 2 * row as u64, zn - 3 * row - TAIL);
    let tail = w + some as u64;
    let vecs = tail + (n * HW * F) as u64;
    if n * HW * F + 40 * M4 > TAIL { return None; }
    cu.here();
    cu.sync();
    cu.up(r, unsafe { x.sl(0, n * N) });
    cu.up(tail, cs);
    // (what is copied may still be in use by the kernels before)
    let put = |v: &[&[f32]]| -> Vec<u64> { cu.sync(); let mut a = vecs; v.iter().map(|v| { let p = a; cu.up(p, v); a += (v.len() * F) as u64; p }).collect() };
    let mul = |k: &str, w: u64, x: u64, y: u64, b: u64, [rows, cols, n]: [usize; 3], [ws, xs, ys]: [usize; 3]| {
        // (a head's 72 channels in one block; every `cols` is a multiple of 8)
        let (r, b2) = if k == "vis_v" { (72, 192) } else { (64, 256) };
        cu.go(k, rows.div_ceil(r), n.div_ceil(128), b2, &[w, x, y, b, rows as u64, cols as u64, n as u64, ws as u64, xs as u64, ys as u64]);
    };
    // the weights are read from the SSD two blocks ahead
    let ahead = |l: usize| if let Some(b) = tw.blk.get(l) { b.w.iter().for_each(|n| crate::sys::ahead(tw.w(n))) } else { ["mm.0.weight", "mm.2.weight"].iter().for_each(|n| crate::sys::ahead(tw.w(n))) };
    (0..2).for_each(ahead);
    for (l, b) in tw.blk.iter().enumerate() {
        ahead(l + 2);
        let v = put(&[&b.ln1[0], &b.ln1[1], &b.ln2[0], &b.ln2[1], &b.bias[0], &b.bias[1], &b.bias[2], &b.bias[3]]);
        cu.up(w, tw.w(&b.w[0]));
        cu.go("vis_norm", n, 1, 128, &[r, y, v[0], v[1]]);
        mul("vis_w", w, y, z, v[4], [3 * N, N, n], [N, N, 3 * N]);
        cu.go("vis_turn", n, 1, 128, &[z, tail]);
        // a head at a time, and as many queries as there is room for the scores of
        let q = (some / F / n / 64 * 64).min(n);
        for h in 0..NH { for t in (0..n).step_by(q) {
            let (m, at) = ((n - t).min(q), |k: usize, t: usize| z + ((t * 3 * N + k * N + h * HW) * F) as u64);
            mul("vis_s", at(1, 0), at(0, t), w, 0, [n, HW, m], [3 * N, 3 * N, n]);
            cu.go("vis_soft", m, 1, 256, &[w, n as u64]);
            mul("vis_v", at(2, 0), w, att + ((t * N + h * HW) * F) as u64, 0, [HW, n, m], [3 * N, n, N]);
        } }
        cu.sync();
        let [out, up, down] = [1, 2, 3].map(|i| tw.w(&b.w[i]));
        let (w2, w3) = (w + (out.len() * 2) as u64, w + ((out.len() + up.len()) * 2) as u64);
        let g = w3 + (down.len() * 2) as u64;
        for (p, v) in [(w, out), (w2, up), (w3, down)] { cu.up(p, v); }
        mul("vis_w", w, att, y, v[5], [N, N, n], [N; 3]);
        cu.go("vis_add", n, 1, 128, &[r, y]);
        cu.go("vis_norm", n, 1, 128, &[r, y, v[2], v[3]]);
        let q = (some - (g - w) as usize) / (FF * F) / 64 * 64;
        for t in (0..n).step_by(q) {
            let (m, o) = ((n - t).min(q), (t * N * F) as u64);
            mul("vis_w", w2, y + o, g, v[6], [FF, N, m], [N, N, FF]);
            cu.go("vis_gelu", m, 1, 256, &[g, FF as u64]);
            mul("vis_w", w3, g, att + o, v[7], [N, FF, m], [FF, FF, N]);
        }
        cu.go("vis_add", n, 1, 128, &[r, att]);
    }
    let v = put(&[&tw.post[0], &tw.post[1], &tw.mm_b[0], &tw.mm_b[1]]);
    cu.up(w, tw.w("mm.0.weight"));
    cu.go("vis_norm", n, 1, 128, &[r, y, v[0], v[1]]);
    mul("vis_w", w, y, z, v[2], [M4, M4, n / 4], [M4; 3]);
    cu.go("vis_gelu", n / 4, 1, 256, &[z, M4 as u64]);
    cu.sync();
    cu.up(w, tw.w("mm.2.weight"));
    mul("vis_w", w, z, att, v[3], [D, M4, n / 4], [M4, M4, D]);
    cu.sync();
    let mut o = vec![0f32; n / 4 * D];
    cu.down(&mut o, att);
    Some(o)
}
