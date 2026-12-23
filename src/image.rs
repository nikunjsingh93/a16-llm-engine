//! JPEG and PNG pictures as RGB, and their resizing. Taken from ToRc's model/src/vision/pixel.rs (MIT or Apache-2.0;
//! see THIRD-PARTY-NOTICES.md), whose resizing follows llama.cpp's and Pillow's bicubic filter. Here only that filter
//! is kept, and the base64 reader is added.

/// One RGB image: 3 bytes a pixel, row-major, no padding.
#[derive(Clone, Debug, PartialEq)]
pub struct Pixmap {
    pub w: usize,
    pub h: usize,
    pub rgb: Vec<u8>,
}

/// Images above this many pixels are refused: they bound the allocations a hostile upload can force.
const MAX_PIXELS: u64 = 1 << 26;

/// A resize target above this per side is refused, the same cap llama.cpp's resize_pillow puts on the target.
const MAX_DIM: usize = 65536;

/// Decodes a JPEG or a PNG into RGB. Sniffs the magic bytes. The error names the reason (unsupported marker,
/// truncated stream, bad checksum, colour type we do not read).
pub fn decode(bytes: &[u8]) -> Result<Pixmap, String> {
    if bytes.starts_with(&[0x89, b'P', b'N', b'G', 0x0d, 0x0a, 0x1a, 0x0a]) {
        return png_decode(bytes);
    }
    if bytes.starts_with(&[0xFF, 0xD8]) {
        return jpeg_decode(bytes);
    }
    Err("decode: the bytes start with neither the png signature nor a jpeg soi marker".to_string())
}

impl Pixmap {
    /// Resizes to w x h. The filter and its coefficient precomputation follow llama.cpp's mtmd resize_pillow
    /// (see compute_weights) so both engines pick the same pixels. A target equal to the source is a plain copy;
    /// a target of 0 or above MAX_DIM a side gives an empty 0x0 pixmap rather than an unusable allocation.
    pub fn resize(&self, w: usize, h: usize) -> Pixmap {
        if self.w == w && self.h == h {
            return self.clone();
        }
        if w == 0 || h == 0 || w > MAX_DIM || h > MAX_DIM || self.w == 0 || self.h == 0 {
            return Pixmap { w: 0, h: 0, rgb: Vec::new() };
        }

        // the filter support radius, as in resize_pillow
        let support = 2.0f32;

        // the two separable passes work on f32 samples; the intermediate stays f32 (llama.cpp keeps u8 between
        // the passes after its fixed-point rounding, the source of the +-1 the tests allow against PIL)
        let mut cur: Vec<f32> = self.rgb.iter().map(|&v| v as f32).collect();
        let mut cw = self.w;
        if w != self.w {
            let (bounds, weights, ksize) = compute_weights(self.w, w, support);
            cur = resample_horizontal(&cur, self.w, self.h, w, &bounds, &weights, ksize);
            cw = w;
        }
        if h != self.h {
            let (bounds, weights, ksize) = compute_weights(self.h, h, support);
            cur = resample_vertical(&cur, cw, h, &bounds, &weights, ksize);
        }

        // clip8 over the rounding the fixed-point bias (0.5 added before the shift) performs in C++
        let rgb: Vec<u8> = cur.iter().map(|&v| clip8(v + 0.5)).collect();
        Pixmap { w, h, rgb }
    }
    /// The same with OpenCV's bicubic filter (four pixels each way, also when the picture shrinks), which Mistral's models learned with.
    #[cfg(gpu)]
    /// What it gives is not rounded.
    pub fn cubic(&self, w: usize, h: usize) -> Vec<f32> {
        if (self.w, self.h) == (w, h) { return self.rgb.iter().map(|&v| v as f32).collect(); }
        let f = |from: usize, to: usize| -> Vec<([usize; 4], [f32; 4])> {
            (0..to).map(|i| {
                const A: f32 = -0.75;
                let at = ((i as f64 + 0.5) * (from as f64 / to as f64) - 0.5) as f32;
                let (x, y) = (at - at.floor(), 1.0 - (at - at.floor()));
                let w = [A * x * y * y, ((A + 2.0) * x - (A + 3.0)) * x * x + 1.0, ((A + 2.0) * y - (A + 3.0)) * y * y + 1.0];
                (std::array::from_fn(|j| (at.floor() as isize + j as isize - 1).clamp(0, from as isize - 1) as usize), [w[0], w[1], w[2], 1.0 - w[0] - w[1] - w[2]])
            }).collect()
        };
        let (cols, rows) = (f(self.w, w), f(self.h, h));
        let mut rgb = Vec::with_capacity(w * h * 3);
        for (ys, wy) in &rows { for (xs, wx) in &cols { for c in 0..3 {
            rgb.push((0..4).map(|j| (0..4).map(|i| self.rgb[(ys[j] * self.w + xs[i]) * 3 + c] as f32 * wx[i]).sum::<f32>() * wy[j]).sum::<f32>());
        } } }
        rgb
    }
    /// As a PNG file, not compressed.
    pub fn png(&self) -> Vec<u8> {
        let raw: Vec<u8> = self.rgb.chunks(self.w * 3).flat_map(|r| std::iter::once(&0u8).chain(r)).copied().collect();
        let (mut z, n) = (vec![0x78, 1], raw.chunks(65535).len());
        for (i, c) in raw.chunks(65535).enumerate() {
            z.push((i + 1 == n) as u8);
            z.extend((c.len() as u16).to_le_bytes());
            z.extend((!(c.len() as u16)).to_le_bytes());
            z.extend(c);
        }
        z.extend(adler32(&raw).to_be_bytes());
        let mut o = b"\x89PNG\r\n\x1a\n".to_vec();
        let mut part = |name: &[u8], d: &[u8]| {
            let x = [name, d].concat();
            o.extend((d.len() as u32).to_be_bytes());
            o.extend(&x);
            o.extend(crc32(&x).to_be_bytes());
        };
        let size = [(self.w as u32).to_be_bytes(), (self.h as u32).to_be_bytes()].concat();
        part(b"IHDR", &[&size[..], &[8, 2, 0, 0, 0]].concat());
        part(b"IDAT", &z);
        part(b"IEND", &[]);
        o
    }
}

/// clip8 from resize_pillow: an already rounded value clamped to the 8-bit range (a NaN falls to 0).
fn clip8(rounded: f32) -> u8 {
    if !(rounded > 0.0) {
        0
    } else if rounded > 255.0 {
        255
    } else {
        rounded as u8
    }
}

/// resample_filter from resize_pillow: the weight for a distance x from the pixel centre. a = -0.5 is the cubic
/// Pillow (and PyTorch with antialias) uses, not the a = -0.75 GGML uses.
fn resample_filter(x: f32) -> f32 {
    let x = if x < 0.0 { -x } else { x };
    const A: f32 = -0.5;
    if x < 1.0 {
        ((A + 2.0) * x - (A + 3.0)) * x * x + 1.0
    } else if x < 2.0 {
        (((x - 5.0) * x + 8.0) * x - 4.0) * A
    } else {
        0.0
    }
}

/// precompute_weights from resize_pillow: the per-output-pixel bounds and filter weights for one axis. scale is
/// in/out with the half-pixel-centre convention (center = (xx + 0.5) * scale), not (in-1)/(out-1): the C++ this
/// mirrors widens the filter by scale when downscaling and keeps support when upscaling (filterscale = max(scale,
/// 1)). The int16-weight variant of the C++ exists only for the torchvision flag, which this enum does not carry,
/// so only the float weights are ported. bounds[xx] is (xmin, xcnt) and weights[xx * ksize + x] the weight of
/// input pixel xmin + x for output pixel xx.
fn compute_weights(
    insize: usize,
    outsize: usize,
    support: f32,
) -> (Vec<(usize, usize)>, Vec<f32>, usize) {
    let scale = insize as f32 / outsize as f32;
    let mut filterscale = scale;
    if filterscale < 1.0 {
        filterscale = 1.0;
    }
    let support = support * filterscale;
    let ksize = (support.ceil() as usize) * 2 + 1;

    let mut bounds: Vec<(usize, usize)> = Vec::with_capacity(outsize);
    let mut weights = vec![0.0f32; outsize * ksize];
    for xx in 0..outsize {
        let center = (xx as f32 + 0.5) * scale;
        let ss = 1.0 / filterscale;
        // the same truncate-then-clamp the C++ does (as-cast rounds toward zero there too)
        let mut xmin = (center - support + 0.5) as isize;
        if xmin < 0 {
            xmin = 0;
        }
        let mut xmax = (center + support + 0.5) as isize;
        if xmax > insize as isize {
            xmax = insize as isize;
        }
        xmax -= xmin;

        let base = xx * ksize;
        let mut sum = 0.0f32;
        for x in 0..xmax {
            // distance from the input pixel centre to the output pixel centre, in input space
            let wgt = resample_filter((x as f32 + xmin as f32 - center + 0.5) * ss);
            weights[base + x as usize] = wgt;
            sum += wgt;
        }
        // normalize to sum 1.0 so brightness is preserved (the C++ divides only when the sum is nonzero)
        if sum != 0.0 {
            for x in 0..xmax {
                weights[base + x as usize] /= sum;
            }
        }
        bounds.push((xmin as usize, xmax as usize));
    }
    (bounds, weights, ksize)
}

/// resample_horizontal from resize_pillow: the x pass, kept in f32.
fn resample_horizontal(
    src: &[f32],
    in_nx: usize,
    in_ny: usize,
    out_nx: usize,
    bounds: &[(usize, usize)],
    weights: &[f32],
    ksize: usize,
) -> Vec<f32> {
    let mut out = vec![0.0f32; out_nx * in_ny * 3];
    for yy in 0..in_ny {
        let src_row = &src[yy * in_nx * 3..(yy + 1) * in_nx * 3];
        let dst_row = &mut out[yy * out_nx * 3..(yy + 1) * out_nx * 3];
        for xx in 0..out_nx {
            let (xmin, xcnt) = bounds[xx];
            let k = &weights[xx * ksize..xx * ksize + xcnt];
            let (mut s0, mut s1, mut s2) = (0.0f32, 0.0f32, 0.0f32);
            for x in 0..xcnt {
                let p = xmin * 3 + x * 3;
                s0 += src_row[p] * k[x];
                s1 += src_row[p + 1] * k[x];
                s2 += src_row[p + 2] * k[x];
            }
            dst_row[xx * 3] = s0;
            dst_row[xx * 3 + 1] = s1;
            dst_row[xx * 3 + 2] = s2;
        }
    }
    out
}

/// resample_vertical from resize_pillow: the y pass, accumulating whole rows at a time.
fn resample_vertical(
    src: &[f32],
    in_nx: usize,
    out_ny: usize,
    bounds: &[(usize, usize)],
    weights: &[f32],
    ksize: usize,
) -> Vec<f32> {
    let row = in_nx * 3;
    let mut out = vec![0.0f32; row * out_ny];
    for yy in 0..out_ny {
        let (ymin, ycnt) = bounds[yy];
        let k = &weights[yy * ksize..yy * ksize + ycnt];
        let dst_row = &mut out[yy * row..(yy + 1) * row];
        for y in 0..ycnt {
            let src_row = &src[(ymin + y) * row..(ymin + y + 1) * row];
            let w = k[y];
            for i in 0..row {
                dst_row[i] += src_row[i] * w;
            }
        }
    }
    out
}

//
// crc / adler
//

/// The crc32 (the png chunk polynomial, as in zlib) table.
fn crc32_table() -> [u32; 256] {
    let mut t = [0u32; 256];
    let mut i = 0usize;
    while i < 256 {
        let mut c = i as u32;
        let mut j = 0;
        while j < 8 {
            c = if c & 1 != 0 { 0xEDB8_8320 ^ (c >> 1) } else { c >> 1 };
            j += 1;
        }
        t[i] = c;
        i += 1;
    }
    t
}

fn crc32(data: &[u8]) -> u32 {
    static TABLE: std::sync::LazyLock<[u32; 256]> = std::sync::LazyLock::new(crc32_table);
    let mut c = 0xFFFF_FFFFu32;
    for &b in data {
        c = TABLE[((c ^ b as u32) & 0xFF) as usize] ^ (c >> 8);
    }
    c ^ 0xFFFF_FFFF
}

fn adler32(data: &[u8]) -> u32 {
    let (mut a, mut b) = (1u32, 0u32);
    for &v in data {
        a = (a + v as u32) % 65521;
        b = (b + a) % 65521;
    }
    (b << 16) | a
}

//
// huffman (canonical: png's deflate and jpeg both assign their codes canonically, so one construction works)
//

struct Huff {
    counts: [u16; 17],
    symbols: Vec<u16>,
}

/// The puff construction from code lengths alone. An over-subscribed code is an error; an incomplete one is kept
/// and simply cannot match when used (a legal empty dist tree in deflate depends on that).
fn huff_build(lengths: &[u8]) -> Result<Huff, String> {
    let mut counts = [0u16; 17];
    for &l in lengths {
        if l > 16 {
            return Err("huffman code longer than 16 bits".to_string());
        }
        counts[l as usize] += 1;
    }
    counts[0] = 0;
    let mut left = 1i32;
    for len in 1..=16 {
        left <<= 1;
        left -= counts[len] as i32;
        if left < 0 {
            return Err("huffman code is over-subscribed".to_string());
        }
    }
    let mut offs = [0u16; 17];
    for len in 1..16 {
        offs[len + 1] = offs[len] + counts[len];
    }
    let mut symbols = vec![0u16; lengths.len()];
    for (sym, &l) in lengths.iter().enumerate() {
        if l != 0 {
            symbols[offs[l as usize] as usize] = sym as u16;
            offs[l as usize] += 1;
        }
    }
    Ok(Huff { counts, symbols })
}

/// Reads one canonical huffman code, one bit at a time (the puff loop). Ok(None) means the bits read are longer
/// than any code in the table.
fn huff_decode_bitwise<E>(h: &Huff, bit: &mut impl FnMut() -> Result<u32, E>) -> Result<Option<u16>, E> {
    let (mut code, mut first, mut index) = (0i32, 0i32, 0usize);
    for len in 1..=16 {
        code += bit()? as i32;
        if code - first < h.counts[len] as i32 {
            return Ok(Some(h.symbols[index + (code - first) as usize]));
        }
        index += h.counts[len] as usize;
        first = (first + h.counts[len] as i32) << 1;
        code <<= 1;
    }
    Ok(None)
}

//
// zlib / deflate for png's idat
//

/// A bit reader over a deflate stream: LSB-first, the deflate order.
struct Infl<'a> {
    src: &'a [u8],
    pos: usize,
    bitbuf: u32,
    bitcnt: u32,
}

impl<'a> Infl<'a> {
    fn get_bits(&mut self, n: u32) -> Result<u32, String> {
        if n == 0 {
            return Ok(0);
        }
        while self.bitcnt < n {
            if self.pos >= self.src.len() {
                return Err("png: the deflate stream ended before the bits it promised".to_string());
            }
            let b = self.src[self.pos];
            self.pos += 1;
            self.bitbuf |= (b as u32) << self.bitcnt;
            self.bitcnt += 8;
        }
        let v = self.bitbuf & (((1u64 << n) - 1) as u32);
        self.bitbuf >>= n;
        self.bitcnt -= n;
        Ok(v)
    }

    /// Drops the leftover bits so the next byte starts on a stream boundary (the stored-block align).
    fn align(&mut self) {
        let drop = self.bitcnt % 8;
        self.bitbuf >>= drop;
        self.bitcnt -= drop;
    }
}

/// The length bases of codes 257..285, straight from the deflate spec. The gap between two bases is the earlier
/// code's extra-bit span, and that span doubles every time the extra bits do: the 3-bit codes run 35, 43, 51, 59
/// and the 4-bit ones then start at 67, 83, 99, 115. Reading the table as if the old gap kept going (code 278 at 59
/// instead of 83) shortens every long match, and the match after it then reads as reaching before the output.
const LEN_BASE: [u32; 29] =
    [3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258];
const LEN_EXTRA: [u32; 29] = [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0];
const DIST_BASE: [u32; 30] = [
    1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537, 2049, 3073, 4097, 6145,
    8193, 12289, 16385, 24577,
];
const DIST_EXTRA: [u32; 30] =
    [0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13];
const CLEN_ORDER: [usize; 19] = [16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15];

/// One block's literals and matches. want caps the output: rows that do not fit are a corrupt stream, not a
/// huge upload.
fn inflate_codes(r: &mut Infl, out: &mut Vec<u8>, lit: &Huff, dist: &Huff, want: usize) -> Result<(), String> {
    let too_long = || "png: the deflate output is longer than the image rows need".to_string();
    loop {
        let sym = huff_decode_bitwise(lit, &mut || r.get_bits(1))?
            .ok_or_else(|| "png: a literal code outside the deflate table".to_string())?;
        if sym < 256 {
            if out.len() >= want {
                return Err(too_long());
            }
            out.push(sym as u8);
        } else if sym == 256 {
            return Ok(());
        } else if sym <= 285 {
            let li = (sym - 257) as usize;
            let len = LEN_BASE[li] + r.get_bits(LEN_EXTRA[li])?;
            let dsym = huff_decode_bitwise(dist, &mut || r.get_bits(1))?
                .ok_or_else(|| "png: a distance code outside the deflate table".to_string())?;
            if dsym >= 30 {
                return Err(format!("png: reserved distance code {dsym} in the deflate stream"));
            }
            let d = DIST_BASE[dsym as usize] + r.get_bits(DIST_EXTRA[dsym as usize])?;
            if d as usize > out.len() {
                return Err("png: the deflate match reaches before the start of the output".to_string());
            }
            if out.len() + len as usize > want {
                return Err(too_long());
            }
            let start = out.len() - d as usize;
            for i in 0..len as usize {
                let b = out[start + i];
                out.push(b);
            }
        } else {
            return Err(format!("png: reserved length code {sym} in the deflate stream"));
        }
    }
}

/// Unzips a raw zlib stream: deflate (CM 8, 32K window) plus the adler32, no preset dictionary.
fn inflate(src: &[u8], want: usize) -> Result<Vec<u8>, String> {
    if src.len() < 2 {
        return Err("png: the idat stream is too short for a zlib header".to_string());
    }
    let (cmf, flg) = (src[0], src[1]);
    if cmf & 0x0F != 8 {
        return Err(format!("png: zlib compression method {} is not deflate", cmf & 0x0F));
    }
    if cmf >> 4 > 7 {
        return Err(format!("png: zlib window size {} exceeds the 32K deflate window", cmf >> 4));
    }
    if flg & 0x20 != 0 {
        return Err("png: a zlib preset dictionary is not supported".to_string());
    }
    if !((cmf as u32) << 8 | flg as u32).is_multiple_of(31) {
        return Err("png: the zlib header check bits are wrong".to_string());
    }
    let mut r = Infl { src, pos: 2, bitbuf: 0, bitcnt: 0 };
    let mut out: Vec<u8> = Vec::with_capacity(want.min(1 << 24));
    loop {
        let last = r.get_bits(1)?;
        let typ = r.get_bits(2)?;
        match typ {
            0 => {
                r.align();
                let len = r.get_bits(16)? as usize;
                let nlen = r.get_bits(16)? as usize;
                if (len ^ 0xFFFF) != nlen {
                    return Err("png: the stored deflate block length and its complement disagree".to_string());
                }
                if out.len() + len > want {
                    return Err("png: the deflate output is longer than the image rows need".to_string());
                }
                for _ in 0..len {
                    let b = r.get_bits(8)? as u8;
                    out.push(b);
                }
            }
            1 => {
                // the fixed tables of the deflate spec
                let mut lens = [0u8; 288];
                for (i, l) in lens.iter_mut().enumerate() {
                    *l = if i < 144 {
                        8
                    } else if i < 256 {
                        9
                    } else if i < 280 {
                        7
                    } else {
                        8
                    };
                }
                let lit = huff_build(&lens)?;
                let dist = huff_build(&[5u8; 30])?;
                inflate_codes(&mut r, &mut out, &lit, &dist, want)?;
            }
            2 => {
                let hlit = (r.get_bits(5)? + 257) as usize;
                let hdist = (r.get_bits(5)? + 1) as usize;
                let hclen = (r.get_bits(4)? + 4) as usize;
                let mut clen_len = [0u8; 19];
                for i in 0..hclen {
                    clen_len[CLEN_ORDER[i]] = r.get_bits(3)? as u8;
                }
                let clen = huff_build(&clen_len)?;
                let mut lengths: Vec<u8> = Vec::with_capacity(hlit + hdist);
                while lengths.len() < hlit + hdist {
                    let s = huff_decode_bitwise(&clen, &mut || r.get_bits(1))?
                        .ok_or_else(|| "png: a code-length code outside its table".to_string())?;
                    match s {
                        0..=15 => lengths.push(s as u8),
                        16 => {
                            if lengths.is_empty() {
                                return Err("png: a code-length repeat with no previous length".to_string());
                            }
                            let prev = lengths[lengths.len() - 1];
                            for _ in 0..3 + r.get_bits(2)? {
                                lengths.push(prev);
                            }
                        }
                        17 => {
                            lengths.extend(std::iter::repeat_n(0, 3 + r.get_bits(3)? as usize));
                        }
                        18 => {
                            lengths.extend(std::iter::repeat_n(0, 11 + r.get_bits(7)? as usize));
                        }
                        _ => return Err(format!("png: reserved code-length symbol {s}")),
                    }
                }
                let lit = huff_build(&lengths[..hlit])?;
                let dist = huff_build(&lengths[hlit..])?;
                inflate_codes(&mut r, &mut out, &lit, &dist, want)?;
            }
            _ => return Err("png: reserved deflate block type 3".to_string()),
        }
        if last == 1 {
            break;
        }
    }
    // the adler32 sits at the stream end, msb first. the last deflate block can end mid-byte, and zlib
    // zero-pads it to a byte boundary before writing the trailer: drop the leftover padding bits (get_bits
    // would mix them into the first trailer byte) and read the four bytes straight from the stream.
    r.bitbuf = 0;
    r.bitcnt = 0;
    if r.pos + 4 > r.src.len() {
        return Err("png: the idat stream ends before the adler32 trailer".to_string());
    }
    let want_adler = u32::from_be_bytes([r.src[r.pos], r.src[r.pos + 1], r.src[r.pos + 2], r.src[r.pos + 3]]);
    if out.len() != want {
        return Err(format!("png: the deflate output is {} bytes, the image rows need {want}", out.len()));
    }
    let got = adler32(&out);
    if got != want_adler {
        return Err(format!("png: adler32 mismatch (stream says {want_adler:08x}, the data gives {got:08x})"));
    }
    Ok(out)
}

/// The Paeth predictor from the png spec: the neighbour closest to left + up - upleft.
fn paeth(a: u8, b: u8, c: u8) -> u8 {
    let (a, b, c) = (a as i32, b as i32, c as i32);
    let p = a + b - c;
    let (pa, pb, pc) = ((p - a).abs(), (p - b).abs(), (p - c).abs());
    (if pa <= pb && pa <= pc {
        a
    } else if pb <= pc {
        b
    } else {
        c
    }) as u8
}

/// Decodes a png that is not interlaced: every colour type and bit depth (of 16 bits the high byte is kept).
/// Transparent pixels are laid on white.
fn png_decode(b: &[u8]) -> Result<Pixmap, String> {
    let mut pos = 8usize;
    let mut ihdr: Option<(u32, u32, u8, u8, u8, u8, u8)> = None;
    let mut plte: Vec<u8> = Vec::new();
    let mut idat: Vec<u8> = Vec::new();
    let mut trns: Vec<u8> = Vec::new();
    let mut saw_iend = false;
    while pos + 12 <= b.len() {
        let len = u32::from_be_bytes([b[pos], b[pos + 1], b[pos + 2], b[pos + 3]]) as usize;
        if len > 0x7FFF_FFFF {
            return Err(format!("png: the chunk at byte {pos} declares an impossible length {len}"));
        }
        if pos + 12 + len > b.len() {
            return Err("png: the file ends in the middle of a chunk".to_string());
        }
        let ty = [b[pos + 4], b[pos + 5], b[pos + 6], b[pos + 7]];
        let data = &b[pos + 8..pos + 8 + len];
        let want = u32::from_be_bytes([b[pos + 8 + len], b[pos + 9 + len], b[pos + 10 + len], b[pos + 11 + len]]);
        if crc32(&b[pos + 4..pos + 8 + len]) != want {
            let name = String::from_utf8_lossy(&ty).into_owned();
            return Err(format!("png: crc mismatch in the {name} chunk"));
        }
        pos += 12 + len;
        match &ty {
            b"IHDR" => {
                if ihdr.is_some() {
                    return Err("png: a second IHDR chunk".to_string());
                }
                if len != 13 {
                    return Err(format!("png: IHDR has {len} bytes, the spec says 13"));
                }
                let w = u32::from_be_bytes([data[0], data[1], data[2], data[3]]);
                let h = u32::from_be_bytes([data[4], data[5], data[6], data[7]]);
                ihdr = Some((w, h, data[8], data[9], data[10], data[11], data[12]));
            }
            b"PLTE" => {
                if !plte.is_empty() {
                    return Err("png: a second PLTE chunk".to_string());
                }
                plte = data.to_vec();
            }
            b"IDAT" => {
                if idat.len() + data.len() > (1 << 29) {
                    return Err("png: the idat stream is too large".to_string());
                }
                idat.extend_from_slice(data); // the spec allows idat split over any number of chunks
            }
            b"tRNS" => trns = data.to_vec(),
            b"IEND" => {
                saw_iend = true;
                break;
            }
            _ => {} // ancillary chunks (tEXt, gAMA, ...) carry nothing this decoder needs
        }
    }
    let Some((w, h, depth, ctype, comp_method, filter_method, interlace)) = ihdr else {
        return Err("png: no IHDR chunk before the data".to_string());
    };
    if !saw_iend {
        return Err("png: the file ends without an IEND chunk".to_string());
    }
    if w == 0 || h == 0 {
        return Err(format!("png: zero-sized image {w}x{h}"));
    }
    if (w as u64) * (h as u64) > MAX_PIXELS {
        return Err(format!("png: {} pixels is above the {MAX_PIXELS} pixel cap", w as u64 * h as u64));
    }
    if interlace != 0 {
        return Err("png: interlaced (adam7) images are not supported".to_string());
    }
    if comp_method != 0 {
        return Err(format!("png: compression method {comp_method} is not the deflate method the spec defines"));
    }
    if filter_method != 0 {
        return Err(format!("png: filter method {filter_method} is not the adaptive-filter method"));
    }
    let channels = match (ctype, depth) {
        (0, 1 | 2 | 4 | 8 | 16) | (3, 1 | 2 | 4 | 8) => 1,
        (2, 8 | 16) => 3,
        (4, 8 | 16) => 2,
        (6, 8 | 16) => 4,
        _ => return Err(format!("png: colour type {ctype} with {depth} bits is not one the spec defines")),
    };
    if ctype == 3 {
        if plte.is_empty() {
            return Err("png: a palette image without a PLTE chunk".to_string());
        }
        if !plte.len().is_multiple_of(3) {
            return Err(format!("png: PLTE has {} bytes, not a whole number of rgb triples", plte.len()));
        }
    }
    if idat.is_empty() {
        return Err("png: the image has no IDAT data".to_string());
    }

    let bps = depth.div_ceil(8) as usize;
    let bpp = channels * bps;
    let (w, h) = (w as usize, h as usize);
    let rowlen = (w * channels * depth as usize).div_ceil(8);
    let want = h * (rowlen + 1);
    let raw = inflate(&idat, want)?;

    // unfilter the scanlines: filter byte then row bytes, every row against the one above it
    let mut px = vec![0u8; h * rowlen];
    for y in 0..h {
        let ftype = raw[y * (rowlen + 1)];
        if ftype > 4 {
            return Err(format!("png: unknown scanline filter type {ftype}"));
        }
        let (prev_area, cur) = px.split_at_mut(y * rowlen);
        let up: Option<&[u8]> = if y > 0 { Some(&prev_area[(y - 1) * rowlen..y * rowlen]) } else { None };
        let src = &raw[y * (rowlen + 1) + 1..(y + 1) * (rowlen + 1)];
        for i in 0..rowlen {
            let left = if i >= bpp { cur[i - bpp] } else { 0 };
            let upb = up.map_or(0, |u| u[i]);
            let upleft = up.map_or(0, |u| if i >= bpp { u[i - bpp] } else { 0 });
            cur[i] = match ftype {
                0 => src[i],
                1 => src[i].wrapping_add(left),
                2 => src[i].wrapping_add(upb),
                3 => src[i].wrapping_add(((left as u16 + upb as u16) / 2) as u8),
                _ => src[i].wrapping_add(paeth(left, upb, upleft)),
            };
        }
    }

    // to rgb (16-bit samples are big endian)
    let mut rgb = vec![0u8; w * h * 3];
    // sample c of pixel x in row y, whole; and the byte it is shown as
    let sample = |x: usize, y: usize, c: usize| -> usize {
        let r = &px[y * rowlen..];
        let i = x * channels + c;
        match depth {
            16 => (r[i * 2] as usize) << 8 | r[i * 2 + 1] as usize,
            8 => r[i] as usize,
            d => (r[i * d as usize / 8] >> (8 - d as usize - i * d as usize % 8)) as usize & ((1 << d) - 1),
        }
    };
    let byte = |v: usize| match depth {
        16 => (v >> 8) as u8,
        8 => v as u8,
        d => (v * 255 / ((1 << d) - 1)) as u8,
    };
    // the one colour of a gray or rgb image that is transparent
    let key: Vec<usize> = trns.chunks_exact(2).map(|c| (c[0] as usize) << 8 | c[1] as usize).collect();
    for (i, out) in rgb.chunks_exact_mut(3).enumerate() {
        let v = |c: usize| sample(i % w, i / w, c);
        let alpha = match ctype {
            3 => {
                let idx = v(0);
                if idx * 3 + 2 >= plte.len() {
                    return Err(format!("png: palette index {idx} is outside the {} entry palette", plte.len() / 3));
                }
                out.copy_from_slice(&plte[idx * 3..idx * 3 + 3]);
                trns.get(idx).copied().unwrap_or(255)
            }
            0 | 4 => {
                out.fill(byte(v(0)));
                if ctype == 4 { byte(v(1)) } else if key.len() == 1 && v(0) == key[0] { 0 } else { 255 }
            }
            _ => {
                (0..3).for_each(|c| out[c] = byte(v(c)));
                let clear = ctype == 2 && key.len() == 3 && (0..3).all(|c| v(c) == key[c]);
                if ctype == 6 { byte(v(3)) } else if clear { 0 } else { 255 }
            }
        };
        if alpha != 255 {
            let a = alpha as u32;
            out.iter_mut().for_each(|o| *o = ((*o as u32 * a + 255 * (255 - a) + 127) / 255) as u8);
        }
    }
    Ok(Pixmap { w, h, rgb })
}

//
// jpeg
//

/// The zigzag order: scan position k sits at natural position ZIGZAG[k] in the 8x8 block.
const ZIGZAG: [usize; 64] = [
    0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5, 12, 19, 26, 33, 40, 48, 41, 34, 27, 20, 13, 6, 7, 14, 21,
    28, 35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51, 58, 59, 52, 45, 38, 31, 39, 46, 53, 60, 61, 54,
    47, 55, 62, 63,
];

/// The direct 1d idct constants: round(2^16 * 0.5 * c(u) * cos((2i + 1) u pi / 16)) for u, i in 0..8, with the
/// 1/sqrt(2) scaling folded into the DC row. Two passes give the same integer idct for every input.
const IDCT_T: [[i32; 8]; 8] = [
    [23170, 23170, 23170, 23170, 23170, 23170, 23170, 23170],
    [32138, 27246, 18205, 6393, -6393, -18205, -27246, -32138],
    [30274, 12540, -12540, -30274, -30274, -12540, 12540, 30274],
    [27246, -6393, -32138, -18205, 18205, 32138, 6393, -27246],
    [23170, -23170, -23170, 23170, 23170, -23170, -23170, 23170],
    [18205, -32138, 6393, 27246, -27246, -6393, 32138, -18205],
    [12540, -30274, 30274, -12540, -12540, 30274, -30274, 12540],
    [6393, -18205, 27246, -32138, 32138, -27246, 18205, -6393],
];

/// Why an entropy read stopped: the segment ended, a non-restart marker ended the scan, or the bits were not
/// decodable at all.
enum JStop {
    End,
    Marker(u8),
    Bad(String),
}

/// The entropy bit reader: msb-first bytes, 0xFF stuffed to 0x00, any other FF pair ends the segment.
struct JRead<'a> {
    b: &'a [u8],
    pos: usize,
    bitbuf: u32,
    bitcnt: u32,
}

impl<'a> JRead<'a> {
    fn pull(&mut self) -> Result<(), JStop> {
        loop {
            if self.pos >= self.b.len() {
                return Err(JStop::End);
            }
            let byte = self.b[self.pos];
            if byte == 0xFF {
                if self.pos + 1 >= self.b.len() {
                    self.pos = self.b.len();
                    return Err(JStop::End);
                }
                let next = self.b[self.pos + 1];
                if next == 0x00 {
                    // an entropy 0xFF byte is sent as FF 00: the stuffed zero is not a marker, but the FF
                    // itself is real data and must enter the bit buffer
                    self.pos += 2;
                    self.bitbuf = (self.bitbuf << 8) | 0xFF;
                    self.bitcnt += 8;
                    return Ok(());
                }
                if next == 0xFF {
                    self.pos += 1; // a fill byte
                    continue;
                }
                self.pos += 2;
                return Err(JStop::Marker(next));
            }
            self.pos += 1;
            self.bitbuf = (self.bitbuf << 8) | byte as u32;
            self.bitcnt += 8;
            return Ok(());
        }
    }

    fn get_bit(&mut self) -> Result<u32, JStop> {
        if self.bitcnt == 0 {
            self.pull()?;
        }
        self.bitcnt -= 1;
        Ok((self.bitbuf >> self.bitcnt) & 1)
    }

    fn get_bits(&mut self, n: u32) -> Result<u32, JStop> {
        let mut v = 0u32;
        for _ in 0..n {
            v = (v << 1) | self.get_bit()?;
        }
        Ok(v)
    }

    fn decode_huff(&mut self, h: &Huff) -> Result<u8, JStop> {
        match huff_decode_bitwise(h, &mut || self.get_bit()) {
            Ok(Some(s)) => Ok(s as u8),
            Ok(None) => Err(JStop::Bad("jpeg: an undecodable huffman code in the entropy stream".to_string())),
            Err(e) => Err(e),
        }
    }
}

/// figure F.12 of the jpeg spec: sign-extend a received bit string of the given size.
fn huff_extend(x: u32, s: u32) -> i32 {
    if s == 0 {
        0
    } else if x < 1 << (s - 1) {
        x as i32 - (1i32 << s) + 1
    } else {
        x as i32
    }
}

/// One component of a frame: sampling factors, table index and the decoded samples. The planes are padded up to
/// the mcu grid so every mcu has a home for its blocks.
struct JComp {
    id: u8,
    hs: usize,
    vs: usize,
    tq: usize,
    pw: usize,
    ph: usize,
    plane: Vec<i16>,
    /// progressive frames accumulate coefficients here (natural order, pre-dequantisation, one block per 8x8)
    coefs: Vec<i32>,
}

struct JFrame {
    w: usize,
    h: usize,
    comps: Vec<JComp>,
    hmax: usize,
    vmax: usize,
    progressive: bool,
}

/// The decoder state across markers: tables and the frame.
struct Jpeg {
    qt: [Option<[u16; 64]>; 4],
    dc: [Option<Huff>; 4],
    ac: [Option<Huff>; 4],
    frame: Option<JFrame>,
}

/// A block stopped mid-decode: restart the block, the scan ended, or the bits were bad.
enum BlockStop {
    Restart,
    Marker(u8),
    Bad(String),
}

/// Maps an entropy-stop into a block-stop.
fn block_stop(e: JStop) -> BlockStop {
    match e {
        JStop::End => BlockStop::Bad("jpeg: the entropy-coded data ended in the middle of a scan".to_string()),
        JStop::Marker(0xD0..=0xD7) => BlockStop::Restart,
        JStop::Marker(m) => BlockStop::Marker(m),
        JStop::Bad(s) => BlockStop::Bad(s),
    }
}

/// Decodes one block of the current scan from the entropy stream into a fresh 64-coefficient array (natural
/// order, not dequantised). Mirrors libjpeg's decode_mcu_{dc,ac}_{first,refine}: a baseline or first-pass block
/// takes the leading bits of each coefficient plus eob runs; a refinement scan adds one new or correction bit per
/// coefficient. src carries the previous scans' values for a refinement (zero elsewhere); the caller writes the
/// result back, so a restart can simply throw the partial block away and re-read it.
fn decode_block(
    rd: &mut JRead,
    dc_h: &Huff,
    ac_h: Option<&Huff>,
    prog: bool,
    ss: usize,
    se: usize,
    ah: usize,
    al: usize,
    src: &[i32],
    pred: &mut i32,
    eobrun: &mut usize,
) -> Result<[i32; 64], BlockStop> {
    let mut coefs = [0i32; 64];
    if prog && src.len() >= 64 {
        coefs.copy_from_slice(&src[..64]);
    }
    let bad = |m: &str| BlockStop::Bad(m.to_string());

    if ss == 0 {
        if ah == 0 {
            // figure F.2.2.1: the dc difference, the running prediction, then the successive-approximation shift
            let s = rd.decode_huff(dc_h).map_err(block_stop)? as u32;
            let diff = if s != 0 { huff_extend(rd.get_bits(s).map_err(block_stop)?, s) } else { 0 };
            // a real dc value fits in 12 bits; clamping the running predictor keeps a hostile stream from
            // overflowing the shift below
            *pred = (*pred + diff).clamp(-(1 << 17), 1 << 17);
            coefs[0] = *pred << al;
        } else {
            // a refinement adds one bit at position al of the two's-complement dc value
            if rd.get_bit().map_err(block_stop)? == 1 {
                coefs[0] |= 1 << al;
            }
        }
    }

    if se > 0 {
        let ac_h = match ac_h {
            Some(h) => h,
            None => return Err(bad("jpeg: an ac scan without an ac table")),
        };
        if ah == 0 && *eobrun > 0 {
            // a run of whole blocks of zeroes: this block contributes none and costs no bits
            *eobrun -= 1;
        } else if ah == 0 {
            // ac first: run length and magnitude size, then the magnitude bits
            let mut k = if ss == 0 { 1 } else { ss };
            while k <= se {
                let sym = rd.decode_huff(ac_h).map_err(block_stop)? as usize;
                let (r, s) = (sym >> 4, sym & 0x0F);
                if s != 0 {
                    k += r;
                    if k > se {
                        return Err(bad("jpeg: a coefficient run reaches past the end of the scan band"));
                    }
                    let v = huff_extend(rd.get_bits(s as u32).map_err(block_stop)?, s as u32) << al;
                    coefs[ZIGZAG[k]] = v;
                    k += 1;
                } else if r == 15 {
                    k += 16; // a run of 16 zeroes
                } else {
                    // an end of block: this block plus the next 2^r + extra - 1 blocks carry no more coefficients
                    *eobrun = (1usize << r) + rd.get_bits(r as u32).map_err(block_stop)? as usize - 1;
                    break;
                }
            }
        } else {
            // ac refine, mirroring decode_mcu_AC_refine: one new or correction bit per coefficient
            let p1 = 1i32 << al;
            let m1 = -(1i32 << al);
            let mut k = ss;
            if *eobrun == 0 {
                while k <= se {
                    let sym = rd.decode_huff(ac_h).map_err(block_stop)? as usize;
                    let (mut r, s) = (sym >> 4, sym & 0x0F);
                    let mut new = 0i32;
                    if s != 0 {
                        // a newly nonzero coefficient takes exactly one magnitude bit (its sign)
                        new = if rd.get_bit().map_err(block_stop)? == 1 { p1 } else { m1 };
                    } else if r != 15 {
                        *eobrun = (1usize << r) + rd.get_bits(r as u32).map_err(block_stop)? as usize;
                        break; // the rest of the block is handled by the eob logic below
                    } // else r == 15 and s == 0: a ZRL, a run of 16 positions with no new value
                    // advance over already-nonzero coefficients (reading their correction bits) and over
                    // still-zero ones until the run target
                    loop {
                        let c = &mut coefs[ZIGZAG[k]];
                        if *c != 0 {
                            if rd.get_bit().map_err(block_stop)? == 1 && *c & p1 == 0 {
                                *c += if *c >= 0 { p1 } else { m1 };
                            }
                        } else {
                            if r == 0 {
                                break;
                            }
                            r -= 1;
                        }
                        k += 1;
                        if k > se {
                            break;
                        }
                    }
                    if new != 0 && k <= se {
                        coefs[ZIGZAG[k]] = new;
                    }
                    // the for-loop step of decode_mcu_AC_refine: the target position is now consumed
                    k += 1;
                }
            }
            if *eobrun > 0 {
                // the block sits inside (or ends) an eob run: coefficients already nonzero still take a
                // correction bit, then one run entry is spent
                while k <= se {
                    let c = &mut coefs[ZIGZAG[k]];
                    if *c != 0 && rd.get_bit().map_err(block_stop)? == 1 && *c & p1 == 0 {
                        *c += if *c >= 0 { p1 } else { m1 };
                    }
                    k += 1;
                }
                *eobrun -= 1;
            }
        }
    }
    Ok(coefs)
}

/// Finds the first marker after the entropy data of a completed scan (fill and stuffed bytes in between are
/// noise). None means the stream simply ended; rd.pos lands past the marker either way.
fn end_of_scan(rd: &mut JRead) -> Option<u8> {
    let b = rd.b;
    let mut pos = rd.pos;
    while pos + 1 < b.len() {
        if b[pos] == 0xFF {
            let next = b[pos + 1];
            if next == 0x00 {
                pos += 2;
                continue;
            }
            if next == 0xFF {
                pos += 1;
                continue;
            }
            rd.pos = pos + 2;
            return Some(next);
        }
        pos += 1;
    }
    rd.pos = b.len();
    None
}

/// One 8x8 block: the direct idct by rows then columns with the integer constants, deterministic for every input.
/// The +-1 the fixed-point scaling introduces stays far inside the clamp to 0..255.
fn idct_block(c: &[i32; 64]) -> [i16; 64] {
    let mut t = [[0i32; 8]; 8];
    for i in 0..8 {
        t[i] = idct1d([
            c[i * 8],
            c[i * 8 + 1],
            c[i * 8 + 2],
            c[i * 8 + 3],
            c[i * 8 + 4],
            c[i * 8 + 5],
            c[i * 8 + 6],
            c[i * 8 + 7],
        ]);
    }
    let mut out = [0i16; 64];
    for j in 0..8 {
        let col = idct1d([t[0][j], t[1][j], t[2][j], t[3][j], t[4][j], t[5][j], t[6][j], t[7][j]]);
        for i in 0..8 {
            out[i * 8 + j] = col[i] as i16; // idct1d already clamps to the i16 range
        }
    }
    out
}

/// The 1d pass: x[i] = (sum_u T[u][i] * c[u] + 2^15) >> 16, clamped so the column pass cannot overflow i32.
fn idct1d(c: [i32; 8]) -> [i32; 8] {
    let mut out = [0i32; 8];
    for i in 0..8 {
        let mut acc = 0i64;
        for u in 0..8 {
            acc += IDCT_T[u][i] as i64 * c[u] as i64;
        }
        out[i] = ((acc + 32768) >> 16).clamp(-32768, 32767) as i32;
    }
    out
}

/// Turns the decoded planes into rgb: components at lower factors are interpolated, as libjpeg does, and the JFSS ycbcr -> rgb
/// conversion (R = Y + 1.402 (Cr-128), G = Y - 0.344136 (Cb-128) - 0.714136 (Cr-128), B = Y + 1.772 (Cb-128))
/// with those coefficients as 2^16 fixed point (91882, 22554, 46802, 116130: the rounded forms libjpeg uses),
/// then clamped to 0..255.
fn jpeg_to_rgb(frame: &JFrame) -> Vec<u8> {
    let (w, h) = (frame.w, frame.h);
    let mut rgb = vec![0u8; w * h * 3];
    // where a pixel's centre falls between a component's samples, in 256ths: the first sample, the next, the next's part
    let between = |i: usize, f: usize, most: usize, size: usize| -> (usize, usize, i32) {
        let n = (size * f).div_ceil(most);
        let p = ((2 * i as i64 + 1) * (f as i64) * 128 / most as i64 - 128).clamp(0, (n as i64 - 1) * 256);
        let a = (p >> 8) as usize;
        (a, (a + 1).min(n - 1), (p & 255) as i32)
    };
    let cols: Vec<Vec<_>> = frame.comps.iter().map(|c| (0..w).map(|x| between(x, c.hs, frame.hmax, w)).collect()).collect();
    let sample = |k: usize, x: usize, y: usize| -> i32 {
        let c = &frame.comps[k];
        let at = |x: usize, y: usize| (c.plane[y * c.pw + x] as i32).clamp(0, 255);
        if c.hs == frame.hmax && c.vs == frame.vmax {
            return at(x, y);
        }
        let ((x0, x1, fx), (y0, y1, fy)) = (cols[k][x], between(y, c.vs, frame.vmax, h));
        let row = |y: usize| at(x0, y) * (256 - fx) + at(x1, y) * fx;
        (row(y0) * (256 - fy) + row(y1) * fy + 32768) >> 16
    };
    if frame.comps.len() == 1 {
        for y in 0..h {
            for x in 0..w {
                let v = sample(0, x, y) as u8;
                let at = (y * w + x) * 3;
                rgb[at] = v;
                rgb[at + 1] = v;
                rgb[at + 2] = v;
            }
        }
        return rgb;
    }
    for y in 0..h {
        for x in 0..w {
            let yy = sample(0, x, y);
            let b = sample(1, x, y) - 128;
            let r = sample(2, x, y) - 128;
            let rr = yy + ((91882 * r + 32768) >> 16);
            let gg = yy - ((22554 * b + 46802 * r + 32768) >> 16);
            let bb = yy + ((116130 * b + 32768) >> 16);
            let at = (y * w + x) * 3;
            rgb[at] = rr.clamp(0, 255) as u8;
            rgb[at + 1] = gg.clamp(0, 255) as u8;
            rgb[at + 2] = bb.clamp(0, 255) as u8;
        }
    }
    rgb
}

/// Reads a segment length and hands back its payload.
fn segment<'b>(b: &'b [u8], pos: &mut usize) -> Result<&'b [u8], String> {
    if *pos + 2 > b.len() {
        return Err("jpeg: the file ends before a segment length".to_string());
    }
    let len = u16::from_be_bytes([b[*pos], b[*pos + 1]]) as usize;
    if len < 2 || *pos + len > b.len() {
        return Err(format!("jpeg: a segment at byte {pos} declares length {len}, past the file end"));
    }
    *pos += 2;
    let data = &b[*pos..*pos + len - 2];
    *pos += len - 2;
    Ok(data)
}

impl Jpeg {
    fn parse_dht(&mut self, data: &[u8]) -> Result<(), String> {
        let mut at = 0usize;
        while at < data.len() {
            if at + 17 > data.len() {
                return Err("jpeg: a dht table header is cut short".to_string());
            }
            let class = data[at] >> 4;
            let id = (data[at] & 0x0F) as usize;
            if class > 1 || id > 3 {
                return Err(format!("jpeg: a dht table with class {class} id {id} (only DC/AC ids 0..3 exist)"));
            }
            let mut counts = [0u8; 17];
            let mut total = 0usize;
            for l in 1..=16 {
                counts[l] = data[at + l];
                total += data[at + l] as usize;
            }
            if at + 17 + total > data.len() {
                return Err("jpeg: a dht table is cut short".to_string());
            }
            // expand the bit counts into per-symbol code lengths: jpeg codes are canonical, so the lengths
            // alone define the table, and the symbol list has exactly total entries
            let mut lens: Vec<u8> = Vec::with_capacity(total);
            for l in 1..=16usize {
                for _ in 0..counts[l] {
                    lens.push(l as u8);
                }
            }
            let mut h = huff_build(&lens).map_err(|e| format!("jpeg: bad huffman table: {e}"))?;
            // huff_build hands back positions in the vals list; jpeg needs the actual run/size bytes, so
            // translate every position through vals (the dc table happens to be identity, the ac one is not)
            for s in h.symbols.iter_mut() {
                *s = data[at + 17 + *s as usize] as u16;
            }
            if class == 0 {
                self.dc[id] = Some(h);
            } else {
                self.ac[id] = Some(h);
            }
            at += 17 + total;
        }
        Ok(())
    }

    fn parse_dqt(&mut self, data: &[u8]) -> Result<(), String> {
        let mut at = 0usize;
        while at < data.len() {
            let pq = data[at] >> 4;
            let tq = (data[at] & 0x0F) as usize;
            if tq > 3 {
                return Err(format!("jpeg: a quant table id {tq} above 3"));
            }
            at += 1;
            let bytes = if pq == 0 {
                64
            } else if pq == 1 {
                128
            } else {
                return Err(format!("jpeg: quant table precision {pq} is not 8 or 16 bit"));
            };
            if at + bytes > data.len() {
                return Err("jpeg: a quant table is cut short".to_string());
            }
            let mut q = [0u16; 64];
            for v in q.iter_mut() {
                if pq == 0 {
                    *v = data[at] as u16;
                    at += 1;
                } else {
                    *v = u16::from_be_bytes([data[at], data[at + 1]]);
                    at += 2;
                }
                if *v == 0 {
                    return Err("jpeg: a quant table entry of zero".to_string());
                }
            }
            self.qt[tq] = Some(q); // the values arrive in zigzag order, so they are kept that way
        }
        Ok(())
    }

    fn parse_sof(&mut self, marker: u8, data: &[u8]) -> Result<(), String> {
        match marker {
            0xC0..=0xC2 => {}
            0xC3 | 0xC7 | 0xCB | 0xCF => {
                return Err("jpeg: lossless jpeg (SOF3/7/B/F) is not supported".to_string());
            }
            _ => {
                return Err(format!(
                    "jpeg: start-of-frame marker 0x{marker:02X} names arithmetic coding, which is not supported"
                ));
            }
        }
        if data.len() < 8 {
            return Err("jpeg: a sof segment is cut short".to_string());
        }
        if self.frame.is_some() {
            return Err("jpeg: more than one frame in the file".to_string());
        }
        if data[0] != 8 {
            return Err(format!("jpeg: sample precision {} bits is not supported (8 bit only)", data[0]));
        }
        let h = u16::from_be_bytes([data[1], data[2]]) as usize;
        let w = u16::from_be_bytes([data[3], data[4]]) as usize;
        if w == 0 || h == 0 {
            return Err(format!("jpeg: zero-sized frame {w}x{h}"));
        }
        if (w as u64) * (h as u64) > MAX_PIXELS {
            return Err(format!("jpeg: {} pixels is above the {MAX_PIXELS} pixel cap", w as u64 * h as u64));
        }
        let nc = data[5] as usize;
        if nc != 1 && nc != 3 {
            return Err(format!(
                "jpeg: {nc} colour components: only grayscale (1) and YCbCr (3) are read, not CMYK or others"
            ));
        }
        if data.len() < 6 + 3 * nc {
            return Err("jpeg: a sof segment is cut short inside its components".to_string());
        }
        let mut specs = Vec::new();
        let (mut hmax, mut vmax) = (1usize, 1usize);
        for c in 0..nc {
            let id = data[6 + 3 * c];
            let hs = (data[7 + 3 * c] >> 4) as usize;
            let vs = (data[7 + 3 * c] & 0x0F) as usize;
            let tq = data[8 + 3 * c] as usize;
            if hs == 0 || hs > 4 || vs == 0 || vs > 4 {
                return Err(format!("jpeg: sampling factors {hs}x{vs} are outside 1..4"));
            }
            hmax = hmax.max(hs);
            vmax = vmax.max(vs);
            specs.push((id, hs, vs, tq));
        }
        let mut frame = JFrame { w, h, comps: Vec::new(), hmax, vmax, progressive: marker == 0xC2 };
        for (id, hs, vs, tq) in specs {
            let pw = w.div_ceil(hmax * 8) * hs * 8;
            let ph = h.div_ceil(vmax * 8) * vs * 8;
            frame.comps.push(JComp { id, hs, vs, tq, pw, ph, plane: vec![0; pw * ph], coefs: Vec::new() });
        }
        self.frame = Some(frame);
        Ok(())
    }

    fn parse_adobe(&self, data: &[u8]) -> Result<(), String> {
        // an Adobe APP14 names its colourspace: 0 is CMYK, 2 is pure RGB; neither is the YCbCr this decodes
        if data.len() >= 6 && &data[0..5] == b"Adobe" {
            match data[5] {
                0 => return Err("jpeg: an Adobe APP14 declares CMYK, which is not read".to_string()),
                2 => return Err("jpeg: an Adobe APP14 declares plain RGB, not YCbCr".to_string()),
                _ => {}
            }
        }
        Ok(())
    }

    /// Decodes one entropy-coded scan. rd sits inside the entropy data; the marker that ended the scan comes
    /// back (rd.pos past it) or None when the stream just stopped. Mirrors libjpeg's scan drivers: every block
    /// of every mcu in raster order, and a restart marker resets the predictors and the eob run so the current
    /// block re-reads.
    fn scan(&mut self, rd: &mut JRead, sos: &[u8]) -> Result<Option<u8>, String> {
        // a new scan starts on a byte boundary: any bits left in the buffer are the previous scan's
        // end-of-segment padding (libjpeg's start_pass does the same)
        rd.bitbuf = 0;
        rd.bitcnt = 0;
        if sos.is_empty() {
            return Err("jpeg: an empty sos segment".to_string());
        }
        let ns = sos[0] as usize;
        if ns == 0 || sos.len() < 1 + 2 * ns + 3 {
            return Err("jpeg: an sos segment is cut short".to_string());
        }
        let ss = sos[1 + 2 * ns] as usize;
        let se = sos[2 + 2 * ns] as usize;
        let ah = (sos[3 + 2 * ns] >> 4) as usize;
        let al = (sos[3 + 2 * ns] & 0x0F) as usize;

        // the validation libjpeg's start_pass_phuff_decoder runs, as errors
        if ss == 0 && se != 0 && se != 63 {
            return Err(format!("jpeg: a scan starting at band 0 ends at {se}, only 0 (dc) or 63 (full) is legal"));
        }
        if ss > 0 && (ss > se || se >= 64) {
            return Err(format!("jpeg: an ac scan covers bands {ss}..{se}, which is not a legal range"));
        }
        if ss > 0 && ns != 1 {
            return Err(format!("jpeg: an ac scan covers {ns} components, only one is allowed"));
        }
        if ah > 0 && al != ah - 1 {
            return Err(format!(
                "jpeg: a successive-approximation scan named Ah {ah} with Al {al} instead of {}",
                ah - 1
            ));
        }
        if al > 13 {
            return Err(format!("jpeg: Al {al} is above 13"));
        }

        // the scan's plain parameters, gathered before the hot loop borrows the frame mutably
        struct ScanComp {
            ci: usize,
            hs: usize,
            vs: usize,
            td: usize,
            ta: usize,
            tq: usize,
        }
        let (progressive, comps_meta, hmax, vmax, fw, fh) = match &self.frame {
            None => return Err("jpeg: a scan before any frame marker".to_string()),
            Some(f) => {
                if !f.progressive && !(ss == 0 && se == 63 && ah == 0) {
                    return Err(format!("jpeg: a baseline frame carries a spectral-selection scan {ss}..{se}"));
                }
                let mut metas = Vec::new();
                for k in 0..ns {
                    let id = sos[1 + 2 * k];
                    let td = (sos[2 + 2 * k] >> 4) as usize;
                    let ta = (sos[2 + 2 * k] & 0x0F) as usize;
                    if td > 3 || ta > 3 {
                        return Err(format!("jpeg: a scan names huffman table ids {td}/{ta} above 3"));
                    }
                    let ci =
                        f.comps.iter().position(|c| c.id == id).ok_or_else(|| {
                            format!("jpeg: a scan names component {id}, which the frame never declared")
                        })?;
                    metas.push(ScanComp { ci, hs: f.comps[ci].hs, vs: f.comps[ci].vs, td, ta, tq: f.comps[ci].tq });
                }
                (f.progressive, metas, f.hmax, f.vmax, f.w, f.h)
            }
        };
        for m in &comps_meta {
            if self.dc[m.td].is_none() {
                return Err(format!("jpeg: the scan uses dc table {}, which was never defined", m.td));
            }
            if se > 0 && self.ac[m.ta].is_none() {
                return Err(format!("jpeg: the scan uses ac table {}, which was never defined", m.ta));
            }
            if self.qt[m.tq].is_none() {
                return Err(format!("jpeg: component {} names quant table {}, which was never defined", m.ci, m.tq));
            }
        }

        let mcu_cols = fw.div_ceil(hmax * 8);
        let mcu_rows = fh.div_ceil(vmax * 8);
        // a scan of one component goes through that component's own blocks, row by row, without the padding ones
        let alone = comps_meta.len() == 1;
        let (scan_cols, scan_rows) = if alone {
            let m = &comps_meta[0];
            ((fw * m.hs).div_ceil(hmax).div_ceil(8), (fh * m.vs).div_ceil(vmax).div_ceil(8))
        } else {
            (mcu_cols, mcu_rows)
        };
        let n_mcu = scan_cols * scan_rows;

        // progressive frames need their coefficient arrays before any scan writes them
        if progressive && let Some(frame) = self.frame.as_mut() {
            for c in frame.comps.iter_mut() {
                if c.coefs.is_empty() {
                    c.coefs = vec![0i32; mcu_cols * mcu_rows * c.hs * c.vs * 64];
                }
            }
        }

        let mut pred = vec![0i32; comps_meta.len()];
        let mut eobrun = 0usize;
        let mut remaining = 0usize;
        for m in &comps_meta {
            remaining += n_mcu * if alone { 1 } else { m.hs * m.vs };
        }
        // split the tables and the frame so the loop can read the tables while writing the frame
        let Jpeg { qt, dc, ac, frame } = self;
        let frame = match frame.as_mut() {
            Some(f) => f,
            None => return Err("jpeg: a scan before any frame marker".to_string()),
        };
        // blocks of one component live on a grid of mcu_cols * hs columns (the padded plane is pw = that * 8)
        let mut mcu_done = 0usize;
        while mcu_done < n_mcu {
            let (mx, my) = (mcu_done % scan_cols, mcu_done / scan_cols);
            for (k, m) in comps_meta.iter().enumerate() {
                let dc_h = match &dc[m.td] {
                    Some(h) => h,
                    None => return Err("jpeg: the dc table vanished mid-scan".to_string()),
                };
                let ac_h = ac[m.ta].as_ref();
                let comp = &mut frame.comps[m.ci];
                let (chs, cvs, cpw, cph) = (comp.hs, comp.vs, comp.pw, comp.ph);
                let (coefs, plane) = (&mut comp.coefs, &mut comp.plane);
                let grid = mcu_cols * chs;
                let (chs, cvs) = if alone { (1, 1) } else { (chs, cvs) };
                for blk in 0..chs * cvs {
                    let (bx, by) = (blk % chs, blk / chs);
                    let nbi = (my * cvs + by) * grid + mx * chs + bx;
                    let src64: &[i32] = if progressive { &coefs[nbi * 64..nbi * 64 + 64] } else { &[0i32; 64] };
                    let (row, col) = ((my * cvs + by) * 8, (mx * chs + bx) * 8);
                    let decoded = loop {
                        match decode_block(
                            rd,
                            dc_h,
                            ac_h,
                            progressive,
                            ss,
                            se,
                            ah,
                            al,
                            src64,
                            &mut pred[k],
                            &mut eobrun,
                        ) {
                            Ok(c) => break c,
                            Err(BlockStop::Restart) => {
                                // a restart marker: predictors, the eob run and the bit buffer reset (the
                                // bits left after the last block are padding); the partial block was never
                                // written back, so it simply re-reads from clean state
                                for p in pred.iter_mut() {
                                    *p = 0;
                                }
                                eobrun = 0;
                                rd.bitbuf = 0;
                                rd.bitcnt = 0;
                            }
                            Err(BlockStop::Marker(mk)) => {
                                if remaining == 0 {
                                    return Ok(Some(mk));
                                }
                                return Err(format!(
                                    "jpeg: marker 0x{mk:02X} ended the scan with {remaining} blocks still missing"
                                ));
                            }
                            Err(BlockStop::Bad(s)) => return Err(s),
                        }
                    };
                    remaining -= 1;
                    if progressive {
                        coefs[nbi * 64..nbi * 64 + 64].copy_from_slice(&decoded);
                    } else {
                        // baseline: dequantise (the tables are in zigzag order) and transform into the plane now
                        let q = match &qt[m.tq] {
                            Some(q) => *q,
                            None => return Err("jpeg: the quant table vanished mid-scan".to_string()),
                        };
                        let mut blk64 = [0i32; 64];
                        for z in 0..64 {
                            blk64[ZIGZAG[z]] = (decoded[ZIGZAG[z]] as i64 * q[z] as i64).clamp(-32768, 32767) as i32;
                        }
                        let px = idct_block(&blk64);
                        for y in 0..8 {
                            let py = row + y;
                            if py >= cph {
                                break;
                            }
                            for x in 0..8 {
                                let pxx = col + x;
                                if pxx < cpw {
                                    // the level shift back: baseline samples are stored centered on zero,
                                    // +128 brings them to the 0..255 the conversion expects
                                    plane[py * cpw + pxx] = px[y * 8 + x] + 128;
                                }
                            }
                        }
                    }
                }
            }
            mcu_done += 1;
        }
        if remaining != 0 {
            return Err("jpeg: the scan finished its mcus with blocks unaccounted".to_string());
        }
        // the scan wrote every block; whatever marker follows just closes the segment
        Ok(end_of_scan(rd))
    }
}

/// Decodes a jpeg: baseline sequential (SOF0/SOF1) and progressive (SOF2), 8-bit, grayscale or YCbCr, any
/// sampling factors, huffman coding, restart markers; CMYK, arithmetic coding, 12-bit and lossless are an Err
/// that names the reason.
fn jpeg_decode(b: &[u8]) -> Result<Pixmap, String> {
    if b.len() < 2 {
        return Err("jpeg: the file is shorter than a soi marker".to_string());
    }
    let mut j = Jpeg { qt: [const { None }; 4], dc: [const { None }; 4], ac: [const { None }; 4], frame: None };
    let mut rd = JRead { b, pos: 2, bitbuf: 0, bitcnt: 0 };
    let mut pos = 2usize;
    let mut saw_eoi = false;
    let mut pending: Option<u8> = None;
    loop {
        let marker = match pending.take() {
            Some(m) => m,
            None => {
                // fill bytes (FF FF) are legal noise; every segment starts at FF xx
                while pos + 1 < b.len() && b[pos] == 0xFF && b[pos + 1] == 0xFF {
                    pos += 1;
                }
                if pos + 1 >= b.len() || b[pos] != 0xFF {
                    break;
                }
                let m = b[pos + 1];
                pos += 2;
                m
            }
        };
        match marker {
            0xD9 => {
                saw_eoi = true;
                break;
            }
            0xC4 => {
                let seg = segment(b, &mut pos)?;
                j.parse_dht(seg)?;
            }
            0xDB => {
                let seg = segment(b, &mut pos)?;
                j.parse_dqt(seg)?;
            }
            0xDD => {
                let seg = segment(b, &mut pos)?;
                if seg.len() != 2 {
                    return Err("jpeg: a dri segment must hold its 16-bit interval".to_string());
                }
                // the restart interval itself needs no state: restart markers are handled where they are read
            }
            0xC0..=0xCF => {
                let seg = segment(b, &mut pos)?;
                j.parse_sof(marker, seg)?;
            }
            0xEE => {
                let seg = segment(b, &mut pos)?;
                j.parse_adobe(seg)?;
            }
            0xD8 => return Err("jpeg: an soi marker in the middle of the file".to_string()),
            0xD0..=0xD7 => return Err("jpeg: a restart marker outside any scan".to_string()),
            0xDA => {
                let seg = segment(b, &mut pos)?.to_vec();
                // a new scan starts on a byte boundary: libjpeg's start_pass resets the bit buffer,
                // and the padding bits left over from the previous scan's last block must not leak in
                rd.pos = pos;
                rd.bitbuf = 0;
                rd.bitcnt = 0;
                let end = j.scan(&mut rd, &seg)?;
                pos = rd.pos;
                pending = end;
            }
            0xE0..=0xEF | 0xFE => {
                let _ = segment(b, &mut pos)?; // APPn and COM are skipped
            }
            _ => return Err(format!("jpeg: unsupported marker 0x{marker:02X}")),
        }
    }
    if !saw_eoi {
        return Err("jpeg: the file ends without an eoi marker".to_string());
    }
    let mut frame = j.frame.take().ok_or("jpeg: the file has no start-of-frame marker".to_string())?;
    if frame.progressive {
        // every scan wrote coefficients; dequantise and transform them into the planes now. the block rows sit
        // on the padded grid: pw / 8 blocks per row
        for c in frame.comps.iter_mut() {
            let q = match j.qt[c.tq] {
                Some(q) => q,
                None => return Err(format!("jpeg: progressive component {} needs quant table {}", c.id, c.tq)),
            };
            let blocks_w = c.pw / 8;
            for bi in 0..c.coefs.len() / 64 {
                let mut blk = [0i32; 64];
                for z in 0..64 {
                    blk[ZIGZAG[z]] = (c.coefs[bi * 64 + ZIGZAG[z]] as i64 * q[z] as i64).clamp(-32768, 32767) as i32;
                }
                let px = idct_block(&blk);
                let (row, col) = ((bi / blocks_w) * 8, (bi % blocks_w) * 8);
                for y in 0..8 {
                    let py = row + y;
                    if py >= c.ph {
                        break;
                    }
                    for x in 0..8 {
                        let pxx = col + x;
                        if pxx < c.pw {
                            c.plane[py * c.pw + pxx] = px[y * 8 + x] + 128; // the same +128 level shift
                        }
                    }
                }
            }
        }
    }
    Ok(Pixmap { w: frame.w, h: frame.h, rgb: jpeg_to_rgb(&frame) })
}

/// The bytes of a base64 text (either alphabet, spaces and padding ignored).
pub fn base64(s: &str) -> Option<Vec<u8>> {
    let (mut o, mut a, mut n) = (Vec::with_capacity(s.len() / 4 * 3), 0u32, 0);
    for c in s.bytes() {
        let v = match c {
            b'A'..=b'Z' => c - b'A',
            b'a'..=b'z' => c - b'a' + 26,
            b'0'..=b'9' => c - b'0' + 52,
            b'+' | b'-' => 62,
            b'/' | b'_' => 63,
            b'=' | b'\r' | b'\n' | b' ' => continue,
            _ => return None,
        };
        a = a << 6 | v as u32;
        n += 6;
        if n >= 8 {
            n -= 8;
            o.push((a >> n) as u8);
        }
    }
    Some(o)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Read;

    /// tests/pictures: each .png beside the .rgb Pillow makes of it (on white); JPEGs may be off by a little.
    #[test]
    fn pictures_decode_as_pillow_does() {
        let d = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/pictures");
        let mut n = 0;
        for e in std::fs::read_dir(d).unwrap().map(|e| e.unwrap().path()) {
            if e.extension().unwrap() == "rgb" {
                continue;
            }
            let p = decode(&std::fs::read(&e).unwrap()).unwrap_or_else(|x| panic!("{}: {x}", e.display()));
            let mut want = vec![];
            std::fs::File::open(e.with_extension("rgb")).unwrap().read_to_end(&mut want).unwrap();
            assert_eq!(p.rgb.len(), want.len(), "{}", e.display());
            let off = p.rgb.iter().zip(&want).map(|(a, b)| a.abs_diff(*b) as f64);
            let (most, mean) = (off.clone().fold(0.0, f64::max), off.sum::<f64>() / want.len() as f64);
            let jpeg = e.extension().unwrap() == "jpg";
            assert!(if jpeg { mean < 2.0 } else { most <= 1.0 }, "{}: off by {most}, {mean} on average", e.display());
            n += 1;
        }
        assert!(n >= 10);
    }
    #[test]
    fn a_written_png_reads_back() {
        let p = Pixmap { w: 211, h: 150, rgb: (0..211 * 150 * 3).map(|i| (i * 7 % 251) as u8).collect() };
        assert_eq!(decode(&p.png()).unwrap(), p);
    }
    #[test]
    fn base64_in_both_alphabets() {
        assert_eq!(base64("aGVsbG8=").unwrap(), b"hello");
        assert_eq!(base64("-_-_").unwrap(), base64("+/+/").unwrap());
        assert!(base64("@@").is_none());
    }
    #[test]
    fn broken_files_are_errors() {
        let d = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/pictures");
        for f in ["rgba8.png", "color.jpg"] {
            let b = std::fs::read(d.join(f)).unwrap();
            for n in (0..b.len()).step_by(7) {
                let _ = decode(&b[..n]);
                let mut c = b.clone();
                c[n] ^= 0x5a;
                let _ = decode(&c);
            }
        }
    }
}
