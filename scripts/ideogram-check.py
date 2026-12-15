"""Ideogram 4.6's transformer again in plain numpy (f32, no rounding), to check `a16 ideogram` against.
python scripts/ideogram-check.py <model.gguf> <cond.npy> <start.npy> <sigma> <velocity.npy> [layers]
With layers (a folder), each layer's tokens are saved there, as `a16 ideogram run ... dump=<folder>` saves its own. Slow: about a minute a step."""
import struct, sys, os
import numpy as np

def header(p):
    f = open(p, 'rb'); r = lambda t: struct.unpack('<' + t, f.read(struct.calcsize(t)))[0]
    assert f.read(4) == b'GGUF'; r('I'); nt, nk = r('Q'), r('Q'); s = lambda: f.read(r('Q')).decode('utf8', 'replace')
    def v(t):
        if t == 8: return s()
        if t == 9:
            e, n = r('I'), r('Q'); return [v(e) for _ in range(n)]
        return r({0: 'B', 1: 'b', 2: 'H', 3: 'h', 4: 'I', 5: 'i', 6: 'f', 7: '?', 10: 'Q', 11: 'q', 12: 'd'}[t])
    for _ in range(nk): s(); v(r('I'))
    T = {}
    for _ in range(nt):
        n = s(); d = [r('Q') for _ in range(r('I'))]; T[n] = (d[::-1], r('I'), r('Q'))
    return T, (f.tell() + 31) // 32 * 32

def tensor(m, T, base, name):
    shape, ty, off = T[name]; n = int(np.prod(shape)); m = m[base + off:]
    if ty == 30: return (m[:2 * n].view('<u2').astype('<u4') << 16).view('<f4').reshape(shape)
    if ty == 8:
        b = m[:n // 32 * 34].reshape(-1, 34)
        return (b[:, 2:].view('i1') * b[:, :2].copy().view('<f2').astype('f4')).astype('f4').reshape(shape)
    assert ty == 12, ty
    b = m[:n // 256 * 144].reshape(-1, 144)
    d = b[:, :4].copy().view('<f2').astype('f4')
    k = b[:, 4:16]
    sc = np.concatenate([k[:, :4] & 63, (k[:, 8:] & 15) | (k[:, :4] >> 6) << 4], 1).astype('f4') * d[:, :1]
    mn = np.concatenate([k[:, 4:8] & 63, (k[:, 8:] >> 4) | (k[:, 4:8] >> 6) << 4], 1).astype('f4') * d[:, 1:]
    q = b[:, 16:].reshape(-1, 4, 32)
    q = np.stack([q & 15, q >> 4], 2).reshape(-1, 8, 32).astype('f4')
    return (q * sc[:, :, None] - mn[:, :, None]).reshape(shape)

def main():
    model, cond, start, sigma, out = sys.argv[1:6]
    layers = sys.argv[6] if len(sys.argv) > 6 else None
    T, base = header(model); mm = np.memmap(model, 'u1', 'r'); g = lambda n: tensor(mm, T, base, n)
    lin = lambda x, n: x @ g(n + '.weight').T + g(n + '.bias')
    silu = lambda x: x / (1 + np.exp(-x))
    rms = lambda x, w, e=1e-5: x / np.sqrt((x * x).mean(-1, keepdims=True) + e) * w
    c, x = np.load(cond), np.load(start)[0]; _, H, W = x.shape
    tok = x.reshape(32, 4, H * W).transpose(2, 1, 0).reshape(H * W, 128)
    c = c.reshape(len(c), 13, 4096).transpose(0, 2, 1).reshape(len(c), -1)
    h = np.concatenate([lin(rms(c, g('llm_cond_norm.weight'), 1e-6), 'llm_cond_proj') + g('embed_image_indicator.weight')[0],
                        lin(tok, 'input_proj') + g('embed_image_indicator.weight')[1]]) + g('reference_latent_indicator.weight')[0]
    f = np.exp(np.arange(2304, dtype='f4') * -np.log(10000.) / 2303) * np.float32(1 - float(sigma)) * 10000
    t = lin(silu(lin(np.concatenate([np.sin(f), np.cos(f)]).astype('f4'), 't_embedding.mlp_in')), 't_embedding.mlp_out')
    ad = silu(lin(t, 'adaln_proj'))
    n = len(c); pos = np.array([[i] * 3 for i in range(n)] + [[65536, 65536 + y, 65536 + x] for y in range(H) for x in range(W)], 'f4')
    om = 1 / 5e6 ** (np.arange(128) / 128); ax = np.array([i % 3 if i < 60 else 0 for i in range(128)])
    an = (pos[:, ax] * om.astype('f4')).astype('f4'); cs, sn = np.cos(an)[:, None], np.sin(an)[:, None]
    def turn(v): a, b = v[..., :128], v[..., 128:]; return np.concatenate([a * cs - b * sn, a * sn + b * cs], -1).transpose(1, 0, 2)
    if layers: os.makedirs(layers, exist_ok=True); np.save(f'{layers}/in.npy', h.astype('f4')); np.save(f'{layers}/ad.npy', ad.astype('f4'))
    i = 0
    while f'layers.{i}.attention.qkv.weight' in T:
        p = f'layers.{i}.'; w = lambda s: g(p + s + '.weight')
        sa, ga, sm, gm = np.split(lin(ad, p + 'adaln_modulation'), 4)
        z = rms(h, w('attention_norm1')) * (1 + sa)
        q, k, v = [a.reshape(-1, 18, 256) for a in np.split(z @ w('attention.qkv').T, 3, -1)]
        q, k = turn(rms(q, w('attention.norm_q'))), turn(rms(k, w('attention.norm_k')))
        s = q @ k.transpose(0, 2, 1) / 16; s = np.exp(s - s.max(-1, keepdims=True)); s /= s.sum(-1, keepdims=True)
        o = (s @ v.transpose(1, 0, 2)).transpose(1, 0, 2).reshape(len(h), -1)
        h = h + rms(o @ w('attention.o').T, w('attention_norm2')) * np.tanh(ga)
        z = rms(h, w('ffn_norm1')) * (1 + sm)
        h = h + rms((silu(z @ w('feed_forward.w1').T) * (z @ w('feed_forward.w3').T)) @ w('feed_forward.w2').T, w('ffn_norm2')) * np.tanh(gm)
        if layers: np.save(f'{layers}/{i}.npy', h.astype('f4'))
        i += 1
    h = h[n:]; h = (h - h.mean(-1, keepdims=True)) / np.sqrt(h.var(-1, keepdims=True) + 1e-6) * (1 + lin(silu(ad), 'final_layer.adaln_modulation'))
    v = -lin(h, 'final_layer.linear')
    np.save(out, v.reshape(H * W, 4, 32).transpose(2, 1, 0).reshape(1, 128, H, W).astype('f4'))
main()
