"""A picture from a prompt with Ideogram 4.6 dev: stable-diffusion.cpp reads the prompt and decodes the picture, `a16 ideogram` does the steps.
python scripts/ideogram-draw.py <folder of Ideogram-4.6-dev> "<prompt>" <out.png> [--steps 12] [--seed 42] [--width 512] [--height 512] [--fast]
--fast takes the 2-step add-on. The folder holds engine/sd-cli.exe, weights/ and loras/."""
import argparse, json, subprocess, sys, tempfile, time
from pathlib import Path

START = '''# version: 0.0.0
fn main() {
    text = load_text_encoder(@TEXT@, family = "ideogram4_6", backend = "cpu")
    vae = load_vae(@VAE@, family = "ideogram4_6", backend = "cpu")
    model = load_dit(@DIT@, family = "ideogram4_6", attn_type = "flash", backend = "cpu")
    c = encode_prompt(text, @PROMPT@, width = @W@, height = @H@)
    predict = predictor(model, c)
    base = tensor::zeros(latent_shape(vae, width = @W@, height = @H@))
    sigmas = make_sigmas(predict, latent = base, steps = @STEPS@, scheduler = "logit_normal")
    rng = make_rng("cuda", seed = @SEED@)
    tensor::save(@COND@, c.crossattn)
    tensor::save(@SIGMAS@, sigmas)
    tensor::save(@NOISE@, add_noise(predict, base, tensor::randn_like(base, rng = rng), sigma = sigmas[0]))
    return {}
}
'''
END = '''# version: 0.0.0
fn main() {
    vae = load_vae(@VAE@, family = "ideogram4_6", backend = "GPUOpenCL", conv_direct_mode = "on")
    image::save(@PNG@, vae_decode(vae, dit_to_vae_latents(vae, tensor::load(@LATENT@))))
    return {}
}
'''

def main():
    p = argparse.ArgumentParser()
    p.add_argument('folder', type=Path); p.add_argument('prompt'); p.add_argument('out', type=Path)
    p.add_argument('--steps', type=int); p.add_argument('--seed', type=int, default=42)
    p.add_argument('--width', type=int, default=512); p.add_argument('--height', type=int, default=512)
    p.add_argument('--fast', action='store_true')
    a = p.parse_args()
    root, engine = a.folder.resolve(), Path(__file__).resolve().parent.parent / ('target/release/a16.exe' if sys.platform == 'win32' else 'target/release/a16')
    w = root / 'weights'
    if a.width % 16 or a.height % 16: sys.exit('width and height must be multiples of 16')
    with tempfile.TemporaryDirectory() as t:
        t = Path(t); v = {'TEXT': w / 'Qwen3VL-8B-Instruct-Q4_K_M.gguf', 'VAE': w / 'full_encoder_small_decoder.safetensors',
            'DIT': w / 'ideogram_4.6-Q4_K_M.gguf', 'COND': t / 'cond.npy', 'SIGMAS': t / 'sigmas.npy', 'NOISE': t / 'noise.npy',
            'LATENT': t / 'latent.npy', 'PNG': a.out.resolve(), 'PROMPT': a.prompt, 'W': a.width, 'H': a.height,
            'STEPS': a.steps or (2 if a.fast else 12), 'SEED': a.seed}
        def script(name, s):
            # one pass, so that nothing inside the prompt is replaced; numbers stay bare
            parts = s.split('@')
            for i in range(1, len(parts), 2):
                x = v[parts[i]]
                parts[i] = str(x) if isinstance(x, int) else json.dumps(x.as_posix() if isinstance(x, Path) else x, ensure_ascii=False)
            f = t / name; f.write_text(''.join(parts), encoding='utf-8')
            return [root / 'engine/sd-cli.exe', '-M', 'dgl', '--script', f]
        def run(what, c):
            s = time.time()
            r = subprocess.run([str(x) for x in c], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding='utf-8', errors='replace')
            if r.returncode: sys.exit(f'{what} failed:\n{r.stdout[-3000:]}')
            print(f'{what}: {time.time() - s:.1f} s', flush=True)
        s = time.time()
        run('prompt', script('start.dgl', START))
        run('steps', [engine, 'ideogram', 'run', f'model={v["DIT"]}', f'cond={v["COND"]}', f'start={v["NOISE"]}', f'sigmas={v["SIGMAS"]}', f'out={v["LATENT"]}']
            + ([f'lora={root / "loras/ideogram-4.6-dmd2-2steps.safetensors"}'] if a.fast else []))
        run('decode', script('end.dgl', END))
        if not a.out.exists(): sys.exit('the decoder left no picture')
        print(f'all: {time.time() - s:.1f} s')
main()
