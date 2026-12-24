//! Pictures through the launcher: a chat message that asks for a picture ("create an image of ...") or for a change to the last one is
//! answered by stable-diffusion.cpp's `sd-cli`, with FLUX.2 Klein, FLUX.3 Klein or Z-Image-Turbo, instead of the engine. The reply holds
//! a link to the picture, so a chat stays small and a later message can name the picture to edit.
use crate::chat::{self, NOTE};
use crate::image::Pixmap;
use crate::json::J;
use std::collections::VecDeque;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::mpsc::{RecvTimeoutError::Timeout, channel};
use std::time::{Duration, Instant};

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Kind {
    Klein,
    Flux3,
    ZImage,
}
impl Kind {
    fn name(self) -> &'static str {
        match self {
            Kind::Klein => "FLUX.2 Klein",
            Kind::Flux3 => "FLUX.3 Klein",
            Kind::ZImage => "Z-Image-Turbo",
        }
    }
    /// The steps each was distilled for.
    fn steps(self) -> &'static str {
        match self {
            Kind::Klein => "4",
            Kind::Flux3 => "16",
            Kind::ZImage => "8",
        }
    }
}
/// One image model's files.
pub struct Files {
    model: PathBuf,
    text: PathBuf,
    vae: PathBuf,
}
impl Files {
    /// A folder with the model (.gguf), its text model (qwen....gguf) and its decoder (.safetensors).
    pub fn find(dir: &Path) -> Result<Files, String> {
        let d = std::fs::read_dir(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
        let mut v: Vec<_> = d.flatten().map(|e| e.path()).filter(|p| p.is_file()).collect();
        v.sort();
        let low = |p: &PathBuf| p.file_name().unwrap().to_string_lossy().to_ascii_lowercase();
        let one = |what: &str, f: &dyn Fn(&str) -> bool| {
            v.iter().find(|p| f(&low(p))).cloned().ok_or(format!("{}: no {what} there", dir.display()))
        };
        Ok(Files {
            model: one("image model (.gguf)", &|n| n.ends_with(".gguf") && !n.starts_with("qwen"))?,
            text: one("text model (qwen....gguf)", &|n| n.ends_with(".gguf") && n.starts_with("qwen"))?,
            vae: one("decoder (.safetensors)", &|n| n.ends_with(".safetensors"))?,
        })
    }
}
impl Conf {
    fn command(&self) -> Command {
        let mut p = Command::new(&self.sd);
        if let Some(d) = self.sd.parent() {
            p.env("LD_LIBRARY_PATH", d);
        }
        if let Some(d) = &self.device {
            p.arg("--backend").arg(d);
        }
        p
    }
    fn files(&self, k: Kind) -> Option<&Files> {
        match k {
            Kind::Klein => self.klein.as_ref(),
            Kind::Flux3 => self.flux3.as_ref(),
            Kind::ZImage => self.zimage.as_ref(),
        }
    }
    /// The model for a request: the one asked for, else the fastest there is. Z-Image-Turbo cannot start from a picture.
    fn pick(&self, asked: Option<Kind>, edit: bool) -> Result<(Kind, &Files), String> {
        let can = |k: &Kind| !edit || *k != Kind::ZImage;
        let one = |k: Kind| self.files(k).map(|f| (k, f));
        match asked.filter(can) {
            Some(k) => one(k).ok_or(format!("{} is not set up here", k.name())),
            None => [Kind::Klein, Kind::ZImage, Kind::Flux3].into_iter().filter(can).find_map(one).ok_or("editing needs FLUX.2 Klein or FLUX.3 Klein, which are not set up here".into()),
        }
    }
}
pub struct Conf {
    pub sd: PathBuf,
    /// sd-cli's name for the card (`sd-cli --list-devices`); none: its own choice
    pub device: Option<String>,
    pub klein: Option<Files>,
    pub flux3: Option<Files>,
    pub zimage: Option<Files>,
    /// Real-ESRGAN's weights (RealESRGAN_x4plus.pth)
    pub upscaler: Option<PathBuf>,
    /// where the pictures are kept
    pub out: PathBuf,
}

/// How large a picture is to become.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Up {
    /// its longer side
    Side(usize),
    Times(usize),
    /// as in `Want::size`
    Size(usize),
}
/// What a message asks for.
#[derive(Debug, PartialEq)]
pub struct Want {
    pub edit: bool,
    pub kind: Option<Kind>,
    /// the side of a square with as many pixels
    pub size: Option<usize>,
    /// "2k": the longer side has 2048 pixels, whatever the shape
    pub two_k: bool,
    /// only the size of the picture is to change
    pub up: Option<Up>,
    pub ratio: Option<(usize, usize)>,
    pub prompt: String,
    /// the pictures to work from: data URLs, or the id of one made here
    pub from: Vec<String>,
}
const RATIOS: [&str; 11] = ["1:1", "3:2", "2:3", "4:3", "3:4", "16:9", "9:16", "21:9", "9:21", "5:4", "4:5"];
const SIZES: [usize; 9] = [256, 512, 640, 768, 1024, 1280, 1536, 1792, 2048];
const SAME: &str = "Keep this picture exactly the same, only sharper, with more fine detail.";
/// The largest picture, and the most pixels the picture and those it starts from may have together: what fits in 4 GB (2048 does not).
const MOST: usize = 1792;
/// A picture that takes longer is given up, so that a stuck one does not keep the engine away.
const MINUTES: u64 = 45;
const PICTURE: &str = "the picture";
const NOUNS: [&str; 10] = ["image", "picture", "photo", "photograph", "pic", "illustration", "painting", "drawing", "wallpaper", "portrait"];
const MAKE: [&str; 7] = ["create", "generate", "make", "draw", "paint", "render", "give"];
const EDIT: [&str; 20] = [
    "edit", "change", "make", "add", "remove", "replace", "turn", "put", "give", "erase", "delete", "swap", "recolor", "recolour", "modify",
    "adjust", "convert", "crop", "zoom", "move",
];
const POLITE: [&str; 18] =
    ["hey", "hi", "hello", "please", "can", "could", "would", "will", "you", "now", "ok", "okay", "then", "and", "so", "also", "qwen", "just"];
/// Words that may stand between "create" and "image".
const STYLE: [&str; 36] = [
    "me", "us", "a", "an", "the", "one", "new", "another", "simple", "realistic", "photorealistic", "square", "wide", "tall", "landscape", "vertical",
    "horizontal", "color", "colour", "colorful", "colourful", "black", "white", "and", "&", "small", "large", "big", "high", "quality", "detailed",
    "beautiful", "nice", "digital", "cartoon", "cinematic",
];
/// What follows "image" when a picture is meant ("create an image viewer" is not one).
const OF: [&str; 8] = ["of", "showing", "depicting", "featuring", "where", "with", "that", "which"];

fn low(w: &str) -> String {
    w.trim_matches(|c: char| ",.;:!?()[]*\u{201c}\u{201d}\"'`".contains(c)).to_lowercase()
}
/// 1024x768
fn sides(w: &str) -> Option<(usize, usize)> {
    let (a, b) = w.trim_end_matches("px").split_once(['x', '\u{d7}'])?;
    let (a, b) = (a.parse().ok()?, b.parse().ok()?);
    ((128..=4096).contains(&a) && (128..=4096).contains(&b)).then_some((a, b))
}
fn model(w: &[String]) -> Option<(Kind, usize)> {
    let next = |i: usize| w.get(i).map_or("", |x| x.as_str());
    let (k, mut n) = match next(0) {
        "klein" => (Kind::Klein, 1),
        "flux" if next(1) == "3" => (Kind::Flux3, 2),
        "flux3" | "flux.3" | "flux-3" | "flux3-klein" | "flux.3-klein" | "flux-3-klein" => (Kind::Flux3, 1),
        "flux" if next(1) == "2" => (Kind::Klein, 2),
        "flux2" | "flux.2" | "flux-2" | "flux2-klein" | "flux.2-klein" | "flux-2-klein" => (Kind::Klein, 1),
        "flux" if next(1) == "klein" => (Kind::Klein, 2),
        "zimage" | "z-image" | "z-image-turbo" | "zimage-turbo" => (Kind::ZImage, 1),
        "z" if next(1) == "image" => (Kind::ZImage, 2),
        _ => return None,
    };
    if k == Kind::Flux3 && next(n) == "image" && next(n + 1) == "klein" {
        n += 1;
    }
    while matches!(next(n), "4b" | "turbo" | "model") || k != Kind::ZImage && next(n) == "klein" {
        n += 1;
    }
    Some((k, n))
}
/// Takes the size, the shape and the model's name out of a text; what is in quotes stays as it is.
fn settings(text: &str) -> (Vec<String>, Want) {
    let words: Vec<&str> = text.split_whitespace().collect();
    let lows: Vec<String> = words.iter().map(|w| low(w)).collect();
    let mut o = Want { edit: false, kind: None, size: None, two_k: false, up: None, ratio: None, prompt: String::new(), from: vec![] };
    let (mut kept, mut quoted, mut i) = (Vec::<String>::new(), false, 0);
    // a removed setting takes the words that led to it along, and leaves its colon or comma
    let cut = |kept: &mut Vec<String>, lead: &[&str], last: &str| {
        while kept.last().is_some_and(|k| lead.contains(&k.to_lowercase().as_str())) {
            kept.pop();
        }
        if let (Some(k), Some(c)) = (kept.last_mut(), last.chars().last().filter(|c| ":,.".contains(*c))) {
            if !k.ends_with([':', ',', '.']) { k.push(c) }
        }
    };
    while i < words.len() {
        let (w, l) = (words[i], lows[i].as_str());
        let marks = w.chars().filter(|c| "\"\u{201c}\u{201d}".contains(*c)).count();
        if quoted || marks > 0 {
            quoted ^= marks % 2 == 1;
            kept.push(w.into());
            i += 1;
            continue;
        }
        let lead = ["in", "at", "with", "and", "a", "an", "aspect", "ratio", "size", "resolution", "size:", "ratio:"];
        let mut n = 0;
        if RATIOS.contains(&l) {
            let (a, b) = l.split_once(':').unwrap();
            o.ratio = Some((a.parse().unwrap(), b.parse().unwrap()));
            n = 1;
        } else if let Some((a, b)) = sides(l) {
            o.size = Some(((a * b) as f64).sqrt() as usize);
            o.ratio = Some((a, b));
            n = 1;
        } else if let Some(x) = l.trim_end_matches("px").parse().ok().filter(|x| SIZES.contains(x)) {
            o.size = Some(x);
            n = 1;
        } else if l == "2k" {
            o.two_k = true;
            n = 1;
        }
        if n > 0 {
            while lows.get(i + n).is_some_and(|x| ["aspect", "ratio", "px", "pixels", "size", "resolution"].contains(&x.as_str())) {
                n += 1;
            }
            cut(&mut kept, &lead, words[i + n - 1]);
            i += n;
            continue;
        }
        let use_ = ["use", "using", "with", "via", "in", "by", "on", "through"];
        // ("with the klein model")
        let before = kept.iter().rev().map(|k| k.to_lowercase()).find(|k| k != "the");
        let led = before.is_none_or(|k| use_.contains(&k.as_str()));
        if let Some((k, mut n)) = model(&lows[i..]).filter(|_| led) {
            o.kind = Some(k);
            let last = words[i + n - 1];
            // "use klein to create ..."
            if matches!(lows.get(i + n).map(|x| x.as_str()), Some("to" | "and")) && kept.len() < 3 { n += 1 }
            if kept.last().is_some_and(|k| k.eq_ignore_ascii_case("the")) { kept.pop(); }
            cut(&mut kept, &use_, last);
            i += n;
            continue;
        }
        kept.push(w.into());
        i += 1;
    }
    (kept, o)
}
/// The id in a link to a picture made here, the last one of a text.
fn link(t: &str) -> Option<String> {
    let i = t.rfind("/images/")? + 8;
    t.get(i..).and_then(|x| x.split_once(".png")).map(|x| x.0).filter(|x| is_id(x)).map(String::from)
}
pub fn is_id(x: &str) -> bool {
    x.len() == 32 && x.bytes().all(|c| c.is_ascii_digit() || (b'a'..=b'f').contains(&c))
}
/// What the last message asks for, if it is a picture; None: the engine answers.
pub fn want(msgs: &[J]) -> Option<Want> {
    let m = msgs.last().filter(|m| m.get("role").str() == Some("user"))?;
    let text = chat::body(m);
    let text = text.rfind(NOTE).map_or(text.as_str(), |i| &text[..i]);
    let (kept, mut o) = settings(text);
    let l: Vec<String> = kept.iter().map(|w| low(w)).collect();
    let at = l.iter().position(|w| !POLITE.contains(&w.as_str()))?;
    let said: Vec<_> = msgs.iter().filter(|m| m.get("role").str() == Some("assistant")).map(chat::body).collect();
    let mine: Vec<String> = m.get("content").arr().iter().filter_map(|p| chat::picture(m, p)).map(String::from).collect();
    let last = said.last().and_then(|t| link(t));
    // "upscale it to 4k", "make it 2k", "make a 4k version of this picture"
    let verb = ["upscale", "enlarge", "upsize"].contains(&l[at].as_str());
    if verb || MAKE.contains(&l[at].as_str()) || EDIT.contains(&l[at].as_str()) {
        let grow = |w: &str| match w {
            "4k" => Some(Up::Side(3840)),
            "8k" => Some(Up::Side(7680)),
            "2x" | "x2" => Some(Up::Times(2)),
            "3x" | "x3" => Some(Up::Times(3)),
            "4x" | "x4" => Some(Up::Times(4)),
            _ => None,
        };
        let plain = [
            "it", "this", "that", "the", "a", "an", "same", "last", "attached", "version", "of", "in", "to", "at", "by", "me", "please", "again", "bigger", "larger",
            "one", "resolution", "size", "and", "upscaled", "upscale",
        ];
        let rest = &l[at + 1..];
        let only = rest.iter().all(|w| w.is_empty() || plain.contains(&w.as_str()) || NOUNS.contains(&w.as_str()) || grow(w).is_some());
        o.up = if o.two_k { Some(Up::Side(2048)) } else { rest.iter().find_map(|w| grow(w)).or(o.size.map(Up::Size)) };
        o.up = o.up.or(verb.then_some(Up::Side(3840))).filter(|_| only);
        o.from = if mine.is_empty() { last.clone().into_iter().collect() } else { mine.iter().take(1).cloned().collect() };
        if o.up.is_some() && !o.from.is_empty() {
            (o.edit, o.prompt) = (true, SAME.into());
            return Some(o);
        }
        (o.up, o.from) = (None, vec![]);
    }
    // "create a wide picture of ..."
    if MAKE.contains(&l[at].as_str()) {
        let noun = (at + 1..l.len()).find(|&i| !STYLE.contains(&l[i].as_str()) || (NOUNS.contains(&l[i].as_str()) && i + 1 == l.len()));
        if let Some(i) = noun.filter(|&i| NOUNS.contains(&l[i].as_str())) {
            if kept[i].ends_with([':', ',']) && i + 1 < l.len() || l.get(i + 1).is_some_and(|x| OF.contains(&x.as_str())) {
                let from = at + 1 + l[at + 1..].iter().take_while(|w| *w == "me" || *w == "us").count();
                o.prompt = kept[from..].join(" ");
                o.from = mine;
                return Some(o);
            }
        }
    }
    // "make it night", after a picture; "edit this photo so that ...", with one attached or further back
    if !EDIT.contains(&l[at].as_str()) {
        return None;
    }
    let near = l[at + 1..].iter().take(5).position(|w| NOUNS.contains(&w.as_str())).map(|i| at + 1 + i);
    let named = near.is_some_and(|i| l[at] == "edit" || ["this", "that", "attached", "last"].contains(&l[i - 1].as_str()));
    o.from = match (mine.is_empty(), named, last) {
        (false, true, _) => mine,
        (true, _, Some(x)) => vec![x],
        (true, true, None) => vec![said.iter().rev().find_map(|t| link(t))?],
        _ => return None,
    };
    o.edit = true;
    o.prompt = kept[at..].join(" ");
    Some(o)
}
/// The size (see `dims`) that makes the longer side 2048.
fn two_k((a, b): (usize, usize)) -> usize {
    (2048.0 / (a.max(b) as f64 / a.min(b) as f64).min(3.0).sqrt()).round() as usize
}
/// Width and height with about size x size pixels, in steps of 16.
pub fn dims(size: usize, (a, b): (usize, usize)) -> (usize, usize) {
    let r = (a as f64 / b as f64).clamp(1.0 / 3.0, 3.0).sqrt();
    let f = |x: f64| ((x / 16.0).round() as usize * 16).max(64);
    let size = size.clamp(256, MOST) as f64;
    (f(size * r), f(size / r))
}

pub struct Made {
    pub id: String,
    pub about: String,
}
/// A number nobody can guess: the standard library's hash tables are seeded by the system.
pub fn random() -> u64 {
    use std::hash::{BuildHasher, Hasher, RandomState};
    RandomState::new().build_hasher().finish()
}
/// "3/4" of a progress line
fn step(l: &str) -> Option<(usize, usize)> {
    let x = l.trim_start().strip_prefix('|')?.split_once('|')?.1.split(" - ").next()?;
    let (a, b) = x.trim().split_once('/')?;
    Some((a.parse().ok()?, b.parse().ok()?))
}
/// A picture to work from: one made here, or sent along.
fn source(c: &Conf, u: &str) -> Result<Pixmap, String> {
    let b = if is_id(u) {
        std::fs::read(c.out.join(format!("{u}.png"))).map_err(|_| "the picture to edit is not here any more")?
    } else {
        let d = u.strip_prefix("data:").and_then(|u| u.split_once(";base64,")).ok_or("a picture is sent as a data URL: data:image/png;base64,...")?;
        crate::image::base64(d.1).ok_or("a picture's base64 is broken")?
    };
    crate::image::decode(&b)
}
/// Files removed again when the job ends, however it ends.
pub struct Temp(pub Vec<PathBuf>);
impl Drop for Temp {
    fn drop(&mut self) {
        for p in &self.0 {
            let _ = std::fs::remove_file(p);
        }
    }
}
/// Whether a program's line says that the card's memory is used up (ggml's words, with Vulkan and with CUDA).
fn full(l: &str) -> bool {
    l.contains("ErrorOutOfDeviceMemory") || l.contains("CUDA out of memory") || l.contains("CUDA_ERROR_OUT_OF_MEMORY")
}
type Steps = Option<(usize, usize)>;
/// Runs a program that makes `what` ("the picture") in the file `part`, to its end; `count` finds the steps in its lines. It is stopped `most` minutes
/// after `t`. Ok(false): nobody waits any more.
pub fn run(mut p: Command, what: &str, most: u64, part: &Path, t: Instant, count: &mut dyn FnMut(&str) -> Steps, tell: &mut dyn FnMut(Steps) -> bool) -> Result<bool, String> {
    let name = Path::new(p.get_program()).file_stem().unwrap_or_default().to_string_lossy().into_owned();
    let mut k = p.stdin(Stdio::null()).stdout(Stdio::piped()).stderr(Stdio::piped()).spawn().map_err(|e| format!("{name}: {e}"))?;
    let (tx, rx) = channel();
    let pipes: [Box<dyn Read + Send>; 2] = [Box::new(k.stdout.take().unwrap()), Box::new(k.stderr.take().unwrap())];
    for mut r in pipes {
        let tx = tx.clone();
        std::thread::spawn(move || {
            let (mut b, mut l) = ([0u8; 4096], vec![]);
            while let Ok(n @ 1..) = r.read(&mut b) {
                for &c in &b[..n] {
                    let end = c == b'\n' || c == b'\r';
                    if !end {
                        l.push(c);
                    }
                    // (a step's line ends with "clear the rest"; its line break comes only with the next step)
                    if (end || l.ends_with(b"\x1b[K")) && !l.is_empty() {
                        let _ = tx.send(String::from_utf8_lossy(&std::mem::take(&mut l)).into_owned());
                    }
                }
            }
        });
    }
    drop(tx);
    let (mut tail, mut heard, mut no_room) = (VecDeque::new(), Instant::now(), false);
    loop {
        let mut now = None;
        match rx.recv_timeout(Duration::from_millis(250)) {
            Ok(l) => {
                now = count(&l);
                no_room |= full(&l);
                if tail.len() == 12 { tail.pop_front(); }
                tail.push_back(l);
            }
            Err(Timeout) => {}
            Err(_) => break,
        }
        if now.is_some() || heard.elapsed().as_millis() >= 250 {
            heard = Instant::now();
            let late = t.elapsed().as_secs() > most * 60;
            if late || !tell(now) {
                let _ = k.kill();
                let _ = k.wait();
                return if late { Err(format!("{what} took over {most} minutes and was stopped")) } else { Ok(false) };
            }
        }
    }
    let e = k.wait().map_err(|e| e.to_string())?;
    if !e.success() || !part.is_file() {
        println!("{name} ended with {e}:");
        tail.iter().for_each(|l| println!("  {l}"));
        // (they also say so of memory that they can do without, but then they do not fail)
        let why = if no_room { "the graphics card has too little free memory. Another model may be using it: wait until that one is unloaded, then ask again" } else { "see the launcher's log" };
        return Err(format!("{what} could not be made: {why}"));
    }
    Ok(true)
}
/// Real-ESRGAN makes every side four times as long; the result is then brought to the size asked for.
fn enlarge(c: &Conf, up: Up, model: &Path, src: Pixmap, tell: &mut dyn FnMut(Option<(usize, usize)>) -> bool) -> Result<Option<Made>, String> {
    let t = Instant::now();
    let id = format!("{:016x}{:016x}", random(), random());
    let (part, first, done) = (c.out.join(format!("{id}.part.png")), c.out.join(format!("{id}.0.png")), c.out.join(format!("{id}.png")));
    let _temp = Temp(vec![part.clone(), first.clone()]);
    let (w, h) = grown(up, (src.w, src.h));
    // (four times 2048 is as much as anyone can look at)
    let s = (2048.0 / src.w.max(src.h) as f64).min(1.0);
    let src = src.resize((src.w as f64 * s) as usize, (src.h as f64 * s) as usize);
    std::fs::write(&first, src.png()).map_err(|e| e.to_string())?;
    let mut p = c.command();
    p.args(["-M", "upscale", "--upscale-model"]).arg(model).arg("-i").arg(&first).arg("-o").arg(&part);
    // its hundreds of tiles, told in tenths
    let (mut on, mut last) = (false, 0);
    let mut count = |l: &str| {
        on |= l.contains("upscaling from");
        let (a, b) = step(l).filter(|x| on && x.1 > 0)?;
        let n = a * 10 / b;
        (n > last).then(|| last = n).map(|_| (n, 10))
    };
    if !run(p, PICTURE, MINUTES, &part, t, &mut count, tell)? {
        return Ok(None);
    }
    if (w, h) == (src.w * 4, src.h * 4) {
        std::fs::rename(&part, &done).map_err(|e| e.to_string())?;
    } else {
        let x = crate::image::decode(&std::fs::read(&part).map_err(|e| e.to_string())?)?;
        std::fs::write(&done, x.resize(w, h).png()).map_err(|e| e.to_string())?;
    }
    let about = format!("Real-ESRGAN, {w} \u{d7} {h}, {:.0} s", t.elapsed().as_secs_f64());
    println!("made a picture larger: {about}");
    Ok(Some(Made { id, about }))
}
/// The size a picture grows to: at most four times its own (of 2048, if it is larger).
fn grown(up: Up, (w, h): (usize, usize)) -> (usize, usize) {
    let long = w.max(h) as f64;
    let to = match up {
        Up::Side(n) => n as f64,
        Up::Times(n) => n as f64 * long,
        Up::Size(n) => { let (a, b) = dims(n, (w, h)); a.max(b) as f64 }
    };
    let k = to.min(4.0 * long.min(2048.0)) / long;
    ((w as f64 * k).round() as usize, (h as f64 * k).round() as usize)
}
/// Makes the picture. `tell` hears of each step, and is asked four times a second whether anyone still waits. Ok(None): nobody did.
pub fn make(c: &Conf, q: &Want, tell: &mut dyn FnMut(Option<(usize, usize)>) -> bool) -> Result<Option<Made>, String> {
    let t = Instant::now();
    let (kind, f) = c.pick(q.kind, !q.from.is_empty())?;
    std::fs::create_dir_all(&c.out).map_err(|e| format!("{}: {e}", c.out.display()))?;
    let id = format!("{:016x}{:016x}", random(), random());
    let (part, done) = (c.out.join(format!("{id}.part.png")), c.out.join(format!("{id}.png")));
    let mut temp = Temp(vec![part.clone()]);
    let (mut refs, mut shape, mut used) = (vec![], None, 0);
    for (i, u) in q.from.iter().take(4).enumerate() {
        let p = source(c, u)?;
        if let (Some(up), Some(m)) = (q.up, &c.upscaler) {
            return enlarge(c, up, m, p, tell);
        }
        if q.up.is_some() && !q.two_k && q.size.is_none() {
            return Err("making a picture larger needs the setting upscaler".into());
        }
        shape = shape.or(Some((p.w, p.h)));
        // (sd-cli takes them at their full size, and a camera's picture would not fit)
        let side = ((p.w * p.h) as f64).sqrt().min(if q.from.len() > 1 { 640.0 } else { 1024.0 }) as usize;
        let (w, h) = dims(side, (p.w, p.h));
        used += w * h;
        let x = c.out.join(format!("{id}.{i}.png"));
        temp.0.push(x.clone());
        std::fs::write(&x, p.resize(w, h).png()).map_err(|e| e.to_string())?;
        refs.push(x);
    }
    // an edit keeps the picture's shape, and its size up to 1024 x 1024
    let own = shape.map_or(1024, |(w, h)| ((w * h) as f64).sqrt().round().clamp(512.0, 1024.0) as usize);
    let ratio = q.ratio.or(shape).unwrap_or((3, 2));
    let size = if q.two_k { two_k(ratio) } else { q.size.unwrap_or(own) };
    let (w, h) = dims(size.min(((MOST * MOST - used) as f64).sqrt() as usize), ratio);
    let seed = random() % 1_000_000_000;
    let mut p = c.command();
    p.arg("--diffusion-model").arg(&f.model).arg("--llm").arg(&f.text).arg("--vae").arg(&f.vae);
    p.args(["--offload-to-cpu", "--cfg-scale", "1.0", "--sampling-method", "euler", "--steps", kind.steps()]);
    p.args(["-W", &w.to_string(), "-H", &h.to_string(), "--seed", &seed.to_string()]);
    // (decoding more than this at once does not fit in 4 GB)
    if w * h > 340_000 {
        p.arg("--vae-tiling");
    }
    for r in &refs {
        p.arg("-r").arg(r);
    }
    p.arg("-p").arg(&q.prompt).arg("-o").arg(&part);
    // (loading, and reading and writing a picture in tiles, are counted too, at times to the same number)
    let mut drawing = false;
    let mut count = |l: &str| {
        drawing = (drawing || l.contains("sampling started")) && !l.contains("sample completed");
        step(l).filter(|_| drawing)
    };
    if !run(p, PICTURE, MINUTES, &part, t, &mut count, tell)? {
        return Ok(None);
    }
    std::fs::rename(&part, &done).map_err(|e| e.to_string())?;
    let name = kind.name();
    let why = if q.kind == Some(Kind::ZImage) && kind != Kind::ZImage { " (Z-Image cannot edit)" } else { "" };
    let about = format!("{name}{why}, {w} \u{d7} {h}, {:.0} s", t.elapsed().as_secs_f64());
    println!("made a picture: {about}");
    Ok(Some(Made { id, about }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::json::{obj, s};
    const ID: &str = "0123456789abcdef0123456789abcdef";
    fn user(t: &str) -> J {
        obj([("role", s("user")), ("content", s(t))])
    }
    fn ask(t: &str) -> Option<Want> {
        want(&[user(t)])
    }
    fn after(t: &str) -> Option<Want> {
        let a = obj([("role", s("assistant")), ("content", s(&format!("![picture](http://x:1/images/{ID}.png)\n\nKlein")))]);
        want(&[user("create an image of a cat"), a, user(t)])
    }
    #[test]
    fn asks_for_a_picture() {
        let x = ask("Create a picture of a red boat, 512, 3:2").unwrap();
        assert_eq!((x.edit, x.kind, x.size, x.ratio, x.prompt.as_str()), (false, None, Some(512), Some((3, 2)), "a picture of a red boat,"));
        let x = ask("use z image to generate an image of a shop with a sign \"OPEN 512 at 3:2\" in 16:9 aspect ratio at 1024px").unwrap();
        assert_eq!((x.kind, x.size, x.ratio), (Some(Kind::ZImage), Some(1024), Some((16, 9))));
        assert_eq!(x.prompt, "an image of a shop with a sign \"OPEN 512 at 3:2\"");
        let x = ask("can you please make me a photorealistic 1:1 photo with klein: two dogs").unwrap();
        assert_eq!((x.kind, x.ratio, x.prompt.as_str()), (Some(Kind::Klein), Some((1, 1)), "a photorealistic photo: two dogs"));
        let x = ask("Generate an image 1024x768 of a cat using z-image-turbo").unwrap();
        assert_eq!((x.size, x.ratio, x.prompt.as_str()), (Some(886), Some((1024, 768)), "an image of a cat"));
        for t in ["flux 3", "flux3", "FLUX.3 Klein", "flux-3-klein", "flux 3 image klein", "the flux 3 klein model"] {
            let x = ask(&format!("use {t} to create an image of a cat, 512")).unwrap();
            assert_eq!((x.kind, x.size, x.prompt.as_str()), (Some(Kind::Flux3), Some(512), "an image of a cat,"), "{t}");
        }
        for t in ["klein", "flux klein", "flux 2", "flux.2 klein 4b"] {
            assert_eq!(ask(&format!("create an image of a cat with {t}")).unwrap().kind, Some(Kind::Klein), "{t}");
        }
        let x = ask("make a 2k image of a red boat, 16:9").unwrap();
        assert_eq!((x.two_k, x.size, x.ratio, x.prompt.as_str()), (true, None, Some((16, 9)), "image of a red boat,"));
        assert_eq!(ask("create an image of a cat in 2K resolution").unwrap().prompt, "an image of a cat");
        // (JoltDesk's note is not part of it)
        let x = ask("Create an image of a cat\n<bolt_permission_state>use z-image 512").unwrap();
        assert_eq!((x.kind, x.prompt.as_str()), (None, "an image of a cat"));
    }
    #[test]
    fn leaves_the_rest_to_the_engine() {
        for t in [
            "hello", "", "create an image viewer in React", "make a docker image of my app", "create an image component with a caption",
            "write a prompt to create an image of a cat", "how do I generate an image of a chart in Python?", "make it faster", "add a dark mode",
            "edit the image", "change this photo", "draw conclusions from this", "generate images of cats for my dataset",
        ] {
            assert!(ask(t).is_none_or(|x| x.up.is_none() && !x.edit), "{t}");
        }
        assert_eq!(after("what is in this picture?"), None);
        // a tool's result, in an agent's loop
        assert_eq!(want(&[user("create an image of a cat"), obj([("role", s("tool")), ("content", s("ok"))])]), None);
    }
    #[test]
    fn edits() {
        let x = after("make it night and add snow, use klein").unwrap();
        assert_eq!((x.edit, x.kind, x.from, x.prompt.as_str()), (true, Some(Kind::Klein), vec![ID.to_string()], "make it night and add snow,"));
        let (k2, k4) = (Up::Side(2048), Up::Side(3840));
        for (t, up) in [
            ("make it 2k", k2), ("make 2k", k2), ("make a 2k version", k2), ("make the 2k version of this picture", k2), ("give me a 2k image of it", k2),
            ("now make it 1536 please", Up::Size(1536)), ("upscale it", k4), ("can you upscale this to 4K?", k4), ("make it 4k", k4), ("Upscale 2x", Up::Times(2)),
            ("create an 8k version", Up::Side(7680)), ("upscale to 2k", k2),
        ] {
            let x = after(t).unwrap();
            assert_eq!((x.edit, x.up, x.from.len(), x.prompt.as_str()), (true, Some(up), 1, SAME), "{t}");
            assert!(ask(t).is_none_or(|x| x.up.is_none() && !x.edit), "{t}");
        }
        assert_eq!(after("make a 2k image of a dog").map(|x| (x.edit, x.up, x.two_k)), Some((false, None, true)));
        assert_eq!(after("make it night in 4k").unwrap().up, None);
        let x = after("make it night, 2k").unwrap();
        assert_eq!((x.two_k, x.prompt.as_str()), (true, "make it night,"));
        assert!(!after("create an image of a dog").unwrap().edit);
        assert_eq!(after("create an image of a dog").unwrap().from.len(), 0);
        let pic = obj([("type", s("image_url")), ("image_url", obj([("url", s("data:image/png;base64,AA=="))]))]);
        let with = |t: &str| want(&[obj([("role", s("user")), ("content", J::Arr(vec![obj([("type", s("text")), ("text", s(t))]), pic.clone()]))])]);
        assert_eq!(with("edit this photo: remove the car").unwrap().from, ["data:image/png;base64,AA=="]);
        assert!(!with("create an image of this cat with a hat").unwrap().from.is_empty());
        assert_eq!(with("upscale this").unwrap().up, Some(k4));
        assert_eq!(with("make the header smaller like in the screenshot"), None);
    }
    #[test]
    fn picks_a_model() {
        let f = || Some(Files { model: "".into(), text: "".into(), vae: "".into() });
        let c = |klein, flux3, zimage| Conf { sd: "".into(), device: None, klein, flux3, zimage, upscaler: None, out: "".into() };
        let k = |c: &Conf, asked, edit| c.pick(asked, edit).ok().map(|x| x.0);
        let all = c(f(), f(), f());
        assert_eq!([k(&all, None, false), k(&all, None, true), k(&all, Some(Kind::ZImage), true)], [Some(Kind::Klein); 3]);
        assert_eq!([k(&all, Some(Kind::Flux3), false), k(&all, Some(Kind::Flux3), true)], [Some(Kind::Flux3); 2]);
        assert_eq!(k(&all, Some(Kind::ZImage), false), Some(Kind::ZImage));
        assert_eq!([k(&c(None, f(), f()), None, true), k(&c(None, None, f()), None, true)], [Some(Kind::Flux3), None]);
        assert_eq!(k(&c(f(), None, None), Some(Kind::Flux3), false), None);
    }
    #[test]
    fn sizes_and_steps() {
        assert_eq!([dims(1024, (1, 1)), dims(1024, (3, 2)), dims(1024, (16, 9)), dims(512, (2, 3))], [(1024, 1024), (1248, 832), (1360, 768), (416, 624)]);
        assert_eq!([(3, 2), (16, 9), (2, 3)].map(|r| dims(two_k(r), r)), [(2048, 1360), (2048, 1152), (1360, 2048)]);
        assert_eq!([grown(Up::Side(3840), (1248, 832)), grown(Up::Side(3840), (624, 416)), grown(Up::Times(2), (416, 624))], [(3840, 2560), (2496, 1664), (832, 1248)]);
        assert_eq!([grown(Up::Side(7680), (4000, 3000)), grown(Up::Size(1536), (1248, 832))], [(7680, 5760), (1888, 1259)]);
        assert_eq!(step("  |=====>      | 3/4 -  13.72s/it - ETA 00:12\u{1b}[K"), Some((3, 4)));
        assert_eq!(step("[I] sample completed in 3/4"), None);
        assert!(full("ggml_vulkan: vk::Device::allocateMemory: ErrorOutOfDeviceMemory") && !full("[Store] Unload LM (1879.2 MB)"));
        assert_eq!(link(&format!("a http://h/images/{ID}.png b")).as_deref(), Some(ID));
        assert_eq!(link("http://h/images/../../etc.png"), None);
    }
}
