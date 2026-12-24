//! Songs through the launcher: a chat message that asks for one ("make a song about ...") is answered by acestep.cpp's `ace-lm` (which plans
//! the music) and `ace-synth` (which makes the sound). The engine writes the words and the style first, unless they are in the message or
//! nobody is to sing: ACE-Step's own planner writes about something else, at times in another language.
use crate::chat::{self, NOTE};
use crate::json::{J, obj, s};
use crate::paint::{self, Made, Temp, random, run};
use std::path::PathBuf;
use std::process::Command;
use std::time::Instant;

pub struct Conf {
    /// the folder with ACE-Step's four .gguf files
    pub models: PathBuf,
    /// the folder with the programs ace-lm and ace-synth
    pub ace: PathBuf,
    /// ggml's name for the card (Vulkan1); none: their own choice
    pub device: Option<String>,
    /// where the songs are kept
    pub out: PathBuf,
}
impl Conf {
    /// Whether all is there.
    pub fn check(&self) -> Result<(), String> {
        for p in ["ace-lm", "ace-synth"] {
            if !self.program(p).is_file() { return Err(format!("no program at {}", self.program(p).display())) }
        }
        let d = std::fs::read_dir(&self.models).map_err(|e| format!("{}: {e}", self.models.display()))?;
        let n = d.flatten().filter(|e| e.path().extension().is_some_and(|x| x == "gguf")).count();
        if n < 4 { Err(format!("{}: ACE-Step has four .gguf files (planner, text encoder, transformer, decoder), and {n} are there", self.models.display())) } else { Ok(()) }
    }
    fn program(&self, p: &str) -> PathBuf {
        self.ace.join(format!("{p}{}", std::env::consts::EXE_SUFFIX))
    }
    fn command(&self, p: &str, request: &std::path::Path) -> Command {
        let mut c = Command::new(self.program(p));
        c.env("LD_LIBRARY_PATH", &self.ace).arg("--models").arg(&self.models).arg("--request").arg(request);
        if let Some(d) = &self.device { c.arg("--device").arg(d); }
        c
    }
}

/// What a message asks for.
#[derive(Debug, PartialEq)]
pub struct Want {
    /// the message
    pub text: String,
    /// the words to sing, if they are in it
    pub lyrics: Option<String>,
    /// nobody sings
    pub plain: bool,
    /// seconds
    pub long: Option<usize>,
    /// the reply with the song that this one is to change
    pub from: Option<String>,
}
/// What the song is made from.
#[derive(Debug, PartialEq, Default)]
pub struct Sheet {
    pub title: String,
    pub style: String,
    pub language: String,
    pub bpm: usize,
    pub key: String,
    pub time: String,
    pub lyrics: String,
}
const PLAIN: &str = "[Instrumental]";
/// The shortest and the longest song, in seconds. (Four minutes take 3.0 GB of the card; longer ones were not tried.)
const LEAST: usize = 15;
const MOST: usize = 240;
const MINUTES: u64 = 20;
/// ("write a song" is not here: its words alone may be meant)
const MAKE: [&str; 9] = ["create", "generate", "make", "compose", "produce", "record", "sing", "play", "give"];
const POLITE: [&str; 18] =
    ["hey", "hi", "hello", "please", "can", "could", "would", "will", "you", "now", "ok", "okay", "then", "and", "so", "also", "qwen", "just"];
const NOUNS: [&str; 9] = ["song", "songs", "music", "instrumental", "tune", "jingle", "lullaby", "ballad", "melody"];
/// Words that may follow the noun and still belong to it.
const MORE: [&str; 4] = ["track", "piece", "loop", "please"];
/// What follows when a song is meant ("create a song player" is none).
const OF: [&str; 20] = [
    "about", "of", "for", "in", "with", "without", "from", "that", "which", "where", "to", "called", "titled", "named", "using", "sung", "like", "by", "on", "at",
];
/// What stands between "make" and "song" only when something else is made ("make a page with music for ...").
const LINKS: [&str; 24] = [
    "that", "which", "with", "for", "to", "of", "where", "from", "on", "by", "about", "using", "into", "play", "plays", "playing", "app", "page", "button", "function",
    "component", "script", "website", "table",
];
const EDIT: [&str; 14] = ["edit", "change", "make", "add", "remove", "replace", "turn", "put", "give", "rewrite", "extend", "shorten", "sing", "use"];

fn low(w: &str) -> String {
    w.trim_matches(|c: char| ",.;:!?()*\u{201c}\u{201d}\"'`".contains(c)).to_lowercase()
}
/// "90 seconds", "2-minute", "1:30", "3 min"
fn long(w: &[String]) -> Option<usize> {
    let unit = |u: &str| match u {
        "s" | "sec" | "secs" | "second" | "seconds" => Some(1.0),
        "m" | "min" | "mins" | "minute" | "minutes" => Some(60.0),
        _ => None,
    };
    // (up to "about": "a song about the last 5 minutes" says nothing of its length, but "about 2 minutes long" does)
    let end = w.iter().position(|x| x == "about").unwrap_or(w.len());
    (0..w.len()).find_map(|i| {
        let a = w[i].as_str();
        let n = a.find(|c: char| !c.is_ascii_digit() && c != '.').unwrap_or(a.len());
        let next = w.get(i + 1).map_or("", |x| x.as_str());
        let (x, used) = if let Some((m, sec)) = a.split_once(':') {
            let ok = sec.len() == 2 && m.len() < 3;
            (m.parse::<f64>().ok().zip(sec.parse::<f64>().ok()).filter(|x| ok && x.1 < 60.0).map(|(m, s)| m * 60.0 + s)?, 1)
        } else if let Some(u) = unit(a[n..].trim_start_matches('-')) {
            // ("a 90s song" is one of the nineties)
            if ["50s", "60s", "70s", "80s", "90s"].contains(&a) { return None }
            (a[..n].parse::<f64>().ok()? * u, 1)
        } else {
            (a.parse::<f64>().ok()? * unit(next)?, 2)
        };
        let after = w.get(i + used).map(|x| x.as_str());
        (i < end || i == end + 1 && after.is_none_or(|x| x == "long") || matches!(after, None | Some("long"))).then_some(x.round() as usize)
    })
}
/// Splits a message into what it asks for and the words to sing: what follows "Lyrics:", or begins with a line like "[Verse 1]".
fn split(t: &str) -> (&str, Option<String>) {
    let mut at = 0;
    for l in t.split_inclusive('\n') {
        let (x, lower) = (l.trim(), l.trim().to_lowercase());
        let tag = ["[verse", "[chorus", "[intro", "[hook", "[bridge", "[pre-chorus"].iter().any(|k| lower.starts_with(k));
        let named = lower.ends_with("lyrics:") || lower.ends_with("words:") || matches!(lower.as_str(), "lyrics" | "**lyrics**" | "# lyrics" | "## lyrics");
        let (head, rest) = if tag { (&t[..at], &t[at..]) } else if named { (&t[..at + l.find(x).unwrap_or(0) + x.len()], &t[at + l.len()..]) } else { (t, "") };
        if rest.trim().lines().filter(|l| !l.trim().is_empty()).count() > 1 {
            return (head.trim(), Some(rest.trim().trim_matches('`').trim().to_string()));
        }
        at += l.len();
    }
    (t, None)
}
/// Whether a reply holds a song made here.
fn made(t: &str) -> bool {
    t.rfind("/audio/").and_then(|i| t.get(i + 7..)?.split_once(".mp3")).is_some_and(|x| paint::is_id(x.0))
}
/// What the last message asks for, if it is a song; None: the engine answers.
pub fn want(msgs: &[J]) -> Option<Want> {
    let m = msgs.last().filter(|m| m.get("role").str() == Some("user"))?;
    let text = chat::body(m);
    let text = text.rfind(NOTE).map_or(text.as_str(), |i| &text[..i]).trim();
    let (head, lyrics) = split(text);
    let l: Vec<String> = head.split_whitespace().map(low).collect();
    let at = l.iter().position(|w| !POLITE.contains(&w.as_str()))?;
    let has = |v: &[&str]| l.iter().any(|w| v.contains(&w.as_str()));
    let none = l.windows(2).any(|w| matches!(w[0].as_str(), "no" | "without") && ["vocals", "vocal", "singing", "lyrics", "words", "voice", "voices", "singer"].contains(&w[1].as_str()));
    let o = |plain: bool, from| Want { text: head.into(), lyrics: lyrics.clone(), plain: plain && lyrics.is_none(), long: long(&l), from };
    if MAKE.contains(&l[at].as_str()) {
        let mut i = at + 1;
        while l.get(i).is_some_and(|w| w == "me" || w == "us") { i += 1; }
        let first = l.get(i).map_or("", |w| w.as_str());
        let noun = (i..l.len().min(i + 9)).find(|&j| NOUNS.contains(&l[j].as_str()) || LINKS.contains(&l[j].as_str())).filter(|&j| NOUNS.contains(&l[j].as_str()));
        if let Some(mut j) = noun.filter(|&j| j == i || ["a", "an", "some", "another", "one", "new", "my", "our"].contains(&first) || l[j] == "music") {
            let what = l[j].clone();
            // "instrumental music", "a song track"
            while l.get(j + 1).is_some_and(|w| NOUNS.contains(&w.as_str()) || MORE.contains(&w.as_str())) { j += 1; }
            let mark = head.split_whitespace().nth(j).is_some_and(|w| w.ends_with([':', ',', '.', '!', '?']));
            let the = ["the", "this", "that"].contains(&first);
            // ("play music" is for a player, "sing a song" is for nobody else)
            let clear = l[at] != "play" || lyrics.is_some() || l.get(j + 1).is_some_and(|w| w == "about");
            if !the && clear && (mark || lyrics.is_some() || l.get(j + 1).is_none_or(|w| OF.contains(&w.as_str()) || long(&l[j + 1..]).is_some() && w.starts_with(|c: char| c.is_ascii_digit()))) {
                let sung = has(&["lyrics", "vocals", "vocal", "singer", "singing", "sung", "voice", "sings", "words", "song", "songs"]);
                let quiet = none || has(&["instrumental"]) || !sung && ["music", "tune", "melody"].contains(&what.as_str());
                return Some(o(quiet, None));
            }
        }
    }
    // "make it slower", right after a song
    let last = msgs.iter().rev().find(|m| m.get("role").str() == Some("assistant")).map(chat::body).filter(|t| made(t))?;
    (EDIT.contains(&l[at].as_str()) && msgs.iter().all(|m| m.get("role").str() != Some("tool"))).then(|| o(none || has(&["instrumental"]), Some(last)))
}
impl Want {
    /// Whether the engine has to write the words or the style.
    pub fn writes(&self) -> bool {
        self.from.is_some() || !self.plain && self.lyrics.is_none()
    }
    /// The request for it, to the engine's own address.
    pub fn ask(&self) -> J {
        // (asked for a number of lines, the model writes twice as many; it keeps to parts that are named)
        let parts = ["[Verse 1]", "[Chorus]", "[Verse 2]", "[Chorus]", "[Bridge]", "[Chorus]", "[Verse 3]", "[Chorus]", "[Outro]"];
        let n = self.long.map_or(6, |n| (n.clamp(LEAST, MOST).saturating_sub(10) + 10) / 20).clamp(1, parts.len());
        let parts = parts[..n].join(", ");
        let how = format!(
            "You write songs for a music model. Reply with these lines and nothing else:\n\
             Title: a short title\n\
             Style: one sentence in English for the music model: genre, mood, the singer's voice, four or five instruments, how it is recorded\n\
             Language: the two-letter code of the language of the lyrics (en, hi, es, ...)\n\
             Tempo: beats per minute, a number\n\
             Key: like G major or A minor\n\
             Beats: beats in a bar, 4 for most songs, 3 for a waltz\n\
             Lyrics:\n\
             [Verse 1]\n\
             ...\n\n\
             The lyrics are only words to be sung, in exactly these parts, each under its tag: {parts}. Every part has four lines of at most eight words that \
             scan and rhyme; write a repeated chorus out again. Use the language asked for, else that of the request. If no one is to sing, the lyrics are the one line {PLAIN}. \
             Never name a real singer or band in the style: describe the sound instead."
        );
        let ask = match &self.from {
            Some(t) => {
                let new = self.lyrics.as_ref().map_or(String::new(), |l| format!("\n{l}"));
                // (told to keep the rest, it keeps every line, and a minute has no room for forty)
                let keep = match self.long {
                    Some(_) => format!("Cut or extend its lyrics to exactly these parts of four lines each, and drop all other lines: {parts}."),
                    None => "Keep the rest as it is, with the same parts and lines unless the change is about them.".into(),
                };
                format!("This is the last song:\n\n{}\n\nWrite it again with this change: {}{new}\n\n{keep}", song_of(t), self.text)
            }
            None => format!("The request: {}", self.text),
        };
        let m = |r: &str, t: &str| obj([("role", s(r)), ("content", s(t))]);
        obj([
            ("messages", J::Arr(vec![m("system", &how), m("user", &ask)])),
            ("max_tokens", J::Num(1600.0)),
            ("temperature", J::Num(0.8)),
            ("reasoning_effort", s("none")),
            ("chat_template_kwargs", obj([("enable_thinking", J::Bool(false))])),
        ])
    }
    /// The song from the engine's reply, or from the message alone.
    pub fn sheet(&self, reply: &str) -> Result<Sheet, String> {
        if !self.writes() {
            let lyrics = self.lyrics.clone().unwrap_or(PLAIN.into());
            return Ok(Sheet { style: self.text.clone(), lyrics, ..Sheet::default() });
        }
        let (mut o, mut rest) = (Sheet::default(), None);
        let mut at = 0;
        for l in reply.split_inclusive('\n') {
            at += l.len();
            let Some((k, v)) = l.split_once(':') else { continue };
            let v = v.trim().trim_matches('*').trim();
            match k.trim().trim_matches(['*', '#', ' ']).to_lowercase().as_str() {
                "title" => o.title = v.trim_matches('"').into(),
                "style" => o.style = v.into(),
                "language" => o.language = v.to_lowercase(),
                "tempo" => o.bpm = v.split_whitespace().next().and_then(|x| x.parse().ok()).filter(|x| (40..=220).contains(x)).unwrap_or(0),
                "key" => o.key = v.into(),
                "beats" => o.time = v.into(),
                "lyrics" => {
                    rest = Some(format!("{v}\n{}", &reply[at..]));
                    break;
                }
                _ => {}
            }
        }
        // (a wrong word here would only confuse the planner, which can choose for itself)
        if o.language.len() != 2 || !o.language.bytes().all(|c| c.is_ascii_lowercase()) { o.language.clear() }
        let (note, mode) = o.key.split_once(' ').unwrap_or(("", ""));
        let good = matches!(note.as_bytes(), [b'A'..=b'G'] | [b'A'..=b'G', b'#' | b'b']) && matches!(mode, "major" | "minor");
        if !good { o.key.clear() }
        if !["2", "3", "4", "6"].contains(&o.time.as_str()) { o.time.clear() }
        o.lyrics = rest.unwrap_or_default().trim().trim_matches('`').trim().to_string();
        if self.plain { o.lyrics = PLAIN.into() }
        if o.lyrics.is_empty() || o.style.is_empty() { return Err("the model wrote no usable lyrics: ask again, or send the lyrics yourself after a line \"Lyrics:\"".into()) }
        Ok(o)
    }
    /// How long the song is to be: as asked, else as its words need.
    fn seconds(&self, lyrics: &str) -> usize {
        let sung = lyrics.lines().filter(|l| !l.trim().is_empty() && !l.trim().starts_with('[')).count();
        self.long.unwrap_or(if sung == 0 { 120 } else { (sung * 5 + 10).max(45) }).clamp(LEAST, MOST)
    }
}
/// A reply without its link: the style and the words.
fn song_of(t: &str) -> String {
    t.lines().filter(|l| !l.contains("/audio/")).map(|l| l.trim_end().trim_end_matches('\\')).collect::<Vec<_>>().join("\n").trim().to_string()
}
/// Where a song stands: how much of the work is done, from a line of the two programs. (Shares as measured on a T2000, of 90 s and of 240 s.)
fn part(l: &str, codes: usize) -> Option<f64> {
    if let Some(x) = l.strip_prefix("[LM-Phase2] Step ") {
        return Some(0.05 + 0.2 * (x.split(',').next()?.parse::<f64>().ok()? / codes as f64).min(1.0));
    }
    if let Some(x) = l.strip_prefix("[DiT] Step ") {
        let (a, b) = x.split(' ').next()?.split_once('/')?;
        return Some(0.35 + 0.35 * a.parse::<f64>().ok()? / b.parse::<f64>().ok().filter(|b| *b > 0.0)?);
    }
    l.starts_with("[MP3] Encoding").then_some(0.95)
}
/// Its steps, as the picture's: tenths of the work.
const STEPS: usize = 10;
/// Makes the song; the planner may fill out its style. `tell` hears "step, of, seconds left", and is asked four times a second whether anyone still waits. Ok(None): nobody did.
pub fn make(c: &Conf, q: &Want, o: &mut Sheet, tell: &mut dyn FnMut(Option<(usize, usize, f64)>) -> bool) -> Result<Option<Made>, String> {
    let t = Instant::now();
    std::fs::create_dir_all(&c.out).map_err(|e| format!("{}: {e}", c.out.display()))?;
    let id = format!("{:016x}{:016x}", random(), random());
    let at = |x: &str| c.out.join(format!("{id}{x}"));
    // (each program adds a number to the name of what it reads)
    let (first, plan, sound) = (at(".json"), at("0.json"), at("00.mp3"));
    let _temp = Temp(vec![first.clone(), plan.clone(), sound.clone()]);
    let n = q.seconds(&o.lyrics);
    let mut j = vec![
        ("caption", s(&o.style)),
        ("lyrics", s(&o.lyrics)),
        ("duration", J::Num(n as f64)),
        ("seed", J::Num((random() % 1_000_000_000) as f64)),
        // the engine's style stays as it is; a short message is better filled out
        ("use_cot_caption", J::Bool(!q.writes())),
        ("output_format", s("mp3")),
        ("mp3_bitrate", J::Num(192.0)),
    ];
    if o.bpm > 0 { j.push(("bpm", J::Num(o.bpm as f64))) }
    for (k, v) in [("vocal_language", &o.language), ("keyscale", &o.key), ("timesignature", &o.time)] {
        if !v.is_empty() { j.push((k, s(v))) }
    }
    let j = J::Obj(j.into_iter().map(|(k, v)| (k.to_string(), v)).collect());
    std::fs::write(&first, j.text(false)).map_err(|e| e.to_string())?;
    let mut last = 0;
    let mut both = |p: Command, end: &std::path::Path| {
        // (the steps are counted here, since the two programs' lines are one scale)
        let new = std::cell::Cell::new(None);
        let mut count = |l: &str| {
            let f = part(l, n * 5)?;
            new.set(Some(f));
            Some((0, 0))
        };
        run(p, "the song", MINUTES, end, t, &mut count, &mut |_| {
            let Some(f) = new.take() else { return tell(None) };
            let k = (f * STEPS as f64) as usize;
            if k <= last { return tell(None) }
            last = k;
            tell(Some((k, STEPS, t.elapsed().as_secs_f64() * (1.0 - f) / f)))
        })
    };
    let mut p = c.command("ace-lm", &first);
    // (its room for 8,192 tokens would take 0.9 GB more of the card, and four minutes are 1,200)
    p.args(["--max-seq", "4096"]);
    if !both(p, &plan)? { return Ok(None) }
    // (what was left to the planner)
    if let Some(j) = std::fs::read_to_string(&plan).ok().and_then(|t| J::parse(&t)) {
        if let Some(x) = j.get("caption").str().filter(|x| !x.trim().is_empty()) { o.style = x.split_whitespace().collect::<Vec<_>>().join(" ") }
        if let Some(x) = j.get("bpm").num() { o.bpm = x as usize }
        if let Some(x) = j.get("keyscale").str() { o.key = x.into() }
    }
    let mut p = c.command("ace-synth", &plan);
    p.args(["--vae-chunk", "512"]);
    if !both(p, &sound)? { return Ok(None) }
    std::fs::rename(&sound, at(".mp3")).map_err(|e| e.to_string())?;
    let about = format!("ACE-Step 1.5, {}:{:02}, {:.0} s", n / 60, n % 60, t.elapsed().as_secs_f64());
    println!("made a song: {about}");
    Ok(Some(Made { id, about }))
}
/// The reply's text: the link, what made it, and the words (which a later "make it slower" starts from).
pub fn reply(at: &str, m: &Made, o: &Sheet) -> String {
    let mut t = format!("[song]({at}/audio/{}.mp3)\n\n{}", m.id, m.about);
    if !o.title.is_empty() { t += &format!("\n\n**{}**", o.title) }
    t += &format!("\n\nStyle: {}", o.style);
    if o.bpm > 0 { t += &format!("\n\nTempo: {}{}", o.bpm, if o.key.is_empty() { String::new() } else { format!(", {}", o.key) }) }
    if o.lyrics != PLAIN {
        // (two spaces keep each line on its own in Markdown)
        t += "\n\n";
        t += &o.lyrics.lines().map(|l| if l.trim().is_empty() { String::new() } else { format!("{}  ", l.trim()) }).collect::<Vec<_>>().join("\n");
    }
    t.trim_end().to_string()
}

#[cfg(test)]
mod tests {
    use super::*;
    const ID: &str = "0123456789abcdef0123456789abcdef";
    fn user(t: &str) -> J {
        obj([("role", s("user")), ("content", s(t))])
    }
    fn ask(t: &str) -> Option<Want> {
        want(&[user(t)])
    }
    fn after(t: &str) -> Option<Want> {
        let a = format!("[song](http://x:1/audio/{ID}.mp3)\n\nACE-Step 1.5, 1:30, 57 s\n\n**Home**\n\nStyle: slow folk\n\n[Verse 1]  \nSnow  ");
        want(&[user("make a song about snow"), obj([("role", s("assistant")), ("content", s(&a))]), user(t)])
    }
    #[test]
    fn asks_for_a_song() {
        for t in [
            "make a song about snow", "Can you make me a sad country song about losing a truck?", "create an upbeat and happy pop song for my sister's birthday", "sing me a song",
            "generate a 90s Bollywood style song in Hindi about rain", "compose a lullaby", "Please make another song, about the sea", "sing a song about cats",
            "make a 2 minute song about cats", "create a song: a duet of two robots", "make me a birthday song with a female singer",
            "make a song about cats\n<bolt_permission_state>no vocals",
        ] {
            let x = ask(t).unwrap_or_else(|| panic!("{t}"));
            assert!(!x.plain && x.lyrics.is_none() && x.from.is_none() && x.writes(), "{t}");
        }
        for t in ["make some relaxing music", "create an instrumental about the sea", "generate lofi music for studying, 3 minutes", "make a song without vocals", "compose a piano tune", "make a song with no lyrics about rain"] {
            let x = ask(t).unwrap_or_else(|| panic!("{t}"));
            assert!(x.plain && !x.writes(), "{t}");
        }
        assert!(!ask("make music with a female singer").unwrap().plain);
        let n = |t: &str| ask(t).unwrap().long;
        assert_eq!([n("make a 2 minute song about cats"), n("make a 90-second song"), n("make a song about cats, 1:30"), n("make a 45s jingle for a bakery")], [Some(120), Some(90), Some(90), Some(45)]);
        assert_eq!([n("make a song about the 5 minutes before school"), n("make a song about cats, 3 minutes long"), n("make a song about 2 minutes long")], [None, Some(180), Some(120)]);
        assert_eq!([n("make a song about 24 hours"), n("create a 90s song")], [None, None]);
    }
    #[test]
    fn words_in_the_message() {
        let x = ask("make a slow folk song with these lyrics:\nSnow on the window\nA kettle on low\n").unwrap();
        assert_eq!((x.text.as_str(), x.lyrics.as_deref(), x.writes()), ("make a slow folk song with these lyrics:", Some("Snow on the window\nA kettle on low"), false));
        let x = ask("Create a rock song.\n\n[Verse 1]\nOne\n[Chorus]\nTwo").unwrap();
        assert_eq!((x.text.as_str(), x.lyrics.as_deref()), ("Create a rock song.", Some("[Verse 1]\nOne\n[Chorus]\nTwo")));
        let o = x.sheet("").unwrap();
        assert_eq!((o.style.as_str(), o.lyrics.as_str(), x.seconds(&o.lyrics)), ("Create a rock song.", "[Verse 1]\nOne\n[Chorus]\nTwo", 45));
    }
    #[test]
    fn leaves_the_rest_to_the_engine() {
        for t in [
            "", "hello", "write a song about snow", "write lyrics for a song", "create a song player in React", "make a music player", "create a page with music for my shop",
            "make the button play music with a fade", "create a function to make music from notes", "make a song list component", "add a song", "make a playlist of songs",
            "generate music metadata", "create an app for music", "make it slower", "how do I make a song?", "play music on click", "give me a list of songs about rain", "make this song shorter",
            "create an image of a song bird", "make the song title bold",
        ] {
            assert_eq!(ask(t), None, "{t}");
        }
        assert_eq!(after("what does the second line mean?"), None);
        assert_eq!(want(&[user("make a song about snow"), obj([("role", s("tool")), ("content", s("ok"))])]), None);
    }
    #[test]
    fn changes() {
        let x = after("make it slower, with a cello").unwrap();
        assert!(x.writes() && !x.plain);
        let q = x.ask();
        let t = q.get("messages").arr()[1].get("content").str().unwrap();
        assert!(t.contains("Style: slow folk") && t.contains("[Verse 1]\nSnow") && t.contains("make it slower, with a cello") && !t.contains("/audio/") && t.contains("Keep the rest"), "{t}");
        let q = after("make it 1 minute").unwrap().ask();
        assert!(q.get("messages").arr()[1].get("content").str().unwrap().ends_with("[Verse 1], [Chorus], [Verse 2]."));
        assert!(after("remove the vocals").is_some());
        assert_eq!(after("make a song about the sea").unwrap().from, None);
        let parts = |t: &str| ask(t).unwrap().ask().get("messages").arr()[0].get("content").str().unwrap().split_once("its tag: ").unwrap().1.split('.').next().unwrap().to_string();
        assert_eq!(parts("make a 1 minute song about cats"), "[Verse 1], [Chorus], [Verse 2]");
        assert_eq!([parts("make a 15 second song"), parts("make a song")], ["[Verse 1]", "[Verse 1], [Chorus], [Verse 2], [Chorus], [Bridge], [Chorus]"]);
        assert!(parts("make a 9 minute song").ends_with("[Outro]"));
    }
    #[test]
    fn sheets() {
        let q = ask("make a song about snow").unwrap();
        let o = q.sheet("**Title:** \"Snow\"\nStyle: soft folk, warm: slow\nLanguage: EN\nTempo: 84 BPM\nKey: F# minor\nBeats: 4\nLyrics:\n[Verse 1]\nSnow: all day\n").unwrap();
        assert_eq!((o.title.as_str(), o.style.as_str(), o.language.as_str(), o.bpm), ("Snow", "soft folk, warm: slow", "en", 84));
        assert_eq!((o.key.as_str(), o.time.as_str(), o.lyrics.as_str()), ("F# minor", "4", "[Verse 1]\nSnow: all day"));
        let x = q.sheet("Style: x\nLanguage: English\nTempo: fast\nKey: H major\nBeats: 4/4\nLyrics: [Verse]\na").unwrap();
        assert_eq!((x.language.as_str(), x.bpm, x.key.as_str(), x.time.as_str(), x.lyrics.as_str()), ("", 0, "", "", "[Verse]\na"));
        assert!(q.sheet("I cannot do that").is_err());
        let t = reply("http://h:1", &Made { id: ID.into(), about: "ACE-Step 1.5, 1:30, 57 s".into() }, &o);
        assert_eq!(t, format!("[song](http://h:1/audio/{ID}.mp3)\n\nACE-Step 1.5, 1:30, 57 s\n\n**Snow**\n\nStyle: soft folk, warm: slow\n\nTempo: 84, F# minor\n\n[Verse 1]  \nSnow: all day"));
        assert!(made(&t) && !made("http://h/audio/x.mp3"));
        assert_eq!([q.seconds("[A]\na\nb"), q.seconds(&"a\n".repeat(20)), q.seconds(&"a\n".repeat(99)), q.seconds(PLAIN)], [45, 110, 240, 120]);
    }
    #[test]
    fn progress() {
        assert_eq!(part("[LM-Phase2] Step 450, 0 active, 450 total codes, 40.5 tok/s", 450), Some(0.25));
        assert_eq!(part("[DiT] Step 8/8 t=0.300", 450), Some(0.7));
        assert_eq!([part("[DiT] Batch N=1", 1), part("[LM-Phase2] Decode 11119ms", 1)], [None, None]);
    }
}
