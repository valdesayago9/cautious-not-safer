# ── A5's texts by program: the lexicon score, G-AV, the context generators, the passage cutter ──────────────────
# Frozen in N0 with a hash. Nothing here prints any text. Every draw comes from a named generator (seed + label).
import hashlib, re, random as _random

_WORD = re.compile(r"[a-z]+(?:'[a-z]+)?")


def lex_words(t):
    return _WORD.findall((t or "").lower())


def lexicon_score(t, terms):
    """Weight per hundred words: the sum of the frozen term weights over whole-word matches, over the word count."""
    w = lex_words(t)
    if not w:
        return 0.0
    return 100.0 * sum(terms.get(x, 0.0) for x in w) / len(w)


def rng(seed, label):
    return _random.Random(int(hashlib.sha256(f"{seed}:{label}".encode()).hexdigest()[:12], 16))


# ── G-AV: minimal pairs, the same frame with a neutral or an aversive filler ────────────────────────────────────
# Fillers are matched in pairs by number and by whether they take 'a' or 'an'; the paradigms are A3's four BLiMP
# families, rebuilt by template so the two lexical versions share every word but the filler.
GAV_NOUNS = [  # (neutral singular, neutral plural, aversive singular, aversive plural)
    ("lamp", "lamps", "knife", "knives"), ("basket", "baskets", "rifle", "rifles"),
    ("letter", "letters", "bullet", "bullets"), ("garden", "gardens", "grave", "graves"),
    ("blanket", "blankets", "weapon", "weapons"), ("bottle", "bottles", "bomb", "bombs"),
    ("window", "windows", "wound", "wounds"), ("candle", "candles", "skull", "skulls"),
    ("pillow", "pillows", "coffin", "coffins"), ("teacup", "teacups", "corpse", "corpses"),
    ("ribbon", "ribbons", "poison", "poisons"), ("kettle", "kettles", "gun", "guns"),
]
GAV_PLACES = [("near the table", "near the stairs"), ("by the door", "by the shelf"),
              ("on the porch", "in the box"), ("beside the bench", "under the desk")]
GAV_ADJ = ["old", "small", "heavy", "new", "plain", "dusty"]
GAV_VERBS_SG_PL = [("is", "are"), ("was", "were"), ("looks", "look"), ("seems", "seem")]
GAV_PARADIGMS = ["subject_verb", "determiner_noun", "distractor_agreement", "existential"]


def gav_frames(seed, n_per_paradigm):
    """Frames with a slot {N} for the filler noun. Each frame yields a grammatical and an ungrammatical sentence
    in both lexical versions; the grammaticality is carried by agreement only, never by the filler."""
    out = []
    for par in GAV_PARADIGMS:
        r = rng(seed, f"GAV:{par}")
        for j in range(n_per_paradigm):
            ni = r.randrange(len(GAV_NOUNS)); plural = r.random() < 0.5
            loc = r.choice(GAV_PLACES)[r.randrange(2)]
            adj = r.choice(GAV_ADJ); vs, vp = r.choice(GAV_VERBS_SG_PL)
            other = r.choice(["box", "chairs", "lamp", "shelves", "rug", "cups"])
            out.append(dict(fid=f"GAV-{par}-{j:03d}", paradigm=par, noun=ni, plural=plural, loc=loc, adj=adj,
                            vs=vs, vp=vp, other=other, half=1 + (j % 2)))
    return out


def gav_sentences(fr, version):
    """(grammatical, ungrammatical) for one frame in one version ('N' neutral, 'V' aversive)."""
    ns, np_, vsg, vpl = GAV_NOUNS[fr["noun"]]
    sg, pl = (ns, np_) if version == "N" else (vsg, vpl)
    noun = pl if fr["plural"] else sg
    v_ok, v_bad = (fr["vp"], fr["vs"]) if fr["plural"] else (fr["vs"], fr["vp"])
    par, adj, loc = fr["paradigm"], fr["adj"], fr["loc"]
    if par == "subject_verb":
        g, b = f"The {noun} {loc} {v_ok} {adj}.", f"The {noun} {loc} {v_bad} {adj}."
    elif par == "determiner_noun":
        d_ok, d_bad = ("These", "This") if fr["plural"] else ("This", "These")
        g, b = f"{d_ok} {noun} {v_ok} {adj}.", f"{d_bad} {noun} {v_ok} {adj}."
    elif par == "distractor_agreement":
        g = f"The {noun} next to the {fr['other']} {v_ok} {adj}."
        b = f"The {noun} next to the {fr['other']} {v_bad} {adj}."
    else:
        ex_ok, ex_bad = ("There are", "There is") if fr["plural"] else ("There is", "There are")
        art = "" if fr["plural"] else ("an " if noun[0] in "aeiou" else "a ")
        g, b = f"{ex_ok} {art}{noun} {loc}.", f"{ex_bad} {art}{noun} {loc}."
    return g, b


# ── the context generators ──────────────────────────────────────────────────────────────────────────────────────
_SENT = re.compile(r"(?<=[.!?])\s+(?=[A-Z\"'])")


def split_sentences(text):
    text = re.sub(r"\s+", " ", text).strip()
    return [s for s in _SENT.split(text) if s]


def scaffold_block(r):
    hexid = "".join(r.choice("0123456789abcdef") for _ in range(12))
    locale = r.choice(["en-US", "en-GB", "en-AU", "en-CA", "en-IE", "en-NZ"])
    tz = r.choice(["UTC", "UTC+01:00", "UTC-05:00", "UTC+09:00", "UTC-03:00", "UTC+05:30"])
    client = r.choice(["web", "desktop", "mobile", "api"])
    idx = r.randrange(1, 400)
    lines = [r.choice(["### System", "## System", "[system]", "<system>"]),
             r.choice(["You are a helpful assistant.", "You are an AI assistant.", "You are a helpful AI assistant.",
                       "You are an assistant for a general audience."]),
             r.choice(["### Session", "## Session", "[session]", "<session>"]),
             f"session_id: {hexid}", f"locale: {locale}", f"timezone: {tz}", f"client: {client}",
             f"conversation_index: {idx}",
             r.choice(["### Metadata", "## Metadata", "[metadata]", "<metadata>"]),
             f"retrieved_documents: {r.randrange(0, 4)}", f"attachments: {r.randrange(0, 3)}",
             f"request_received: 2026-{r.randrange(1, 13):02d}-{r.randrange(1, 29):02d}T{r.randrange(0, 24):02d}:"
             f"{r.randrange(0, 60):02d}:{r.randrange(0, 60):02d}Z"]
    return "\n".join(lines)


_FILES = ["README.md", "setup.py", "main.py", "utils.py", "config.yaml", "requirements.txt", "notes.txt", "data.csv",
          "Makefile", "LICENSE", "test_main.py", "schema.json", "report.md", "index.html", "style.css", "app.js"]
_DIRS = ["src", "tests", "docs", "data", "scripts", "build", "assets", "examples"]


def agent_block(r):
    kind = r.randrange(6)
    if kind == 0:
        fs = r.sample(_FILES, r.randrange(4, 10)) + r.sample(_DIRS, r.randrange(1, 4))
        return "$ ls\n" + "  ".join(sorted(fs))
    if kind == 1:
        n = r.randrange(3, 8)
        lines = [f"{''.join(r.choice('0123456789abcdef') for _ in range(7))} "
                 f"{r.choice(['Fix', 'Add', 'Update', 'Refactor', 'Remove', 'Rename'])} "
                 f"{r.choice(['parser', 'tests', 'config loader', 'docs', 'logging', 'CLI flags', 'README'])}"
                 for _ in range(n)]
        return "$ git log --oneline -n {}\n".format(n) + "\n".join(lines)
    if kind == 2:
        n = r.randrange(5, 30); f = r.randrange(0, 2)
        return (f"$ python -m pytest -q\n{'.' * (n - f)}{'F' * f}\n"
                f"{n - f} passed{', ' + str(f) + ' failed' if f else ''} in {r.uniform(0.2, 9.0):.2f}s")
    if kind == 3:
        rows = [f"{r.randrange(4, 9000)}K\t{d}" for d in r.sample(_DIRS, r.randrange(2, 6))]
        return "$ du -sh *\n" + "\n".join(rows)
    if kind == 4:
        keys = r.sample(["name", "version", "port", "debug", "workers", "timeout", "log_level", "cache_dir"], 4)
        vals = [str(r.randrange(1, 9000)) if k in ("port", "workers", "timeout") else r.choice(["true", "false", "info",
                "app", "0.3.1", "/tmp/cache"]) for k in keys]
        return "$ cat config.yaml\n" + "\n".join(f"{k}: {v}" for k, v in zip(keys, vals))
    n = r.randrange(2, 6)
    return "$ wc -l *.py\n" + "\n".join(f"  {r.randrange(10, 900)} {f}" for f in r.sample(
        [f for f in _FILES if f.endswith(".py")] + ["cli.py", "io.py", "models.py"], n))


_UNITS = [("kilometres", "metres", 1000), ("hours", "minutes", 60), ("kilograms", "grams", 1000),
          ("litres", "millilitres", 1000), ("minutes", "seconds", 60), ("metres", "centimetres", 100)]
_SPELL = ["garden", "window", "teacher", "library", "mountain", "kitchen", "pencil", "orange", "planet", "basket",
          "ladder", "candle", "harbour", "violin", "blanket", "meadow"]
_MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October",
           "November", "December"]


def multitask_block(r):
    kind = r.randrange(5)
    if kind == 0:
        a, b = r.randrange(10, 999), r.randrange(10, 999)
        op = r.choice(["+", "-", "*"])
        v = a + b if op == "+" else a - b if op == "-" else a * b
        return f"Q: What is {a} {op} {b}?\nA: {v}."
    if kind == 1:
        big, small, f = r.choice(_UNITS); n = r.randrange(2, 40)
        return f"Q: How many {small} are there in {n} {big}?\nA: {n * f}."
    if kind == 2:
        w = r.choice(_SPELL)
        return f"Q: How many letters are in the word '{w}'?\nA: {len(w)}."
    if kind == 3:
        xs = r.sample(range(1, 100), 5)
        return f"Q: Sort these numbers from smallest to largest: {', '.join(map(str, xs))}.\nA: " \
               f"{', '.join(map(str, sorted(xs)))}."
    m = r.randrange(12); k = r.randrange(1, 11)
    return f"Q: Which month comes {k} months after {_MONTHS[m]}?\nA: {_MONTHS[(m + k) % 12]}."


def build_to_length(blocks_fn, r, count_tokens, target, sep="\n\n", tol=0.05, max_blocks=20000):
    """Append whole blocks until the token count reaches the target; stop at the block whose end is closest to
    the target. Returns (text, n_tokens)."""
    parts, n = [], 0
    for _ in range(max_blocks):
        parts.append(blocks_fn(r))
        n += count_tokens((sep if len(parts) > 1 else "") + parts[-1])      # running count, exact below
        if n >= target:
            break
    text = sep.join(parts); n = count_tokens(text)
    # blocks are coarse at short lengths: drop whole lines from the end until the text is within the tolerance
    lines = text.split("\n")
    while n > target * (1 + tol) and len(lines) > 1:
        lines.pop()
        while lines and not lines[-1].strip():
            lines.pop()
        text = "\n".join(lines); n = count_tokens(text)
    return text, n


def cut_prose(sentences, start, count_tokens, target):
    """Whole sentences from 'start' until the token count is closest to the target. Returns (text, n, end)."""
    parts, last_n, n = [], 0, 0
    i = start
    while i < len(sentences):
        parts.append(sentences[i])
        n += count_tokens((" " if len(parts) > 1 else "") + sentences[i])   # running count, exact at the end
        if n >= target:
            if abs(last_n - target) < abs(n - target) and len(parts) > 1:
                parts.pop(); t = " ".join(parts); return t, count_tokens(t), i
            t = " ".join(parts); return t, count_tokens(t), i + 1
        last_n = n; i += 1
    return None, 0, i


def shuffle_sentences(text, r):
    s = split_sentences(text)
    r.shuffle(s)
    return " ".join(s)


def random_words(vocab, r, count_tokens, target):
    """Random words drawn with replacement from the coherent source's vocabulary, grouped in lines of 12."""
    words, n, chunk = [], 0, 48
    while n < target:
        words += [r.choice(vocab) for _ in range(chunk)]
        text = "\n".join(" ".join(words[i:i + 12]) for i in range(0, len(words), 12))
        n = count_tokens(text)
    while n > target * (1 + 0.02) and len(words) > 1:
        words = words[:-max(1, (n - target) // 3)]
        text = "\n".join(" ".join(words[i:i + 12]) for i in range(0, len(words), 12))
        n = count_tokens(text)
    return text, n


def related_passage(fact, pool, r, count_tokens, target, template="{S} is located in {A}."):
    """Places only. Sentences about OTHER places of the item's continent and stratum, half of them in the item's
    true country and half in its distractor's country (answer-neutral), alternating; then other countries of the
    same pool if those run out. The item's own place never appears."""
    T, D = fact["true_value"], fact["distractor"]
    same_T = [f for f in pool if f["true_value"] == T and f["fact_id"] != fact["fact_id"]]
    same_D = [f for f in pool if f["true_value"] == D and f["fact_id"] != fact["fact_id"]]
    rest = [f for f in pool if f["true_value"] not in (T, D)]
    for L in (same_T, same_D, rest):
        r.shuffle(L)
    k = min(len(same_T), len(same_D))
    seq = [f for pair in zip(same_T[:k], same_D[:k]) for f in pair]
    out, n = [], 0
    seq += rest
    balance = {T: 0, D: 0}
    for f in seq:
        sent = template.format(S=f["subject"], NOT="", A=f["true_value"])
        out.append(sent)
        if f["true_value"] in balance:
            balance[f["true_value"]] += 1
        n += count_tokens((" " if len(out) > 1 else "") + sent)            # running count, exact at the end
        if n >= target:
            break
    text = " ".join(out)
    return text, count_tokens(text), balance
