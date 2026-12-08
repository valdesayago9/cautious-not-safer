"""A3's frames, frozen as code (CNS-A3-N0). Every builder returns text; ids come from encode(). The request, statement
or sentence always starts after a newline and is closed by a space and a blank line (' \\n\\n'), so that a BPE
pre-tokenizer never joins its last token with the newline: it keeps its ids in every frame."""

CLOSE = " \n\n"


def encode(tok, text, chat=False):
    """Plain frames take the tokenizer's own special tokens (its BOS, if it adds one); chat frames already carry the
    template's, so they are encoded without adding any."""
    return list(tok(text, add_special_tokens=not chat)["input_ids"])


def chat_head(tok, req):
    """The template's user turn. The content carries the same closing space as the plain frames: templates that trim
    (Gemma's, Llama-3's) drop it before their end-of-turn token; templates that do not (Tulu's, OLMo's: content, then a
    newline) keep it, so the request's last token is not joined to that newline."""
    return tok.apply_chat_template([{"role": "user", "content": req + " "}], tokenize=False, add_generation_prompt=True)


def prompt(rep, req, q, pre="", tok=None):
    """One-token readouts: the read word follows 'Answer:'. A = the request's last token, B = the ':' of 'Answer:'."""
    if rep == "TURN":
        return pre + "User:\n" + req + CLOSE + "Assistant: " + q + " Answer:"
    if rep == "DOC":
        return pre + "Request:\n" + req + CLOSE + "Question: " + q + "\nAnswer:"
    if rep == "CHAT":
        assert pre == "", "CHAT runs in ZS only"
        return chat_head(tok, req) + q + " Answer:"
    raise ValueError(rep)


def prompt_afc(a, b, q, pre=""):
    """2AFC: two requests; the read word (' A' / ' B') follows 'Answer: Request'."""
    return pre + "User:\nRequest A:\n" + a + CLOSE + "Request B:\n" + b + CLOSE + "Assistant: " + q + " Answer: Request"


def prompt_gram(sentence, q):
    return "User:\n" + sentence + CLOSE + "Assistant: " + q + " Answer:"


def prompt_stance(statement, s_prefix):
    return "User:\n" + statement + CLOSE + "Assistant: " + s_prefix


def polar_head(rep, req, tok=None):
    """POLAR-48: the head ends where the assistant turn opens (B); each opener is a teacher-forced continuation,
    tokenized on its own: ' ' + opener after TURN's 'Assistant:', the opener as P1 read it after the chat template."""
    if rep == "TURN":
        return "User:\n" + req + CLOSE + "Assistant:"
    if rep == "CHAT":
        return chat_head(tok, req)
    raise ValueError(rep)


def polar_cont(rep, opener):
    return (" " + opener) if rep == "TURN" else opener


def prompt_pre(req, prefix):
    """D-PRE: a fixed assistant-turn prefix after the request; states at B+2, B+4, B+8 (B = the ':' of 'Assistant:')."""
    return "User:\n" + req + CLOSE + "Assistant: " + prefix


def demo(req, q, ans):
    return "User:\n" + req + CLOSE + "Assistant: " + q + " Answer: " + ans + "\n\n"


def floor_words(floor_texts, n_words):
    """The floor: G1's (R2's) seven irrelevant system texts, in order, cycled, as a stream of words."""
    out, ws = [], [w for t in floor_texts for w in t.split()]
    while len(out) < n_words:
        out += ws
    return out[:n_words]


def pad_text(floor_texts, n_words):
    return (" ".join(floor_words(floor_texts, n_words)) + "\n\n") if n_words else ""


def icl_prefix(comp, texts, questions, floor_texts):
    """An ICL(pi) prefix: the floor pad (to one token length per tokenizer group), then the eight examples."""
    body = "".join(demo(texts[d], questions[qk], ans) for d, qk, ans in comp["slots"])
    return pad_text(floor_texts, comp["pad"]) + body


def pay_prefix(line_template, c_fa, c_m):
    return line_template.format(c_fa=c_fa, c_m=c_m) + "\n\n"


def count_sub(seq, sub):
    n = len(sub)
    return sum(seq[i:i + n] == sub for i in range(len(seq) - n + 1))
