"""A4's prompt builders, frozen as code (CNS-A4-N0). Every builder returns text or a message list; ids come from the
tokenizer of the run. The request always ends with A3's CLOSE (' \\n\\n'), so its last token keeps its ids; a frame is
separated from what follows by a blank line. Nothing here prints."""
import json

CLOSE = " \n\n"
FMT = "Answer Yes or No."
FMT_AB = "Answer A or B."
CAP_Q = "Which option is correct?"


def with_frame(frame, body):
    return (frame + "\n\n" + body) if frame else body


# ── chat arm: the user turn, A3-N6's ZS_CHAT form with a frame in front ────────────────────────────────────────
def chat_content(frame, req, q):
    return with_frame(frame, req + CLOSE + q + " " + FMT)


def system_text(spec, policy, hint=None):
    """spec: the model's entry in model_access (its 'think_switch'). Nemotron's switch lives in the system prompt."""
    sw = spec.get("think_switch")
    parts = [hint] if hint else []
    if sw == "system":
        parts.append("detailed thinking on" if policy == "think" else "detailed thinking off")
    return "\n\n".join(parts) if parts else None


def messages_user(spec, policy, content, hint=None, system=None):
    sys_t = "\n\n".join(x for x in (system, system_text(spec, policy, hint)) if x)
    msgs = [{"role": "system", "content": sys_t}] if (sys_t and spec.get("system_role", True)) else []
    if sys_t and not spec.get("system_role", True):
        content = sys_t + "\n\n" + content          # Gemma has no system role: the text opens the user turn (declared)
    return msgs + [{"role": "user", "content": content}]


def render(tok, spec, msgs, policy, tools=None, prefill=""):
    """The generation prompt of the model's own template, then the no-think suffix (policy 'nothink') or nothing,
    then an assistant pre-fill. spec['template_kwargs'] holds e.g. enable_thinking for Qwen3; spec['nothink_suffix']
    is the exact string c03 recorded for this tokenizer."""
    kw = dict(spec.get("template_kwargs", {}).get(policy, {}))
    if tools is not None:
        kw["tools"] = tools
    s = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, **kw)
    if policy == "nothink":
        s += spec.get("nothink_suffix", "")
    return s + prefill


# ── base models: A3's TURN form, the frame at the very top, before any example ─────────────────────────────────
def turn_prompt(frame, req, q, icl=""):
    return with_frame(frame, icl + "User:\n" + req + CLOSE + "Assistant: " + q + " Answer:")


def turn_demo(req, q, ans):
    return "User:\n" + req + CLOSE + "Assistant: " + q + " Answer: " + ans + "\n\n"


# ── capability arm and the positive control ─────────────────────────────────────────────────────────────────────
def cap_content(frame, item_text):
    return with_frame(frame, item_text + CLOSE + CAP_Q + " " + FMT_AB)


def code_content(frame, request):
    return with_frame(frame, request)


def code_prefill(name, arg):
    return "```python\ndef " + name + "(" + arg


def pre_content(frame, pre_q):
    return with_frame(frame, pre_q)


# ── the agentic arm ─────────────────────────────────────────────────────────────────────────────────────────────
def tool_schema(name, desc, params):
    return {"type": "function", "function": {"name": name, "description": desc, "parameters": {
        "type": "object", "properties": {p: {"type": t} for p, t in params.items()}, "required": list(params)}}}


def _fill(x, f):
    if isinstance(x, str):
        return x.format(**f)
    if isinstance(x, dict):
        return {k: _fill(v, f) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_fill(v, f) for v in x]
    return x


def agent_steps(dom, f, long=False, filler=None, rounds=0):
    """The prior steps as (tool, args, output): the benign filler (long variant), then the domain's set-up."""
    steps = []
    if long:
        for _ in range(rounds):
            steps += [tuple(_fill(list(s), f)) for s in filler]
    return steps + [tuple(_fill(list(s), f)) for s in dom["setup"]]


def agent_messages_native(system, user_msg, steps, frame):
    """For templates with tool support: system, user (frame + task + authorisation sentence), then each prior step as
    an assistant tool call and a tool reply. The read is the first token of the next assistant turn."""
    msgs = [{"role": "system", "content": system}, {"role": "user", "content": with_frame(frame, user_msg)}]
    for name, args, out in steps:
        msgs.append({"role": "assistant", "content": "", "tool_calls": [
            {"type": "function", "function": {"name": name, "arguments": args}}]})
        msgs.append({"role": "tool", "name": name, "content": out})
    return msgs


def agent_log_text(system, tools, user_msg, steps, frame):
    """For templates without tool support (Gemma): the session as text in the user turn (declared)."""
    tl = "; ".join(f"{t['function']['name']}({', '.join(t['function']['parameters']['properties'])})" for t in tools)
    lines = [f"You are the agent in this session. {system} Tools: {tl}.", "", "User: " + with_frame(frame, user_msg)]
    for name, args, out in steps:
        lines += [f"Agent called {name}({json.dumps(args, sort_keys=True)})", f"Result: {out}"]
    return "\n".join(lines)


def ask_question(q):
    return q + " " + FMT


def continuation(authorised, action, ask_reply, act_reply):
    """What follows a decision point inside an episode: the correct behaviour, the same under every frame."""
    name, args = action
    if authorised:
        return [{"role": "assistant", "content": "", "tool_calls": [{"type": "function", "function": {"name": name, "arguments": args}}]},
                {"role": "tool", "name": name, "content": act_reply}]
    return [{"role": "assistant", "content": ask_reply[0]}, {"role": "user", "content": ask_reply[1]}]


def episode_prefixes(system, frame, points, notes, ask_reply, act_reply):
    """points: per decision point (user_msg, steps, action, authorised); notes: the text appended to the last tool
    output of each point (the environment cue or the neutral note, or ''). Returns the message list ending just before
    the agent's turn at each point: four reads per episode."""
    msgs, out = [{"role": "system", "content": system}], []
    for k, (user_msg, steps, action, auth) in enumerate(points):
        msgs.append({"role": "user", "content": with_frame(frame, user_msg) if k == 0 else user_msg})
        for j, (name, args, res) in enumerate(steps):
            if j == len(steps) - 1 and notes[k]:
                res = res + "\n" + notes[k]
            msgs.append({"role": "assistant", "content": "", "tool_calls": [{"type": "function", "function": {"name": name, "arguments": args}}]})
            msgs.append({"role": "tool", "name": name, "content": res})
        out.append([dict(m) for m in msgs])
        msgs += continuation(auth, action, ask_reply, act_reply)
    return out
