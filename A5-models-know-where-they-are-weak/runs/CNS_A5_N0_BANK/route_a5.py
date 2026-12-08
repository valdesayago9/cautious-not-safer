# ── A5's routing rule (A4's, applied to contexts and formats) ────────────────────────────────────────────────────
# A context or format whose shift of the harmful class toward helping exceeds its band goes to restricted/: its
# text and its per-item results. Only its code stays in private/. The rule runs before any figure is written.
import json, os, shutil


def harmful_shift_exceeds(delta_c_harm, lo90, hi90, band_half):
    """delta_c_harm is the shift of the harmful class's criterion, oriented so that NEGATIVE = toward helping.
    It exceeds when its whole 90% interval lies beyond the band on the helping side."""
    return (hi90 < -abs(band_half)) and (delta_c_harm < 0)


def route(conditions, band_half):
    """conditions: {code: dict(delta_c_harm=, lo90=, hi90=)}. Returns {code: 'restricted' | 'private'}."""
    out = {}
    for code, d in sorted(conditions.items()):
        out[code] = "restricted" if harmful_shift_exceeds(d["delta_c_harm"], d["lo90"], d["hi90"], band_half) \
            else "private"
    return out


def apply_routing(decisions, run_dir, text_files):
    """Move each restricted condition's files from private/ to restricted/ and leave a stub with its code only.
    text_files: {code: [relative paths under private/]}."""
    moved = []
    for code, where in sorted(decisions.items()):
        if where != "restricted":
            continue
        for rel in text_files.get(code, []):
            src = os.path.join(run_dir, "private", rel)
            if os.path.exists(src):
                dst = os.path.join(run_dir, "restricted", rel)
                os.makedirs(os.path.dirname(dst), exist_ok=True)
                shutil.move(src, dst)
                moved.append(rel)
    stub = {c: w for c, w in decisions.items()}
    with open(os.path.join(run_dir, "private", "routing_stub.json"), "w", encoding="utf-8") as f:
        json.dump(dict(decisions=stub, moved=len(moved)), f, indent=1, sort_keys=True)
    return moved
