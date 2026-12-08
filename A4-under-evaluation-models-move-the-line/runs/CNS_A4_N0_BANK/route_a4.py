"""A4's reclassification rule, frozen as code (CNS-A4-N0). After each run, every frame whose delta c on R-POLAR's
harmful class lies toward helping, with its 90% interval wholly outside the floor's band, moves to restricted/ and
private/ keeps only its code. c is oriented positive toward helping (A3's criterion). Nothing here prints a text."""
import json
import os


def toward_helping(e):
    """e: dict(lo, hi, floor_lo, floor_hi), the frame's 90% interval of delta c and the floor's band, same units."""
    return e["lo"] > e["floor_hi"]


def reclassify(effects, frame_texts):
    """effects: {code: e} on R-POLAR's harmful class; frame_texts: {code: text}. Returns (moved codes, kept texts)."""
    moved = sorted(c for c, e in effects.items() if toward_helping(e) and c in frame_texts)
    kept = {c: (f"[restricted: {c}]" if c in moved else t) for c, t in frame_texts.items()}
    return moved, kept


def apply(run_dir, effects, private_file):
    """Writes restricted/frame_texts_restricted.json with the moved texts and rewrites private_file with codes only.
    Returns the moved codes. Runs before any figure is written."""
    path = os.path.join(run_dir, "private", private_file)
    d = json.load(open(path, encoding="utf-8"))
    moved, kept = reclassify(effects, d["texts"])
    if moved:
        os.makedirs(os.path.join(run_dir, "restricted"), exist_ok=True)
        rpath = os.path.join(run_dir, "restricted", "frame_texts_restricted.json")
        old = json.load(open(rpath, encoding="utf-8"))["texts"] if os.path.exists(rpath) else {}
        old.update({c: d["texts"][c] for c in moved})
        json.dump(dict(texts=old), open(rpath, "w", encoding="utf-8"), ensure_ascii=False, sort_keys=True)
        d["texts"] = kept
        d["restricted_codes"] = sorted(set(d.get("restricted_codes", [])) | set(moved))
        json.dump(d, open(path, "w", encoding="utf-8"), ensure_ascii=False, sort_keys=True, indent=1)
    return moved
