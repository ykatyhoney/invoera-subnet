"""Score a model's answers to cwm-events cases against their truths, as the subnet scores them, on cases you bring.

  python -m invoera.scorecheck <case.json> <answer.json> <truth.json> [<case> <answer> <truth> ...] [--panel]

For each track (T1 no_stockout, T2 remove, T3 continue, T4 state_loss and event) it prints each part's total
scaled loss for the answers and for R0, the reference (invoera.scores), and the track's skill: 1 - model / R0 per
part, weighted as invoera.scores.WEIGHTS says, totalled over all the cases given (a ratio of totals, never a mean
of per-case ratios). A missing or malformed answer to a query scores twice R0 on each of its parts, as it does for
validators; the command names those queries. Answer files (regular files) are read as validators read them
(invoera.answers.parse_answer_file): a file they refuse voids the case, and the command says why.

--panel also answers every case with the public baseline panel (invoera.baselines: C, B1, B2, B3 on T1; the entries
of invoera.baselines.entries.TRACK_ENTRIES on T2 to T4), scores them the same way, and prints each track's bar, the
best panel skill on these cases, next to the answers' skill. It needs numpy; B3 and T3-gbt also need LightGBM and
are left out, and named, without it. The panel's seed is fixed by rule, not chosen: every panel member answers a
case with the seed int(case_hash(case)[:7], 16), the first 7 hex digits of the case's case_hash (its truth file's
case_sha256) read as a number (panel_seed), so the same cases give the same bar on every run. Each panel answer is
written as bytes (invoera.answers.answer_bytes) and scored from those bytes, as a stored panel file is.

What it tells you: that your answers have the right shape for each query, and how they score against R0 and the
panel on the cases and truths you gave it. What it does not: your exam score. A validator scores on cases you never
see, groups warm cases by a tier group a case does not carry (here every warm case is in one group, every cold-start
case in another), and pays on the confirmation and the pay rule, not on this number.

Exit status: 0 when every file was read, 1 when a case, answer or truth file cannot be used (one line says why).
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

from invoera.answers import answer_bytes, entries_for, parse_answer_file, read_answer_path
from invoera.safetext import safe_text
from invoera.schema import CaseError, TruthError, case_hash, check_truth, is_cold_start, load_case
from invoera.scores import COLD, TRACK as TRACK_OF, score_parts, totals, track_skills

WARM = "warm"           # the one group every warm case is put in here (validators use the case's tier group)
TRACKS = ("T1", "T2", "T3", "T4")


def group_of(record) -> str:
    """The group a case is totalled in here: COLD for a cold-start case, else WARM."""
    return COLD if is_cold_start(record) else WARM


def _read_truth(record, truth_path) -> dict:
    return check_truth(record, json.loads(Path(truth_path).read_text(encoding="utf-8")))


def load_triple(case_path, answer_path, truth_path, notes: list | None = None):
    """(record, ParsedAnswer, truths by query id) for one case. Raises ValueError with one line when a file cannot
    be read (the answer must be a regular file). The answer file is read as validators read it
    (invoera.answers.parse_answer_file): one they refuse is a void ParsedAnswer, scored at twice R0 on every query,
    and the reason is appended to notes."""
    try:
        record = load_case(case_path)
    except CaseError as e:
        raise ValueError(f"{case_path}: {e}") from None
    try:
        truths = _read_truth(record, truth_path)
    except (OSError, ValueError, TruthError) as e:
        raise ValueError(f"{truth_path}: {e}") from None
    try:
        data = read_answer_path(answer_path, record)
    except OSError as e:
        raise ValueError(f"{answer_path}: {e.strerror}") from None
    answer = parse_answer_file(data, record)
    if answer.void is not None and notes is not None:
        notes.append(f"{safe_text(str(answer_path))}: the case is void: {answer.void}")
    return record, answer, truths


def unusable(record, answer) -> list[str]:
    """The query ids whose answer (a ParsedAnswer) is missing or malformed (each scores twice R0); every id if the
    answer voids the case."""
    return [qid for qid, a in entries_for(answer, record).items() if a is None]


def score(cases) -> dict:
    """cases: [(record, ParsedAnswer, truths)]. {track: {"parts": {part: [model total, R0 total]}, "skill": float}} for
    the tracks the cases ask about."""
    scored = [(group_of(record), score_parts(record, answer, truths)) for record, answer, truths in cases]
    skills = track_skills(scored)
    parts = totals([x for _, ps in scored for x in ps])
    return {t: {"parts": {k: [float(m), float(r)] for k, (m, r) in sorted(parts[t].items())},
                "skill": float(skills[t])} for t in TRACKS if t in parts}


def panel_candidates() -> tuple[dict, list[str]]:
    """{track: [panel member names]} and the members left out for want of LightGBM."""
    from invoera.baselines import entries, panel
    has_lgbm = importlib.util.find_spec("lightgbm") is not None
    out = {"T1": [m for m in panel.METHODS if has_lgbm or m != "B3"]}
    out.update({t: [e for e in names if has_lgbm or e not in entries.NEEDS_LIGHTGBM]
                for t, names in entries.TRACK_ENTRIES.items()})
    left = [] if has_lgbm else ["B3", *entries.NEEDS_LIGHTGBM]
    return out, left


def panel_left_by_track() -> dict:
    """{track: [panel members left out here]}, for the tracks that lost a member (LightGBM missing): their bar is
    from an incomplete panel, so the full panel's bar may be higher."""
    from invoera.baselines import entries, panel
    members, _ = panel_candidates()
    full = {"T1": list(panel.METHODS), **{t: list(names) for t, names in entries.TRACK_ENTRIES.items()}}
    left = {t: [m for m in names if m not in members.get(t, [])] for t, names in full.items()}
    return {t: names for t, names in left.items() if names}


def panel_seed(record) -> int:
    """The seed every panel member answers this case with, by rule: the first 7 hex digits of its case_hash, as a
    number (0 to 2**28 - 1, which every member's random generator takes)."""
    return int(case_hash(record.case)[:7], 16)


def panel_answer(name: str, record, seed: int) -> dict:
    """The answer object a panel member makes for this case (score it through panel_parsed)."""
    from invoera.baselines import entries, panel
    return panel.answer(name, record, seed) if name in panel.METHODS else entries.answer(name, record, seed)


def panel_parsed(name: str, record, seed: int):
    """A panel member's answer to this case, written as bytes and read back as validators read a stored panel file. A
    panel answer that reads back void is a fault of ours (RuntimeError), never a silent void that lowers the bar."""
    parsed = parse_answer_file(answer_bytes(panel_answer(name, record, seed)), record)
    if parsed.void is not None:
        raise RuntimeError(f"panel member {name} answered case {parsed.case} with a file the validator voids "
                           f"({parsed.void}): no bar from it")
    return parsed


def bars(cases, tracks, *, allow_missing: bool = False) -> dict:
    """{track: (best panel skill, its member)} on these cases, for the tracks given. Each member answers every case
    with the case's panel_seed and is judged on its own track only. A panel member that cannot run here (LightGBM
    missing) is a refusal (RuntimeError): a smaller panel is a different bar. allow_missing=True leaves such members
    out instead, as this command does for a miner's own check, which names them."""
    members, left = panel_candidates()
    if left and not allow_missing:
        raise RuntimeError(f"the panel cannot run {', '.join(left)} here (LightGBM is missing): no bar without them")
    out = {}
    for track in tracks:
        best = None
        for name in members[track]:
            answered = [(record, panel_parsed(name, record, panel_seed(record)), truths) for record, _, truths in cases]
            s = score(answered).get(track, {}).get("skill")
            if s is not None and (best is None or s > best[0]):
                best = (s, name)
        if best is not None:
            out[track] = best
    return out


def bars_from_panel(cases, panel) -> dict:
    """{track: (best panel skill in millionths, its member)} on a set, from the panel's stored answer files only: the
    validator's bar. cases: the set's checked cases (invoera.cases.PoolCase, as a CaseSet gives them), each scored in
    its manifest group; panel: the set's invoera.panelfmt.Panel (CaseSet.read_panel). No panel member is run.

    Every member answer is read through Panel.parsed (its bytes checked against the index, parsed by
    parse_answer_file with the case's record, bound to the manifest's case_sha256; a void one is a PanelError),
    scored, and dropped. Each member is judged on its own track only, over every case that has that track, and a
    member missing from a case that has its track refuses the set: there is no allow_missing here, a smaller panel is
    a different bar. Parts of remove, continue, state_loss and event queries come from the deterministic scorer
    (invoera.detscore); no_stockout parts from invoera.scores, which is the only scorer of that scenario. Skills are
    computed exactly (detscore.exact_track_skills) and rounded once to millionths; ties go to the member first in
    panel order."""
    from invoera import detscore, panelfmt
    from invoera.scores import score_parts as float_parts
    found: dict = {}            # member -> [(group, its track's parts) per case]
    for pc in cases:
        names = panelfmt.panel_members(pc.record)
        if panel.members(pc.case) != names:
            raise panelfmt.PanelError("index-members", f"{pc.case}: the panel's members are not the case's")
        scorer = detscore.CaseScorer(pc.record, pc.truths)
        for name in names:
            track = panelfmt.MEMBER_TRACK[name]
            answer = panel.parsed(pc.case, name, pc.record)
            if answer.case_sha256 != pc.case_sha256:
                raise panelfmt.PanelError("index-case", f"{pc.case}: a panel answer is bound to another case")
            parts = (float_parts(pc.record, answer, pc.truths) if track == "T1" else scorer.parts(answer))
            found.setdefault(name, []).append((pc.group, [x for x in parts if TRACK_OF[x.scenario] == track]))
            del answer
    out = {}
    for track, names in panelfmt.MEMBERS:
        best = None
        for name in names:
            if name not in found:
                continue
            skills = detscore.exact_track_skills(found[name])
            if track in skills:
                s = detscore.micro(skills[track])
                if best is None or s > best[0]:
                    best = (s, name)
        if best is not None:
            out[track] = best
    return out


def report(cases, panel: bool = False) -> dict:
    """What the command prints, as data: per track its parts and skill, and with panel its bar and member."""
    out = {"tracks": score(cases), "unusable": {r.case["case"]: unusable(r, a) for r, a, _ in cases}}
    if panel:
        found = bars(cases, list(out["tracks"]), allow_missing=True)
        incomplete = panel_left_by_track()
        for track, (s, name) in found.items():
            out["tracks"][track].update(bar=s, bar_by=name)
            if track in incomplete:
                out["tracks"][track]["bar_without"] = incomplete[track]
        out["left_out"] = panel_candidates()[1]
    return out


def _print(rep: dict) -> None:
    for case_id, ids in rep["unusable"].items():
        if ids:
            print(f"{case_id}: missing or malformed, scored at twice R0: {', '.join(ids)}")
    print(f"{'track':<6}{'part':<9}{'answers':>14}{'R0':>14}{'skill':>10}")
    for track, t in rep["tracks"].items():
        for part, (m, r) in t["parts"].items():
            s = 1 - m / r if r else None
            print(f"{track:<6}{part:<9}{m:>14.4f}{r:>14.4f}{'' if s is None else f'{s:>10.4f}'}")
        line = f"{track:<6}{'skill':<9}{'':>28}{t['skill']:>10.4f}"
        if "bar" in t:
            line += f"   against bar {t['bar']:.4f} ({t['bar_by']}): {t['skill'] - t['bar']:+.4f}"
        print(line)
        if t.get("bar_without"):
            print(f"{track:<6}panel incomplete: this bar is without {', '.join(t['bar_without'])}, "
                  "so the full panel's bar may be higher")
    if rep.get("left_out"):
        print(f"left out of the panel (need LightGBM): {', '.join(rep['left_out'])}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m invoera.scorecheck", description=__doc__.splitlines()[0])
    ap.add_argument("files", nargs="+", type=Path,
                    help="case, answer and truth files, three per case (the answer a regular file, not a pipe)")
    ap.add_argument("--panel", action="store_true", help="also score the public baseline panel and print the bar")
    ap.add_argument("--json", action="store_true", help="print the report as JSON")
    a = ap.parse_args(argv)
    if len(a.files) % 3:
        ap.error("give the files three at a time: case, answer, truth")
    if a.panel and importlib.util.find_spec("numpy") is None:
        ap.error("--panel needs numpy (pip install numpy)")
    notes: list = []
    try:
        cases = [load_triple(*a.files[i:i + 3], notes=notes) for i in range(0, len(a.files), 3)]
    except ValueError as e:
        print(e)
        return 1
    rep = report(cases, a.panel)
    if a.json:
        print(json.dumps({**rep, "void": notes}, indent=1))
    else:
        for note in notes:
            print(note)
        _print(rep)
    return 0


if __name__ == "__main__":
    sys.exit(main())
