"""
Create a balanced version of the IEEE 34-bus test feeder (data/34Bus-DY-balanced/).

Reads data/34Bus-DY/ and writes data/34Bus-DY-balanced/ next to it (both located relative
to this script). Changes applied:
  1. Single-phase lines -> 3-phase (LINE_REPLACEMENTS; the new diagonal linecodes
     3023/3040 are inserted into IEEELineCodes.dss).
  2. Loads -> balanced. Every single-phase load group (the per-phase loads sharing a name
     stem: S830{a,b,c}, and D<bus>_<bus>s* / D<bus>_<bus>r* for the sending/receiving-end
     halves of each distributed load) gets, on all three phases, the mean kW and the mean
     kvar over the phases it has in 34Bus-DY. Existing loads are rewritten in place and
     loads for the missing phases are added (wye groups on nodes 1/2/3, phase-to-phase
     groups on 1.2/2.3/3.1), copying Conn/Model/kV and vminpu from an existing member of
     the group. Means are rounded to 2 decimals, and every phase of a group gets the same
     value, so the result is balanced by construction. Three-phase loads (S860, S840,
     S844, S848, S890) are balanced already and left unchanged.

All other files are copied unchanged, and line endings (CRLF) are preserved. Files in the
output directory that do not come from 34Bus-DY are left alone.
"""

import re
import shutil
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
SRC = DATA_DIR / "34Bus-DY"
DST = DATA_DIR / "34Bus-DY-balanced"

LINECODE_FILE = "IEEELineCodes.dss"
FEEDER_FILE = "ieee34Mod1.dss"

# ---------------------------------------------------------------------------
# Linecodes: 3-phase diagonal equivalents of the single-phase linecodes
# ---------------------------------------------------------------------------
# Diagonal matrices have zero mutual coupling -- a reasonable approximation for a
# transposed/symmetric overhead construction. Inserted right after linecode 304.
LINECODE_ANCHOR = "~ cmatrix = (2.1922 )\n\n"
NEW_LINECODES = """\
! 3-phase balanced equivalents of single-phase linecodes (diagonal matrices, no mutual coupling)
! linecode.3023: based on 302/303 (r=0.530208, x=0.281345, c=2.12257)
New linecode.3023 nphases=3 basefreq=60 units=kft
~ rmatrix = [0.530208 | 0 0.530208 | 0 0 0.530208]
~ xmatrix = [0.281345 | 0 0.281345 | 0 0 0.281345]
~ cmatrix = [2.12257  | 0 2.12257  | 0 0 2.12257 ]
! linecode.3040: based on 304 (r=0.363958, x=0.269167, c=2.1922)
New linecode.3040 nphases=3 basefreq=60 units=kft
~ rmatrix = [0.363958 | 0 0.363958 | 0 0 0.363958]
~ xmatrix = [0.269167 | 0 0.269167 | 0 0 0.269167]
~ cmatrix = [2.1922   | 0 2.1922   | 0 0 2.1922  ]

"""

# ---------------------------------------------------------------------------
# Lines: single-phase -> 3-phase
# ---------------------------------------------------------------------------
LINE_REPLACEMENTS = [
    # L4: phase B spur 808→810
    ('New Line.L4     Phases=1 Bus1=808.2      Bus2=810.2      LineCode=303  Length=5.804   units=kft',
     'New Line.L4     Phases=3 Bus1=808.1.2.3  Bus2=810.1.2.3  LineCode=3023 Length=5.804   units=kft'),
    # L8: phase A spur 816→818
    ('New Line.L8     Phases=1 Bus1=816.1      Bus2=818.1      LineCode=302  Length=1.71   units=kft',
     'New Line.L8     Phases=3 Bus1=816.1.2.3  Bus2=818.1.2.3  LineCode=3023 Length=1.71   units=kft'),
    # L10: phase A 818→820
    ('New Line.L10    Phases=1 Bus1=818.1      Bus2=820.1      LineCode=302  Length=48.15   units=kft',
     'New Line.L10    Phases=3 Bus1=818.1.2.3  Bus2=820.1.2.3  LineCode=3023 Length=48.15   units=kft'),
    # L11: phase A 820→822
    ('New Line.L11    Phases=1 Bus1=820.1      Bus2=822.1      LineCode=302  Length=13.74   units=kft',
     'New Line.L11    Phases=3 Bus1=820.1.2.3  Bus2=822.1.2.3  LineCode=3023 Length=13.74   units=kft'),
    # L12: phase B spur 824→826
    ('New Line.L12    Phases=1 Bus1=824.2      Bus2=826.2      LineCode=303  Length=3.03   units=kft',
     'New Line.L12    Phases=3 Bus1=824.1.2.3  Bus2=826.1.2.3  LineCode=3023 Length=3.03   units=kft'),
    # L26: phase B spur 854→856
    ('New Line.L26    Phases=1 Bus1=854.2      Bus2=856.2      LineCode=303  Length=23.33   units=kft',
     'New Line.L26    Phases=3 Bus1=854.1.2.3  Bus2=856.1.2.3  LineCode=3023 Length=23.33   units=kft'),
    # L28: phase A spur 858→864
    ('New Line.L28    Phases=1 Bus1=858.1      Bus2=864.1      LineCode=303  Length=1.62   units=kft',
     'New Line.L28    Phases=3 Bus1=858.1.2.3  Bus2=864.1.2.3  LineCode=3023 Length=1.62   units=kft'),
    # L31: phase B spur 862→838
    ('New Line.L31    Phases=1 Bus1=862.2      Bus2=838.2      LineCode=304  Length=4.86   units=kft',
     'New Line.L31    Phases=3 Bus1=862.1.2.3  Bus2=838.1.2.3  LineCode=3040 Length=4.86   units=kft'),
]

# ---------------------------------------------------------------------------
# Loads
# ---------------------------------------------------------------------------
LOAD_RE = re.compile(
    r"New Load\.(?P<name>\S+) +Bus1=(?P<bus>\S+) +Phases=(?P<phases>\d+) .*"
    r"kW=(?P<kw> *[\d.]+) +kVAR=(?P<kvar> *[\d.]+) *", re.IGNORECASE)
VMINPU_RE = re.compile(r"Load\.(?P<name>\S+)\.vminpu=(?P<value>\S+)", re.IGNORECASE)
# Distributed loads are split into a sending-end (s) and a receiving-end (r) half:
# D<bus>_<bus><s|r><tag>. Other single-phase loads (S830a/b/c) are <stem><tag>. The tag is
# only a label; the phase comes from Bus1 (the D858_864 loads are tagged 'b' but sit on A).
DISTRIBUTED_RE = re.compile(r"(?P<stem>D\d+_\d+)(?P<end>[sr])[a-z]", re.IGNORECASE)

# Phase slot k=1,2,3 of a group: wye node k, or phase-to-phase pair AB/BC/CA.
SLOT_NODES = {"wye": ("1", "2", "3"), "delta": ("1.2", "2.3", "3.1")}
SLOT_LABELS = {"wye": ("A", "B", "C"), "delta": ("AB", "BC", "CA")}

ADDED_LOADS_HEADER = "! ---- Added loads for phase balancing ----"
ADDED_VMINPU_HEADER = "! vminpu for added balancing loads"
ADDED_LOADS_MARKER = "! Script to revise Vminpu property on all loads"

# Descriptive comment written above each group's added loads. Text only (the load values are
# computed from 34Bus-DY); a group missing from this table gets a generic comment.
GROUP_NOTES = {
    "D802_806": "had B (15/7.5) and C (12.5/7.0); add A with average (13.75/7.25)",
    "D808_810": "had B only; add A and C",
    "D818_820": "had A only; add B and C (line L8 now 3-phase)",
    "D820_822": "had A only; add B and C (lines L10/L11 now 3-phase)",
    "D816_824": "had BC delta (2.3) only; add AB (1.2) and CA (3.1)",
    "D824_826": "had B only; add A and C (line L12 now 3-phase)",
    "D824_828": "had C only; add A and B",
    "D828_830": "had A only; add B and C",
    "D854_856": "had B only; add A and C (line L26 now 3-phase)",
    "D858_864": "had A only (line L28 now 3-phase; existing loads mislabeled sb/rb but on phase A)",
    "D836_840": "had AB (1.2) and BC (2.3) delta; add CA (3.1) with average kW (9+11)/2=10",
    "D862_838": "had B only; add A and C (line L31 now 3-phase)",
    "D842_844": "had A only; add B and C",
    "D844_846": "had B (12.5/6.0) and C (10.0/5.5); add A with average (11.25/5.75)",
    "D846_848": "had B only; add A and C",
}


def read_text(path):
    """Return (text with '\\n' line endings, original line ending)."""
    raw = path.read_bytes().decode("utf-8")
    eol = "\r\n" if "\r\n" in raw else "\n"
    text = raw.replace("\r\n", "\n")
    assert text.replace("\n", eol) == raw, f"{path.name}: mixed line endings"
    return text, eol


def write_text(path, text, eol):
    path.write_bytes(text.replace("\n", eol).encode("utf-8"))


def format_value(value):
    """One decimal if that is exact, else two (as in the committed data: 15.0, 13.75, 5.33)."""
    one = f"{value:.1f}"
    return one if abs(float(one) - value) < 1e-9 else f"{value:.2f}"


def align(old_field, number):
    """Pad `number` with leading spaces so its decimal point sits where old_field's does."""
    return " " * max(old_field.index(".") - number.index("."), 0) + number


def splice(line, match, replacements):
    """Replace the named groups of `match` in `line`."""
    for group, new in sorted(replacements.items(), key=lambda kv: match.start(kv[0]), reverse=True):
        line = line[:match.start(group)] + new + line[match.end(group):]
    return line


def parse_load(line):
    """Parse a single-phase load line; None for a three-phase load."""
    m = LOAD_RE.fullmatch(line)
    assert m, f"Unrecognized load line:\n  {line}"
    if int(m["phases"]) == 3:
        assert "." not in m["bus"], f"Three-phase load with node suffix:\n  {line}"
        return None
    assert int(m["phases"]) == 1, f"Unexpected Phases= in:\n  {line}"
    base, _, nodes = m["bus"].partition(".")
    kind = next((k for k, slots in SLOT_NODES.items() if nodes in slots), None)
    assert kind, f"Unsupported bus/node order {m['bus']!r} in:\n  {line}"
    dist = DISTRIBUTED_RE.fullmatch(m["name"])
    stem, end = (dist["stem"], dist["end"]) if dist else (m["name"][:-1], "")
    assert m["name"][-1].isalpha(), f"Load name has no phase tag:\n  {line}"
    return dict(match=m, name=m["name"], stem=stem, end=end, base=base, kind=kind,
                slot=SLOT_NODES[kind].index(nodes), kw=float(m["kw"]), kvar=float(m["kvar"]))


def balance_loads(lines):
    """Balance the loads in `lines` in place; return the added load lines, comments and names."""
    vminpu = {m["name"].lower(): m["value"]
              for m in (VMINPU_RE.fullmatch(ln) for ln in lines) if m}
    all_names = set()
    groups = {}  # stem -> end -> list of (line index, load); dicts keep file order
    for i, line in enumerate(lines):
        if not line.lower().startswith("new load."):
            continue
        load = parse_load(line)
        name = LOAD_RE.fullmatch(line)["name"].lower()
        assert name not in all_names, f"Duplicate load {name}"
        all_names.add(name)
        if load is not None:
            groups.setdefault(load["stem"], {}).setdefault(load["end"], []).append((i, load))

    added_block, added_names = [], []
    rewritten = 0
    for stem, ends in groups.items():
        missing = {}  # slot -> [(end, template load, kW string, kvar string)]
        for end, members in ends.items():
            kinds = {ld["kind"] for _, ld in members}
            slots = [ld["slot"] for _, ld in members]
            assert len(kinds) == 1 and len(set(slots)) == len(slots), f"Inconsistent group {stem}{end}"
            assert len({ld["base"] for _, ld in members}) == 1, f"Group {stem}{end} spans buses"
            kw = format_value(sum(ld["kw"] for _, ld in members) / len(members))
            kvar = format_value(sum(ld["kvar"] for _, ld in members) / len(members))
            for i, ld in members:
                m = ld["match"]
                new = {}
                if ld["kw"] != float(kw):
                    new["kw"] = align(m["kw"], kw)
                if ld["kvar"] != float(kvar):
                    new["kvar"] = align(m["kvar"], kvar)
                if new:
                    lines[i] = splice(lines[i], m, new)
                    rewritten += 1
            for slot in range(3):
                if slot not in slots:
                    missing.setdefault(slot, []).append((end, members[0][1], kw, kvar))
        if not missing:
            continue

        kind = next(iter(ends.values()))[0][1]["kind"]
        if stem in GROUP_NOTES:
            note = GROUP_NOTES[stem]
        else:
            have = sorted({ld["slot"] for mem in ends.values() for _, ld in mem})
            note = (f"had {', '.join(SLOT_LABELS[kind][s] for s in have)}; add "
                    f"{', '.join(SLOT_LABELS[kind][s] for s in sorted(missing))} with the mean")
        added_block.append(f"! {stem}: {note}")
        for slot in sorted(missing):
            for end, tmpl, kw, kvar in missing[slot]:
                # Tag with the phase letter, or the next free letter if that name is taken
                # (D858_864 already uses sb/rb for phase A, so its B/C loads become sc/rc, sd/rd).
                tag = "abc"[slot]
                while f"{stem}{end}{tag}".lower() in all_names:
                    tag = chr(ord(tag) + 1)
                name = f"{stem}{end}{tag}"
                all_names.add(name.lower())
                m = tmpl["match"]
                added_block.append(splice(m.string, m, {
                    "name": name,
                    "bus": f"{tmpl['base']}.{SLOT_NODES[tmpl['kind']][slot]}",
                    "kw": align(m["kw"], kw),
                    "kvar": align(m["kvar"], kvar),
                }))
                assert tmpl["name"].lower() in vminpu, f"No vminpu line for {tmpl['name']}"
                added_names.append((name.lower(), vminpu[tmpl["name"].lower()]))
        added_block.append("")

    stale = set(GROUP_NOTES) - {ln[2:].split(":")[0] for ln in added_block if ln.startswith("! ")}
    assert not stale, f"GROUP_NOTES entries for groups that need no added loads: {sorted(stale)}"
    return added_block, added_names, rewritten


def check_balanced(lines):
    """Every single-phase load group must have identical kW/kvar on all three phase slots."""
    groups = {}
    for line in lines:
        if line.lower().startswith("new load.") and (ld := parse_load(line)) is not None:
            groups.setdefault((ld["stem"], ld["end"]), {})[ld["slot"]] = (ld["kw"], ld["kvar"])
    for key, by_slot in groups.items():
        assert sorted(by_slot) == [0, 1, 2] and len(set(by_slot.values())) == 1, (key, by_slot)
    return len(groups)


def make_linecodes(text):
    assert text.count(LINECODE_ANCHOR) == 1, "Could not find the end of linecode 304"
    return text.replace(LINECODE_ANCHOR, LINECODE_ANCHOR + NEW_LINECODES)


def make_feeder(text):
    for old, new in LINE_REPLACEMENTS:
        assert text.count(old) == 1, f"Could not find line to replace:\n  {old}"
        text = text.replace(old, new)
    print(f"Converted {len(LINE_REPLACEMENTS)} single-phase lines to 3-phase")

    lines = text.split("\n")
    added_block, added_names, rewritten = balance_loads(lines)
    print(f"Rewrote {rewritten} existing loads with their group mean; "
          f"added {len(added_names)} loads for missing phases")

    # Added loads go before the vminpu block, their vminpu settings after its last line.
    marker = [i for i, ln in enumerate(lines) if ln.startswith(ADDED_LOADS_MARKER)]
    assert len(marker) == 1, "Could not find the vminpu block"
    last_vminpu = max(i for i, ln in enumerate(lines) if VMINPU_RE.fullmatch(ln))
    assert last_vminpu > marker[0]
    vminpu_block = ["", ADDED_VMINPU_HEADER] + [f"Load.{n}.vminpu={v}" for n, v in added_names]
    lines[last_vminpu + 1:last_vminpu + 1] = vminpu_block
    lines[marker[0]:marker[0]] = [ADDED_LOADS_HEADER, ""] + added_block

    print(f"Check: {check_balanced(lines)} single-phase load groups, all balanced")
    return "\n".join(lines)


TRANSFORMS = {LINECODE_FILE: make_linecodes, FEEDER_FILE: make_feeder}


def main():
    DST.mkdir(exist_ok=True)
    src_files = sorted(p for p in SRC.iterdir())
    assert all(p.is_file() for p in src_files), f"{SRC} has subdirectories; not supported"
    assert set(TRANSFORMS) <= {p.name for p in src_files}
    for src_file in src_files:
        dst_file = DST / src_file.name
        if src_file.name in TRANSFORMS:
            text, eol = read_text(src_file)
            write_text(dst_file, TRANSFORMS[src_file.name](text), eol)
        else:
            shutil.copyfile(src_file, dst_file)
    others = sorted(p.name for p in DST.iterdir() if p.name not in {q.name for q in src_files})
    if others:
        print(f"Left untouched (not derived from {SRC.name}): {', '.join(others)}")
    print(f"Done. Balanced feeder written to {DST}")


if __name__ == "__main__":
    main()
