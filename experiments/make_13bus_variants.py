"""
Create the DY variant of the IEEE 13-node test feeder.

Reads data/13Bus/ (the unmodified OpenDSS model) and writes data/13Bus-DY/ next to it (both
located relative to this script), following the constructions of the 34- and 123-bus
variants (see data/README.md):
  1. XFM1 (633-634, 4.16/0.48 kV) wye-wye -> delta-wye, as XFM1 of 34Bus-DY.
  2. The switch 671-692 -> a near-ideal 4.16/4.16 kV delta-wye transformer, defined like the
     transformers that replace the switches of IEEE_123_Bus-DY.
The substation transformer (115 kV delta / 4.16 kV wye) is delta-wye already, so with the
feeder rooted at sourcebus the network has three delta-wye transformers.

The output is deterministic: rerunning the script rewrites byte-identical files. It writes
only the files listed here, and deletes nothing. DSS files keep the CRLF line endings of the
upstream model.
"""

from pathlib import Path

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
SRC = DATA_DIR / "13Bus"
DST_DY = DATA_DIR / "13Bus-DY"

FEEDER_FILE = "IEEE13Nodeckt.dss"
COPIED_FILES = ["Master.dss", "IEEELineCodes.dss", "IEEE13Node_BusXY.csv"]

DY_REPLACEMENTS = [
    ("New Transformer.XFM1  Phases=3   Windings=2  XHL=2\n"
     "~ wdg=1 bus=633       conn=Wye kv=4.16    kva=500    %r=.55 \n",
     "! 13Bus-DY: primary changed from wye to delta\n"
     "New Transformer.XFM1  Phases=3   Windings=2  XHL=2\n"
     "~ wdg=1 bus=633       conn=Delta kv=4.16    kva=500    %r=.55 \n"),
    ("New Line.671692    Phases=3 Bus1=671   Bus2=692  Switch=y  r1=1e-4 r0=1e-4 x1=0.000 x0=0.000 c1=0.000 c0=0.000\n",
     "! 13Bus-DY: the switch is replaced by a near-ideal delta-wye transformer, as in IEEE_123_Bus-DY\n"
     "New Transformer.671692 phases=3 windings=2 buses=[671.1.2.3, 692.1.2.3] conns=[delta, wye] "
     "kVs=[4.16, 4.16] kVAs=[5000, 5000] taps=[1, 1] XHL=0.01 %Rs=[0.0001, 0.0001]\n"),
]


def read_text(path):
    """Return (text with '\\n' line endings, original line ending)."""
    raw = path.read_bytes().decode("utf-8")
    eol = "\r\n" if "\r\n" in raw else "\n"
    text = raw.replace("\r\n", "\n")
    assert text.replace("\n", eol) == raw, f"{path.name}: mixed line endings"
    return text, eol


def replace_once(text, old, new):
    assert text.count(old) == 1, f"Expected exactly one occurrence of:\n  {old!r}"
    return text.replace(old, new)


def write_variant(dst, text, eol, header):
    dst.mkdir(exist_ok=True)
    for name in COPIED_FILES:
        (dst / name).write_bytes((SRC / name).read_bytes())
    text = replace_once(text, "Clear \n", f"{header}\nClear \n")
    (dst / FEEDER_FILE).write_bytes(text.replace("\n", eol).encode("utf-8"))
    print(f"Wrote {dst}")


def main():
    text, eol = read_text(SRC / FEEDER_FILE)
    for old, new in DY_REPLACEMENTS:
        text = replace_once(text, old, new)
    write_variant(DST_DY, text, eol,
                  "! 13Bus-DY: the IEEE 13-node feeder with delta-wye transformers; generated from\n"
                  "! 13Bus by experiments/make_13bus_variants.py. Changes are marked '13Bus-DY'.")


if __name__ == "__main__":
    main()
