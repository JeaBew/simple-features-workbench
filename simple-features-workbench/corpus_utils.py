"""Gemeinsame Helfer für app.py und annotationtool.py.

Bewusst ohne Streamlit- und NLI-Imports, damit das Modul schnell lädt.
"""

from pathlib import Path
from typing import Any

from py_lift.utils.core import load_cas_from_xmi_with_lift_ts

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CACHE_DIR = PROJECT_ROOT / "data_preparation" / "cache"

SENTENCE_TYPE_NAME = "de.tudarmstadt.ukp.dkpro.core.api.segmentation.type.Sentence"

# Anzeigename: (Ordner Original, Kennung Original, Ordner Vereinfacht, Kennung Vereinfacht)
# Leere Kennung = Dateinamen sind in beiden Ordnern identisch.
PAIRED_CORPORA: dict[str, tuple[str, str, str, str]] = {
    "ASGC": ("data-asgc-orig", "AS", "data-asgc-easy", "LS"),
    "DEplain": ("data-deplain-orig", "", "data-deplain-plain", ""),
    "German4All": ("data-german4all-orig", "", "data-german4all-easy", ""),
    # 20 ausgedachte Lokalnachrichten + Leichte Sprache, siehe
    # data_preparation/preparation/build_testkorpus.py
    "Testkorpus": ("data-testkorpus-orig", "", "data-testkorpus-easy", ""),
}


def get_cas_files(corpus_dir: Path) -> list[Path]:
    """Return all CAS/XMI files in a corpus directory."""
    return sorted([
        p for p in corpus_dir.iterdir()
        if p.is_file() and p.suffix.lower() == ".xmi"
    ])


def index_by_base(files: list[Path], tag: str) -> dict[str, Path]:
    """Schlüssel: Dateiname ohne '_<tag>'-Endung und ohne '__<TAG>__' in der Mitte."""
    if not tag:
        return {p.stem: p for p in files}

    result: dict[str, Path] = {}
    for p in files:
        stem = p.stem
        if not stem.lower().endswith(f"_{tag.lower()}"):
            continue
        stem = stem[: -(len(tag) + 1)]
        stem = stem.replace(f"__{tag.upper()}__", "__X__", 1)
        result[stem] = p
    return result


def get_corpus_dirs(corpus_name: str) -> tuple[Path, Path]:
    """(Ordner Original, Ordner Vereinfacht) eines gepaarten Korpus."""
    orig_dir_name, _, easy_dir_name, _ = PAIRED_CORPORA[corpus_name]
    return CACHE_DIR / orig_dir_name, CACHE_DIR / easy_dir_name


def get_indexed_files(corpus_name: str) -> tuple[dict[str, Path], dict[str, Path]]:
    """Original- und vereinfachte Dateien, jeweils nach gemeinsamem Basisnamen indiziert."""
    _, orig_tag, _, easy_tag = PAIRED_CORPORA[corpus_name]
    orig_dir, easy_dir = get_corpus_dirs(corpus_name)
    return (
        index_by_base(get_cas_files(orig_dir), orig_tag),
        index_by_base(get_cas_files(easy_dir), easy_tag),
    )


def get_paired_files(corpus_name: str) -> dict[str, tuple[Path, Path]]:
    """Basisname -> (Originaldatei, vereinfachte Datei), nur Dokumente mit beiden Versionen."""
    orig_files, easy_files = get_indexed_files(corpus_name)
    return {
        base: (orig_files[base], easy_files[base])
        for base in sorted(orig_files.keys() & easy_files.keys())
    }


def load_sentences(xmi_path: Path) -> list[dict[str, Any]]:
    """Sätze aus der CAS in Dokumentreihenfolge. Die ID ist die Position (0, 1, 2, …)."""
    cas = load_cas_from_xmi_with_lift_ts(xmi_path)
    sofa = cas.sofa_string or ""
    sentences = sorted(cas.select(SENTENCE_TYPE_NAME), key=lambda s: (s.begin, s.end))
    return [
        {"id": i, "begin": int(s.begin), "end": int(s.end), "text": sofa[s.begin:s.end]}
        for i, s in enumerate(sentences)
    ]
