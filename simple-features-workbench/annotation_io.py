"""Datenformat der Annotationen: Schema, Prüfung, Migration, Lesen und Schreiben.

Bewusst ohne Streamlit-Import, damit sich alles ohne laufende App testen lässt.

Pro Annotator:in, Korpus und Dokument gibt es eine JSON-Datei:
    annotations/<annotator>/<korpus>/<dokument>.json

Schema v4 (Satztexte stehen nie in der Datei, nur id/begin/end):
{
  "schema_version": 4,
  "annotator": "JB", "corpus": "ASGC", "doc": "…", "orig_file": "…", "simple_file": "…",
  "orig_sentences":   [{"id": 0, "begin": 0, "end": 179}, …],
  "simple_sentences": [{"id": 0, "begin": 0, "end": 77}, …],
  "alignment": [[orig_id, simple_id, art], …],
  "no_match": {"orig": [], "simple": []},
  "status": "new" | "in_progress" | "done",
  "updated": ISO | null
}
Satz-IDs sind die Positionen der CAS-Sätze im Dokument (0, 1, 2, …).
"""

import json
from datetime import datetime
from pathlib import Path
from typing import Any

from corpus_utils import PROJECT_ROOT

ANNOTATION_DIR = PROJECT_ROOT / "annotations"
SCHEMA_VERSION = 4

# Arten von Verbindungen. Ein neuer Eintrag hier wird von Prüfung, Speicherung und
# Visualisierung automatisch übernommen. "dash" = SVG-Strichmuster (None = durchgezogen).
LINK_TYPES: dict[str, dict[str, Any]] = {
    "standard": {"label": "Standard", "short": "", "dash": None},
    "erlaeuterung": {"label": "Erläuterung", "short": "Erl.", "dash": "7 5"},
}
DEFAULT_LINK_TYPE = "standard"
ELABORATION = "erlaeuterung"

VALID_STATUSES = ("new", "in_progress", "done")

# Felder, die es nur in Schema v3 gab (Kernaussagen, wieder entfernt)
_V3_ONLY_FIELDS = (
    "phase", "phase_times", "suggestions", "key_statements",
    "key_statements_at_unlock", "coverage", "legacy",
)


class InvalidAnnotation(ValueError):
    """Annotationsdatei ist kaputt oder enthält unerwartete Werte."""


def annotation_path(annotator: str, corpus_name: str, doc: str) -> Path:
    return ANNOTATION_DIR / annotator / corpus_name / f"{doc}.json"


def now_iso() -> str:
    return datetime.now().isoformat(timespec="seconds")


# ---------------------------------------------------------------------------
# Prüfung
# ---------------------------------------------------------------------------

def is_int(x: Any) -> bool:
    # bool ist in Python eine Unterklasse von int, soll hier aber nicht durchgehen
    return type(x) is int


def _valid_id_list(ids: Any, n: int) -> bool:
    """Liste eindeutiger Satz-IDs im Bereich 0..n-1."""
    return (
        isinstance(ids, list)
        and all(is_int(i) and 0 <= i < n for i in ids)
        and len(set(ids)) == len(ids)
    )


def _validate_sentences(data: dict[str, Any], side: str) -> int:
    sentences = data.get(side)
    if not isinstance(sentences, list):
        raise InvalidAnnotation(f"'{side}' fehlt oder ist keine Liste.")
    for pos, sent in enumerate(sentences):
        if not (
                isinstance(sent, dict)
                and all(is_int(sent.get(k)) for k in ("id", "begin", "end"))
                and sent["id"] == pos
        ):
            raise InvalidAnnotation(f"'{side}'[{pos}] hat keine gültigen Werte für id/begin/end.")
    return len(sentences)


def validate_annotation(data: Any) -> None:
    """Struktur und Wertebereiche prüfen. Wirft InvalidAnnotation mit einer lesbaren Meldung."""
    if not isinstance(data, dict):
        raise InvalidAnnotation("Oberste Ebene ist kein JSON-Objekt.")
    if data.get("schema_version") != SCHEMA_VERSION:
        raise InvalidAnnotation(f"Unbekannte Schema-Version: {data.get('schema_version')!r:.30}")

    n_orig = _validate_sentences(data, "orig_sentences")
    n_simple = _validate_sentences(data, "simple_sentences")

    alignment = data.get("alignment")
    if not isinstance(alignment, list):
        raise InvalidAnnotation("'alignment' fehlt oder ist keine Liste.")
    for edge in alignment:
        if not (
                isinstance(edge, list) and len(edge) == 3
                and is_int(edge[0]) and is_int(edge[1])
                and 0 <= edge[0] < n_orig and 0 <= edge[1] < n_simple
                and isinstance(edge[2], str) and edge[2] in LINK_TYPES
        ):
            raise InvalidAnnotation(f"Ungültige Kante in 'alignment': {edge!r:.60}")

    no_match = data.get("no_match")
    if not isinstance(no_match, dict):
        raise InvalidAnnotation("'no_match' fehlt oder ist kein Objekt.")
    for key, n in (("orig", n_orig), ("simple", n_simple)):
        if not _valid_id_list(no_match.get(key), n):
            raise InvalidAnnotation(f"'no_match.{key}' enthält ungültige Satz-IDs.")

    if data.get("status") not in VALID_STATUSES:
        raise InvalidAnnotation(f"Unbekannter Status: {data.get('status')!r:.30}")


# ---------------------------------------------------------------------------
# Migration
# ---------------------------------------------------------------------------

def migrate_annotation(data: Any) -> None:
    """Ältere Formate schrittweise in das aktuelle umwandeln (geschrieben wird erst beim Speichern).

    v1 -> v2: Kanten waren Paare [orig_id, simple_id] ohne Art -> werden zu "standard".
    v2 -> v4: keine Änderung am Inhalt.
    v3 -> v4: v3 hatte Kernaussagen und Schritte; beides wird entfernt, "phase" wird
              wieder zu "status". Alignment und "kein Gegenstück" bleiben erhalten.
    """
    if not isinstance(data, dict):
        return
    version = data.get("schema_version", 1)
    if not is_int(version) or version >= SCHEMA_VERSION:
        return

    if version < 2 and isinstance(data.get("alignment"), list):
        data["alignment"] = [
            [*edge, DEFAULT_LINK_TYPE] if isinstance(edge, list) and len(edge) == 2 else edge
            for edge in data["alignment"]
        ]

    if version == 3:
        phase = data.get("phase")
        if phase == "done":
            data["status"] = "done"
        elif data.get("alignment") or any((data.get("no_match") or {}).values()):
            data["status"] = "in_progress"
        else:
            data["status"] = "new"
        for key in _V3_ONLY_FIELDS:
            data.pop(key, None)

    data["schema_version"] = SCHEMA_VERSION


# ---------------------------------------------------------------------------
# Lesen und Schreiben
# ---------------------------------------------------------------------------

def read_annotation(path: Path) -> dict[str, Any] | None:
    """Annotation laden, migrieren und prüfen. None, wenn es die Datei nicht gibt."""
    if not path.is_file():
        return None
    try:
        with path.open(encoding="utf-8") as f:
            data = json.load(f)
    except (json.JSONDecodeError, UnicodeDecodeError) as e:
        raise InvalidAnnotation(f"Kein gültiges JSON ({e}).") from e
    migrate_annotation(data)
    validate_annotation(data)
    return data


def strip_texts(data: dict[str, Any]) -> dict[str, Any]:
    """Kopie ohne Satztexte: pro Satz nur id, begin, end."""
    out = dict(data)
    for side in ("orig_sentences", "simple_sentences"):
        out[side] = [{"id": s["id"], "begin": s["begin"], "end": s["end"]} for s in data[side]]
    return out


def attach_texts(
        data: dict[str, Any],
        orig_sentences: list[dict[str, Any]],
        simple_sentences: list[dict[str, Any]],
) -> bool:
    """Satztexte aus der CAS einsetzen. Gibt False zurück, wenn die Satzgrenzen nicht passen.

    Eine leere gespeicherte Liste vereinfachter Sätze ohne Bezüge darauf gilt als passend.
    Das kommt nur in v3-Dateien vor, bei denen der leichte Text noch verborgen war.
    """
    stored = strip_texts(data)
    if not stored["simple_sentences"] and not data["alignment"] and not data["no_match"]["simple"]:
        stored["simple_sentences"] = [
            {"id": s["id"], "begin": s["begin"], "end": s["end"]} for s in simple_sentences
        ]
    matches = stored == strip_texts(
        {**data, "orig_sentences": orig_sentences, "simple_sentences": simple_sentences}
    )
    data["orig_sentences"] = orig_sentences
    data["simple_sentences"] = simple_sentences
    return matches


def write_annotation(path: Path, data: dict[str, Any]) -> None:
    """Prüfen und atomar schreiben (erst .tmp, dann umbenennen)."""
    out = strip_texts(data)
    validate_annotation(out)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    tmp.replace(path)


def new_annotation(
        annotator: str,
        corpus_name: str,
        doc: str,
        orig_path: Path,
        simple_path: Path,
        orig_sentences: list[dict[str, Any]],
        simple_sentences: list[dict[str, Any]],
) -> dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "annotator": annotator,
        "corpus": corpus_name,
        "doc": doc,
        "orig_file": orig_path.name,
        "simple_file": simple_path.name,
        "orig_sentences": orig_sentences,
        "simple_sentences": simple_sentences,
        "alignment": [],
        "no_match": {"orig": [], "simple": []},
        "status": "new",
        "updated": None,
    }


def annotation_content(data: dict[str, Any]) -> str:
    """Vergleichsschlüssel für 'hat sich etwas geändert?' (ohne Satztexte und Zeitstempel)."""
    content = strip_texts(data)
    content.pop("updated", None)
    return json.dumps(content, sort_keys=True, ensure_ascii=False)


def doc_status(path: Path) -> str:
    """Für die Dokumentliste: 'new', 'in_progress', 'done' oder 'invalid'."""
    try:
        data = read_annotation(path)
    except InvalidAnnotation:
        return "invalid"
    return data["status"] if data else "new"


def list_annotators() -> list[str]:
    if not ANNOTATION_DIR.is_dir():
        return []
    return sorted(p.name for p in ANNOTATION_DIR.iterdir() if p.is_dir() and not p.name.startswith("_"))
