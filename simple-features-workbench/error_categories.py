"""Eigene Einordnung der NLI-Fehler in Kategorien (Fehleranalyse im Annotationstool).

Gespeichert wird je Annotator und Korpus in
    annotations/_error_categories/<Annotator>/<Korpus>.json
(der Unterstrich sorgt dafür, dass der Ordner nicht als Annotator gilt).

Die Einordnung gehört zum Satzpaar, nicht zum Modell: "O3 → S5 ist eine freie
Umformulierung" gilt für jedes Modell, das sich hier irrt. Zu jedem Eintrag werden die
Satzgrenzen (Spans) gespeichert. Ändern sich die Sätze später (neue CAS-Dateien), gilt
der Eintrag als veraltet und wird nicht mehr angezeigt, bleibt aber in der Datei.

Dateiformat:
    {"version": 1, "annotator": ..., "corpus": ...,
     "entries": {"<doc>|<i>|<j>": {"category": ..., "note": ..., "orig_span": [b, e],
                                    "simple_span": [b, e], "updated": ISO-Zeit}}}
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import annotation_io

FOLDER_NAME = "_error_categories"
VERSION = 1

# Reihenfolge = Reihenfolge in der Auswahl. Neue Kategorien einfach ergänzen; gespeicherte
# Einträge mit unbekannter Kategorie werden trotzdem angezeigt.
CATEGORIES: dict[str, str] = {
    "Freie Umformulierung": "gleicher Inhalt, ganz andere Wörter (z. B. Deich erhöht -> Damm "
                            "höher gemacht)",
    "Fehlender Kontext": "LS-Satz bezieht sich auf einen Vorsatz (\"Sie\", \"Dort\", \"Das\")",
    "Zusatzinformation im LS-Satz": "LS-Satz enthält etwas, das im Originalsatz nicht steht",
    "Allgemeinwissen / Erklärung": "LS-Satz ist allgemein gültig oder erklärt einen Begriff",
    "Inhalt in anderem Originalsatz": "Modell verbindet einen Satz, der dasselbe sagt wie der "
                                      "annotierte",
    "Teilinhalt": "nur ein Teil des LS-Satzes folgt aus dem Originalsatz",
    "Annotation fraglich": "eigentlich hat das Modell recht",
    "Eindeutiger Modellfehler": "kein besonderer Grund erkennbar",
    "Sonstiges": "siehe Notiz",
}


def categories_path(annotator: str, corpus: str, annotation_dir: Path | None = None) -> Path:
    base = annotation_dir or annotation_io.ANNOTATION_DIR
    return base / FOLDER_NAME / annotator / f"{corpus}.json"


def load_entries(annotator: str, corpus: str,
                 annotation_dir: Path | None = None) -> dict[str, dict[str, Any]]:
    path = categories_path(annotator, corpus, annotation_dir)
    if not path.exists():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    return dict(data.get("entries", {}))


def save_entries(annotator: str, corpus: str, entries: dict[str, dict[str, Any]],
                 annotation_dir: Path | None = None) -> None:
    path = categories_path(annotator, corpus, annotation_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = {"version": VERSION, "annotator": annotator, "corpus": corpus,
            "entries": dict(sorted(entries.items()))}
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def is_current(entry: dict[str, Any], orig_span: list[int], simple_span: list[int]) -> bool:
    return entry.get("orig_span") == orig_span and entry.get("simple_span") == simple_span


def apply_changes(entries: dict[str, dict[str, Any]],
                  changes: dict[str, tuple[str | None, str, list[int], list[int]]],
                  ) -> dict[str, dict[str, Any]]:
    """Änderungen übernehmen: key -> (Kategorie oder None, Notiz, orig_span, simple_span).

    Ohne Kategorie und ohne Notiz wird der Eintrag gelöscht. Gibt das neue Dict zurück.
    """
    out = dict(entries)
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    for key, (category, note, orig_span, simple_span) in changes.items():
        note = (note or "").strip()
        if not category and not note:
            out.pop(key, None)
            continue
        out[key] = {"category": category or None, "note": note, "orig_span": orig_span,
                    "simple_span": simple_span, "updated": now}
    return out
