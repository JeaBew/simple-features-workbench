"""Tests für das Annotationsformat (Schema v4).

Start:
    poetry run pytest tests
"""

import copy
import json
from pathlib import Path

import pytest

import annotation_io as aio
from annotation_io import InvalidAnnotation, validate_annotation


def sentences(n: int, prefix: str = "Satz") -> list[dict]:
    out, pos = [], 0
    for i in range(n):
        text = f"{prefix} {i}."
        out.append({"id": i, "begin": pos, "end": pos + len(text), "text": text})
        pos += len(text) + 1
    return out


@pytest.fixture
def data() -> dict:
    d = aio.new_annotation("JB", "ASGC", "doc", Path("o.xmi"), Path("s.xmi"), sentences(4), sentences(3, "Leicht"))
    d["alignment"] = [[0, 0, "standard"], [1, 0, "erlaeuterung"], [3, 2, "standard"]]
    d["no_match"] = {"orig": [2], "simple": [1]}
    d["status"] = "in_progress"
    return d


def stripped(sents: list[dict]) -> list[dict]:
    return [{"id": s["id"], "begin": s["begin"], "end": s["end"]} for s in sents]


# ---------------------------------------------------------------------------
# Prüfung
# ---------------------------------------------------------------------------

def test_new_annotation_is_valid():
    validate_annotation(aio.new_annotation("JB", "ASGC", "doc", Path("o"), Path("s"), sentences(2), sentences(2)))


def test_fixture_is_valid(data):
    validate_annotation(data)


def _set(path: str, value):
    def apply(d: dict) -> None:
        *parents, last = path.split(".")
        obj = d
        for p in parents:
            obj = obj[int(p)] if isinstance(obj, list) else obj[p]
        if isinstance(obj, list):
            obj[int(last)] = value
        else:
            obj[last] = value
    return apply


BREAKAGES = {
    "alte Schema-Version": _set("schema_version", 3),
    "unbekannter Status": _set("status", "fertig"),
    "Kante außerhalb Original": _set("alignment", [[4, 0, "standard"]]),
    "Kante außerhalb LS": _set("alignment", [[0, 3, "standard"]]),
    "Kante ohne Art": _set("alignment", [[0, 0]]),
    "unbekannte Kantenart": _set("alignment", [[0, 0, "zusammenfassung"]]),
    "Kanten-ID ist bool": _set("alignment", [[True, 0, "standard"]]),
    "no_match doppelt": _set("no_match", {"orig": [2, 2], "simple": []}),
    "no_match zu groß": _set("no_match", {"orig": [], "simple": [3]}),
    "no_match fehlt": _set("no_match", None),
    "Satzliste kaputt": _set("orig_sentences", [{"id": 1, "begin": 0, "end": 3}]),
}


@pytest.mark.parametrize("name", BREAKAGES)
def test_invalid(data, name):
    BREAKAGES[name](data)
    with pytest.raises(InvalidAnnotation):
        validate_annotation(data)


@pytest.mark.parametrize("value", [None, [], "x", 3])
def test_invalid_top_level(value):
    with pytest.raises(InvalidAnnotation):
        validate_annotation(value)


# ---------------------------------------------------------------------------
# Migration
# ---------------------------------------------------------------------------

def v2_file(status: str = "in_progress") -> dict:
    return {
        "schema_version": 2, "annotator": "JB", "corpus": "ASGC", "doc": "doc",
        "orig_file": "o.xmi", "simple_file": "s.xmi",
        "orig_sentences": stripped(sentences(3)),
        "simple_sentences": stripped(sentences(2, "Leicht")),
        "alignment": [[0, 0, "standard"], [1, 1, "erlaeuterung"]],
        "no_match": {"orig": [2], "simple": []},
        "status": status,
        "updated": "2026-11-20T14:03:11",
    }


def v3_file(phase: str = "alignment", unlocked: bool = True) -> dict:
    d = v2_file()
    del d["status"]
    d.update({
        "schema_version": 3,
        "phase": phase,
        "phase_times": {"ls_unlocked": "2026-11-23T13:46:35"} if unlocked else {"started": "2026-11-23T13:00:00"},
        "suggestions": None,
        "key_statements": [{"id": "K1", "text": "test", "orig": [2], "source": "manual",
                            "llm_id": None, "after_ls": True}],
        "key_statements_at_unlock": [] if unlocked else None,
        "coverage": {},
        "legacy": True,
    })
    if not unlocked:
        d["simple_sentences"] = []
        d["alignment"] = []
        d["no_match"] = {"orig": [], "simple": []}
    return d


def test_migrate_v2():
    d = v2_file()
    aio.migrate_annotation(d)
    validate_annotation(d)
    assert d["schema_version"] == 4
    assert {k: v for k, v in d.items() if k != "schema_version"} == {
        k: v for k, v in v2_file().items() if k != "schema_version"
    }


def test_migrate_v1_pairs():
    d = v2_file()
    d["schema_version"] = 1
    d["alignment"] = [[0, 0], [1, 1]]
    aio.migrate_annotation(d)
    validate_annotation(d)
    assert d["alignment"] == [[0, 0, "standard"], [1, 1, "standard"]]


@pytest.mark.parametrize("phase, status", [
    ("alignment", "in_progress"), ("abdeckung", "in_progress"),
    ("kernaussagen", "in_progress"), ("done", "done"),
])
def test_migrate_v3_removes_key_statements(phase, status):
    d = v3_file(phase)
    aio.migrate_annotation(d)
    validate_annotation(d)
    assert d["status"] == status
    assert d["alignment"] == v2_file()["alignment"]
    assert d["no_match"] == v2_file()["no_match"]
    for key in ("phase", "phase_times", "suggestions", "key_statements",
                "key_statements_at_unlock", "coverage", "legacy"):
        assert key not in d


def test_migrate_v3_locked_and_attach():
    """v3-Datei, bei der der leichte Text noch verborgen war: keine LS-Sätze gespeichert."""
    d = v3_file("kernaussagen", unlocked=False)
    aio.migrate_annotation(d)
    validate_annotation(d)
    assert d["status"] == "new"
    assert aio.attach_texts(d, sentences(3), sentences(2, "Leicht"))
    assert len(d["simple_sentences"]) == 2
    validate_annotation(d)


def test_migrate_leaves_v4_alone(data):
    before = copy.deepcopy(data)
    aio.migrate_annotation(data)
    assert data == before


def test_existing_annotation_files_still_load():
    """Die echten Dateien im Projekt müssen sich migrieren und prüfen lassen."""
    files = [f for f in sorted(aio.ANNOTATION_DIR.glob("*/*/*.json")) if not f.parts[-3].startswith("_")]
    if not files:
        pytest.skip("Keine Annotationsdateien vorhanden.")
    for f in files:
        assert aio.read_annotation(f) is not None, f


# ---------------------------------------------------------------------------
# Lesen, Schreiben, Texte
# ---------------------------------------------------------------------------

def test_roundtrip_without_texts(tmp_path, data):
    path = tmp_path / "JB" / "ASGC" / "doc.json"
    aio.write_annotation(path, data)
    raw = path.read_text(encoding="utf-8")
    assert "Satz 0." not in raw and "Leicht 0." not in raw
    assert not list(path.parent.glob("*.tmp"))
    assert aio.annotation_content(aio.read_annotation(path)) == aio.annotation_content(data)


def test_write_refuses_invalid_data(tmp_path, data):
    data["alignment"] = [[0, 9, "standard"]]
    path = tmp_path / "doc.json"
    with pytest.raises(InvalidAnnotation):
        aio.write_annotation(path, data)
    assert not path.exists()


def test_read_missing_and_broken(tmp_path):
    assert aio.read_annotation(tmp_path / "fehlt.json") is None
    broken = tmp_path / "kaputt.json"
    broken.write_text("{nicht json", encoding="utf-8")
    with pytest.raises(InvalidAnnotation):
        aio.read_annotation(broken)


def test_attach_texts_detects_changed_boundaries(data):
    d = aio.strip_texts(data)
    assert aio.attach_texts(d, sentences(4), sentences(3, "Leicht"))
    assert d["simple_sentences"][0]["text"] == "Leicht 0."
    assert not aio.attach_texts(d, sentences(4), sentences(3, "Anders lang"))


def test_content_ignores_texts_and_timestamp(data):
    other = copy.deepcopy(aio.strip_texts(data))
    other["updated"] = "2030-01-01T00:00:00"
    assert aio.annotation_content(other) == aio.annotation_content(data)
    other["status"] = "done"
    assert aio.annotation_content(other) != aio.annotation_content(data)


def test_doc_status(tmp_path, data):
    path = tmp_path / "doc.json"
    assert aio.doc_status(path) == "new"
    aio.write_annotation(path, data)
    assert aio.doc_status(path) == "in_progress"
    path.write_text(json.dumps({"schema_version": 4}), encoding="utf-8")
    assert aio.doc_status(path) == "invalid"


def test_list_annotators_skips_internal_folders(tmp_path, monkeypatch):
    for name in ("JB", "_intern", "AB"):
        (tmp_path / name).mkdir()
    monkeypatch.setattr(aio, "ANNOTATION_DIR", tmp_path)
    assert aio.list_annotators() == ["AB", "JB"]
