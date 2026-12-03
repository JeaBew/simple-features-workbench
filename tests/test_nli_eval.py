"""Tests für den Abgleich NLI ↔ Annotation (nli_eval.py).

Start:
    poetry run pytest tests
"""

import json
from pathlib import Path

import pytest

import annotation_io as aio
import nli_eval as ne
import nli_models as nm


def sentences(n: int, prefix: str) -> list[dict]:
    out, pos = [], 0
    for i in range(n):
        text = f"{prefix} {i}."
        out.append({"id": i, "begin": pos, "end": pos + len(text), "text": text})
        pos += len(text) + 1
    return out


def probs(p_ent: float) -> list[float]:
    return [p_ent, round(1 - p_ent, 5), 0.0]


# 3 Originalsätze, 3 vereinfachte Sätze.
# Annotation: 0→0 standard, 0→1 erlaeuterung, 1→2 standard, Original 2 ohne Gegenstück.
FORWARD = [
    [0.9, 0.2, 0.1],   # 0→0 gefunden, 0→1 (Erläuterung) übersehen
    [0.1, 0.6, 0.4],   # 1→1 fälschlich, 1→2 übersehen bei 0.5
    [0.0, 0.0, 0.7],   # 2→2 fälschlich, Original 2 ist "kein Gegenstück"
]
# Kontext-Variante: Vorsatz S(j-1) + Original i ⊨ S j (Spalte 0 ohne Vorsatz)
CONTEXT = [
    [None, 0.95, 0.2],
    [None, 0.1, 0.9],
    [None, 0.1, 0.95],
]
PREV_ALONE = [None, 0.5, 0.1]  # S0 ⊨ S1 schon allein (>= 0.3), S1 ⊨ S2 nicht

BACKWARD = [
    [0.1, 0.8, 0.0],
    [0.0, 0.0, 0.3],
    [0.0, 0.0, 0.0],
]


def make_annotation(status: str = "done") -> dict:
    orig, simple = sentences(3, "O"), sentences(3, "L")
    data = aio.new_annotation("JB", "Test", "doc", Path("o.xmi"), Path("s.xmi"), orig, simple)
    data["alignment"] = [[0, 0, "standard"], [0, 1, "erlaeuterung"], [1, 2, "standard"]]
    data["no_match"] = {"orig": [2], "simple": []}
    data["status"] = status
    return data


def make_nli(reverse: bool = True, context: bool = True) -> dict:
    orig, simple = sentences(3, "O"), sentences(3, "L")
    return {
        "schema_version": 2,
        "orig_sentences": [s["text"] for s in orig],
        "simple_sentences": [s["text"] for s in simple],
        "orig_spans": [[s["begin"], s["end"]] for s in orig],
        "simple_spans": [[s["begin"], s["end"]] for s in simple],
        "orig_to_simple": [[probs(p) for p in row] for row in FORWARD],
        "simple_to_orig": [[probs(p) for p in row] for row in BACKWARD] if reverse else None,
        "orig_to_simple_ctx": [[probs(p) if p is not None else None for p in row]
                               for row in CONTEXT] if context else None,
        "simple_prev_to_simple": [probs(p) if p is not None else None for p in PREV_ALONE]
        if context else None,
    }


@pytest.fixture
def loaded() -> ne.LoadedDoc:
    return ne.LoadedDoc("doc", make_annotation(), make_nli())


# --------------------------------------------------------------------------- Counts

def test_counts_metrics():
    c = ne.Counts(tp=2, fp=1, fn=3)
    assert c.precision == pytest.approx(2 / 3)
    assert c.recall == pytest.approx(2 / 5)
    assert c.f1 == pytest.approx(2 * (2 / 3) * (2 / 5) / (2 / 3 + 2 / 5))


def test_counts_undefined_and_zero():
    assert ne.Counts().precision is None
    assert ne.Counts().recall is None
    assert ne.Counts().f1 is None
    assert ne.Counts(tp=0, fp=2, fn=1).f1 == 0.0


def test_counts_add():
    assert ne.Counts(1, 2, 3) + ne.Counts(4, 5, 6) == ne.Counts(5, 7, 9)


# --------------------------------------------------------------------------- Dokument

def test_compare_document_at_half(loaded):
    d = ne.compare_document(loaded, threshold=0.5)
    assert d.predicted_edges == {(0, 0), (1, 1), (2, 2)}
    assert {(p.i, p.j) for p in d.true_positives} == {(0, 0)}
    assert {(p.i, p.j) for p in d.false_positives} == {(1, 1), (2, 2)}
    assert {(p.i, p.j) for p in d.false_negatives} == {(0, 1), (1, 2)}
    assert d.counts == ne.Counts(tp=1, fp=2, fn=2)


def test_threshold_is_inclusive(loaded):
    d = ne.compare_document(loaded, threshold=0.6)
    assert (1, 1) in d.predicted_edges


def test_recall_by_type(loaded):
    rec = ne.compare_document(loaded, threshold=0.5).recall_by_type()
    assert rec["standard"] == (1, 2)
    assert rec["erlaeuterung"] == (0, 1)
    rec_low = ne.compare_document(loaded, threshold=0.2).recall_by_type()
    assert rec_low["erlaeuterung"] == (1, 1)


def test_no_match_counts(loaded):
    d = ne.compare_document(loaded, threshold=0.5)
    # Original 2: Annotation "kein Gegenstück", Modell findet 2→2 -> fn
    assert d.no_match_counts("orig") == ne.Counts(tp=0, fp=0, fn=1)
    d_high = ne.compare_document(loaded, threshold=0.95)
    # nichts vorhergesagt: Original 2 -> tp, Original 0 und 1 (verbunden) -> fp
    assert d_high.no_match_counts("orig") == ne.Counts(tp=1, fp=2, fn=0)


def test_no_match_ignores_unannotated_sentences():
    ann = make_annotation()
    ann["no_match"] = {"orig": [], "simple": []}  # Original 2 weder verbunden noch markiert
    d = ne.compare_document(ne.LoadedDoc("doc", ann, make_nli()), threshold=0.95)
    assert d.no_match_counts("orig") == ne.Counts(tp=0, fp=2, fn=0)


def test_directions(loaded):
    rev = ne.score_matrix(loaded.nli, "simple_to_orig")
    assert rev[0][1] == 0.8
    both = ne.score_matrix(loaded.nli, "either")
    assert both[0][1] == 0.8 and both[0][0] == 0.9
    d = ne.compare_document(loaded, threshold=0.5, direction="either")
    assert (0, 1) in {(p.i, p.j) for p in d.true_positives}


def test_missing_reverse_direction():
    nli = make_nli(reverse=False)
    with pytest.raises(ValueError):
        ne.score_matrix(nli, "simple_to_orig")
    with pytest.raises(ValueError):
        ne.score_matrix(nli, "rueckwaerts")


def test_pair_texts(loaded):
    pair = next(p for p in ne.scored_pairs(loaded) if (p.i, p.j) == (1, 2))
    assert (pair.orig_text, pair.simple_text, pair.gold_type) == ("O 1.", "L 2.", "standard")


# --------------------------------------------------------------------------- Kompatibilität

def test_incompatibility():
    ann, nli = make_annotation(), make_nli()
    assert ne.incompatibility(ann, nli) is None
    nli["simple_spans"][0] = [0, 99]
    assert "vereinfachte" in ne.incompatibility(ann, nli)
    del nli["orig_spans"]
    assert "altes Format" in ne.incompatibility(ann, nli)


# --------------------------------------------------------------------------- Korpus laden

@pytest.fixture
def corpus_dirs(tmp_path, monkeypatch):
    ann_dir, nli_dir = tmp_path / "annotations", tmp_path / "nli"
    monkeypatch.setattr(ne, "NLI_CACHE_DIR", nli_dir)
    (nli_dir / ne.DEFAULT_MODEL / "Test").mkdir(parents=True)

    def add(doc: str, status: str = "done", with_nli: bool = True, broken_spans: bool = False,
            model: str = ne.DEFAULT_MODEL, forward: list | None = None, folder_name: str = "Test"):
        ann = make_annotation(status)
        ann["doc"] = doc
        _write(ann_dir / "JB" / "Test" / f"{doc}.json", ann)
        if with_nli:
            nli = make_nli()
            if forward is not None:
                nli["orig_to_simple"] = [[probs(p) for p in row] for row in forward]
            if broken_spans:
                nli["orig_spans"][0] = [1, 2]
            folder = nli_dir / model / folder_name
            folder.mkdir(parents=True, exist_ok=True)
            (folder / f"{doc}.json").write_text(json.dumps(nli), encoding="utf-8")

    return ann_dir, add


def _write(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    aio.write_annotation(path, data)


def test_load_corpus_and_skips(corpus_dirs):
    ann_dir, add = corpus_dirs
    add("a")
    add("b", status="in_progress")
    add("c", with_nli=False)
    add("d", broken_spans=True)
    loaded = ne.load_corpus("JB", "Test", annotation_dir=ann_dir)
    assert [d.doc for d in loaded.docs] == ["a"]
    assert set(loaded.skipped) == {"b", "c", "d"}
    assert "nicht fertig" in loaded.skipped["b"]
    assert "kein NLI" in loaded.skipped["c"]

    with_unfinished = ne.load_corpus("JB", "Test", only_done=False, annotation_dir=ann_dir)
    assert [d.doc for d in with_unfinished.docs] == ["a", "b"]


def test_load_corpus_missing_folder(tmp_path):
    loaded = ne.load_corpus("niemand", "Test", annotation_dir=tmp_path)
    assert loaded.docs == [] and loaded.skipped == {}


def test_compare_corpus_sums(corpus_dirs):
    ann_dir, add = corpus_dirs
    add("a")
    add("b")
    cmp = ne.compare_corpus(ne.load_corpus("JB", "Test", annotation_dir=ann_dir), 0.5)
    assert cmp.counts == ne.Counts(tp=2, fp=4, fn=4)
    assert cmp.recall_by_type()["standard"] == (2, 4)
    assert len(cmp.false_negatives) == 4 and len(cmp.pairs) == 18


# --------------------------------------------------------------------------- Kurve

def test_threshold_curve(loaded):
    pairs = ne.scored_pairs(loaded)
    curve = ne.threshold_curve(pairs, [0.0, 0.5, 0.95])
    at0, at5, at95 = curve
    assert (at0["tp"], at0["fp"], at0["fn"]) == (3, 6, 0)
    assert (at5["tp"], at5["fp"], at5["fn"]) == (1, 2, 2)
    assert (at95["tp"], at95["fp"], at95["fn"]) == (0, 0, 3)
    assert at95["precision"] is None and at95["f1"] is None
    assert at5["recall_standard"] == 0.5 and at5["recall_erlaeuterung"] == 0.0
    # gleiche Zahlen wie compare_document
    assert ne.compare_document(loaded, 0.5).counts == ne.Counts(1, 2, 2)


def test_best_threshold(loaded):
    curve = ne.threshold_curve(ne.scored_pairs(loaded))
    best = ne.best_threshold(curve)
    assert best["f1"] == max(r["f1"] for r in curve if r["f1"] is not None)
    assert ne.best_threshold([{"threshold": 0.5, "f1": None}]) is None


def test_default_thresholds():
    t = ne.default_thresholds()
    assert t[0] == 0.0 and t[-1] == 1.0 and len(t) == 101


# --------------------------------------------------------------------------- Kontext

def test_context_off_is_plain(loaded):
    assert ne.forward_scores(loaded.nli) == FORWARD
    assert ne.score_matrix(loaded.nli, context=False) == FORWARD


def test_context_scores(loaded):
    m = ne.forward_scores(loaded.nli, context=True)
    assert [row[0] for row in m] == [0.9, 0.1, 0.0]   # erster LS-Satz: kein Vorsatz
    assert m[0][1] == 0.2                             # Vorsatz deckt S1 allein ab -> ohne Kontext
    assert m[1][1] == 0.6                             # ebenso, auch wenn ohne Kontext höher
    assert m[1][2] == 0.9 and m[2][2] == 0.95         # Kontext höher -> zählt
    assert m[0][2] == 0.2                             # Kontext niedriger -> ohne Kontext bleibt


def test_context_compare(loaded):
    d = ne.compare_document(loaded, threshold=0.5, context=True)
    assert d.context is True
    assert d.predicted_edges == {(0, 0), (1, 1), (1, 2), (2, 2)}
    assert d.counts == ne.Counts(tp=2, fp=2, fn=1)


def test_context_with_directions(loaded):
    both = ne.score_matrix(loaded.nli, "either", context=True)
    assert both[1][2] == 0.9 and both[0][1] == 0.8
    # Rückrichtung bleibt vom Kontext unberührt
    assert ne.score_matrix(loaded.nli, "simple_to_orig", context=True) == BACKWARD


def test_context_missing():
    nli = make_nli(context=False)
    assert ne.score_matrix(nli) == FORWARD
    with pytest.raises(ValueError, match="Kontext"):
        ne.score_matrix(nli, context=True)


def test_context_corpus(corpus_dirs):
    ann_dir, add = corpus_dirs
    add("a")
    cmp = ne.compare_corpus(ne.load_corpus("JB", "Test", annotation_dir=ann_dir), 0.5,
                            context=True)
    assert cmp.context is True and cmp.counts == ne.Counts(tp=2, fp=2, fn=1)


# --------------------------------------------------------------------------- ohne Erläuterungen

def test_explanation_sentences():
    assert ne.explanation_sentences(make_annotation()) == {1}


def test_without_explanations_off_is_unchanged(loaded):
    cmp = ne.compare_document(loaded, 0.5)
    assert cmp.excluded_simple == {} and not cmp.without_explanations
    assert len(cmp.pairs) == 9


def test_without_explanations_compare(loaded):
    cmp = ne.compare_document(loaded, 0.5, without_explanations=True)
    assert cmp.without_explanations and cmp.excluded_simple == {1: "L 1."}
    assert {p.j for p in cmp.pairs} == {0, 2} and len(cmp.pairs) == 6
    # 0→0 gefunden, 1→2 übersehen, 2→2 fälschlich; 1→1 und die Erläuterung 0→1 fallen weg
    assert cmp.counts == ne.Counts(tp=1, fp=1, fn=1)
    assert cmp.recall_by_type()[ne.EXPLANATION] == (0, 0)


def test_without_explanations_no_match(loaded):
    cmp = ne.compare_document(loaded, 0.5, without_explanations=True)
    # Original 1 hat nur noch die übersehene Kante 1→2 -> "nur Modell"
    assert cmp.no_match_counts("orig") == ne.Counts(tp=0, fp=1, fn=1)
    data = make_annotation()
    data["no_match"]["simple"] = [1]   # widersprüchlich, aber ausgeblendet -> zählt nicht
    cmp = ne.compare_document(ne.LoadedDoc("doc", data, make_nli()), 0.5,
                              without_explanations=True)
    assert 1 not in cmp.no_match_simple
    assert cmp.no_match_counts("simple") == ne.Counts()  # L0 und L2 sind beidseitig verbunden


def test_without_explanations_with_context(loaded):
    # Kontext hebt 1→2 auf 0.9; ohne Erläuterungen bleiben 0→0, 1→2 (TP) und 2→2 (FP)
    cmp = ne.compare_document(loaded, 0.5, context=True, without_explanations=True)
    assert cmp.counts == ne.Counts(tp=2, fp=1, fn=0)


def test_without_explanations_corpus(corpus_dirs):
    ann_dir, add = corpus_dirs
    add("a")
    add("b")
    cmp = ne.compare_corpus(ne.load_corpus("JB", "Test", annotation_dir=ann_dir), 0.5,
                            without_explanations=True)
    assert cmp.without_explanations and cmp.n_excluded_simple == 2
    assert cmp.counts == ne.Counts(tp=2, fp=2, fn=2)
    assert len(cmp.pairs) == 12


# --------------------------------------------------------------------------- mehrere Modelle

PERFECT = [  # trennt die Gold-Kanten 0→0, 0→1, 1→2 sauber vom Rest
    [0.9, 0.8, 0.1],
    [0.1, 0.2, 0.7],
    [0.0, 0.0, 0.1],
]


def test_output_order():
    from nli_models import output_order
    assert output_order({0: "entailment", 1: "neutral", 2: "contradiction"}) == [0, 1, 2]
    assert output_order({0: "CONTRADICTION", 1: "NEUTRAL", 2: "ENTAILMENT"}) == [2, 1, 0]
    assert output_order({0: "entailment", 1: "not_entailment"}) == [0, 1, None]
    with pytest.raises(ValueError):
        output_order({0: "LABEL_0", 1: "LABEL_1"})


def test_available_models(corpus_dirs):
    _, add = corpus_dirs
    add("a", model="xlmr-large-xnli")
    add("a")
    add("a", model="eigenes-modell")
    assert ne.available_models("Test") == [ne.DEFAULT_MODEL, "xlmr-large-xnli", "eigenes-modell"]
    assert ne.available_models("Anderes") == []


def test_load_with_model(corpus_dirs):
    ann_dir, add = corpus_dirs
    add("a", model="xlmr-large-xnli", forward=PERFECT)
    lc = ne.load_corpus("JB", "Test", annotation_dir=ann_dir, model="xlmr-large-xnli")
    assert lc.model == "xlmr-large-xnli" and [d.doc for d in lc.docs] == ["a"]
    cmp = ne.compare_corpus(lc, 0.5)
    assert cmp.model == "xlmr-large-xnli" and cmp.counts == ne.Counts(tp=3, fp=0, fn=0)
    missing = ne.load_corpus("JB", "Test", annotation_dir=ann_dir)
    assert "xlmr" not in missing.skipped["a"] and ne.DEFAULT_MODEL in missing.skipped["a"]


def test_average_precision(loaded):
    pairs = ne.compare_document(loaded, 0.5).pairs
    # Rangfolge: 0.9 G, 0.7, 0.6, 0.4 G, 0.2 G, ... -> (1/1 + 2/4 + 3/5) / 3
    assert ne.average_precision(pairs) == pytest.approx((1 + 2 / 4 + 3 / 5) / 3)
    assert ne.average_precision([p for p in pairs if not p.is_gold]) is None


def test_average_precision_ties():
    mk = lambda score, gold: ne.ScoredPair("d", 0, 0, score, "standard" if gold else None, "", "")
    # Gleichstand: Gold und Nicht-Gold mit 0.5 zählen als ein Block -> Precision 1/2
    assert ne.average_precision([mk(0.5, True), mk(0.5, False)]) == pytest.approx(0.5)


def test_compare_models_uses_common_docs(corpus_dirs):
    ann_dir, add = corpus_dirs
    add("a")
    add("b")
    add("a", model="xlmr-large-xnli", forward=PERFECT)  # b fehlt für dieses Modell
    rows, common = ne.compare_models("JB", "Test", annotation_dir=ann_dir)
    assert common == ["a"]
    by_model = {r["model"]: r for r in rows}
    assert [r["model"] for r in rows] == [ne.DEFAULT_MODEL, "xlmr-large-xnli"]
    assert by_model[ne.DEFAULT_MODEL]["docs"] == 1
    assert (by_model[ne.DEFAULT_MODEL]["tp"], by_model[ne.DEFAULT_MODEL]["fp"]) == (1, 2)
    best = by_model["xlmr-large-xnli"]
    assert best["f1"] == 1.0 and best["average_precision"] == 1.0
    assert best["label"] == "XLM-R large XNLI"


def test_compare_models_reports_errors(corpus_dirs):
    ann_dir, add = corpus_dirs
    add("a")
    rows, _ = ne.compare_models("JB", "Test", annotation_dir=ann_dir, context=True)
    assert "error" not in rows[0]
    # Ergebnis ohne Kontext-Variante -> Fehlerzeile statt Abbruch
    path = ne.NLI_CACHE_DIR / ne.DEFAULT_MODEL / "Test" / "a.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    data["orig_to_simple_ctx"] = None
    path.write_text(json.dumps(data), encoding="utf-8")
    rows, _ = ne.compare_models("JB", "Test", annotation_dir=ann_dir, context=True)
    assert "Kontext" in rows[0]["error"]


# --------------------------------------------------------------------------- Fehleranalyse

def test_analyze_errors_pairs_and_summary(corpus_dirs):
    ann_dir, add = corpus_dirs
    add("a")
    add("a", model="xlmr-large-xnli", forward=PERFECT)
    a = ne.analyze_errors("JB", "Test", annotation_dir=ann_dir)
    assert a.models == [ne.DEFAULT_MODEL, "xlmr-large-xnli"] and a.docs == ["a"]
    # Basis bei 0.5: übersehen 0→1 und 1→2, fälschlich 1→1 und 2→2; PERFECT macht keine Fehler
    assert {(p.i, p.j, p.kind) for p in a.pairs} == {
        (0, 1, ne.MISSED), (1, 2, ne.MISSED), (1, 1, ne.FALSE_LINK), (2, 2, ne.FALSE_LINK)}
    p = next(p for p in a.pairs if (p.i, p.j) == (1, 1))
    assert p.wrong == {ne.DEFAULT_MODEL: True, "xlmr-large-xnli": False}
    assert p.scores["xlmr-large-xnli"] == pytest.approx(0.2) and p.n_wrong == 1
    assert p.key == "a|1|1"
    summary = {r["model"]: r for r in a.summary()}
    assert (summary[ne.DEFAULT_MODEL][ne.MISSED], summary[ne.DEFAULT_MODEL][ne.FALSE_LINK],
            summary[ne.DEFAULT_MODEL]["only_this"]) == (2, 2, 4)
    assert summary["xlmr-large-xnli"][ne.MISSED] == 0
    assert a.wrong_in_all() == []


def test_analyze_errors_per_model_best(corpus_dirs):
    ann_dir, add = corpus_dirs
    add("a")
    a = ne.analyze_errors("JB", "Test", annotation_dir=ann_dir, threshold=0.95)
    assert a.thresholds == {ne.DEFAULT_MODEL: 0.95}
    best = ne.analyze_errors("JB", "Test", annotation_dir=ann_dir, threshold=0.95,
                             per_model_best=True)
    expected = ne.best_threshold(ne.threshold_curve(
        ne.compare_document(ne.LoadedDoc("a", make_annotation(), make_nli())).pairs))
    assert best.thresholds[ne.DEFAULT_MODEL] == expected["threshold"]
    assert len(best.pairs) < len(a.pairs)


def test_analyze_errors_details(corpus_dirs):
    ann_dir, add = corpus_dirs
    add("a")
    a = ne.analyze_errors("JB", "Test", annotation_dir=ann_dir)
    probs = a.probabilities("a", 1, 2)[ne.DEFAULT_MODEL]
    assert probs["Original → LS"][0] == pytest.approx(0.4)
    assert probs["Original → LS mit Vorsatz"][0] == pytest.approx(0.9)
    assert probs["LS → Original"][0] == pytest.approx(0.3)
    assert "Original → LS mit Vorsatz" not in a.probabilities("a", 1, 0)[ne.DEFAULT_MODEL]
    assert a.spans("a", 1, 2) == (make_nli()["orig_spans"][1], make_nli()["simple_spans"][2])


def test_analyze_errors_failed_model(corpus_dirs):
    ann_dir, add = corpus_dirs
    add("a")
    path = ne.NLI_CACHE_DIR / ne.DEFAULT_MODEL / "Test" / "a.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    data["orig_to_simple_ctx"] = None
    path.write_text(json.dumps(data), encoding="utf-8")
    a = ne.analyze_errors("JB", "Test", annotation_dir=ann_dir, context=True)
    assert a.models == [] and ne.DEFAULT_MODEL in a.failed


# --------------------------------------------------------------------------- Kategorien

def test_error_categories_roundtrip(tmp_path):
    import error_categories as ec
    assert ec.load_entries("JB", "Test", tmp_path) == {}
    entries = ec.apply_changes({}, {
        "a|0|1": ("Freie Umformulierung", " Notiz ", [0, 5], [0, 7]),
        "a|1|1": (None, "nur Notiz", [6, 9], [0, 7]),
        "a|2|2": (None, "  ", [10, 12], [8, 9]),   # leer -> kein Eintrag
    })
    assert set(entries) == {"a|0|1", "a|1|1"}
    assert entries["a|0|1"]["note"] == "Notiz" and entries["a|1|1"]["category"] is None
    ec.save_entries("JB", "Test", entries, tmp_path)
    path = ec.categories_path("JB", "Test", tmp_path)
    assert path == tmp_path / "_error_categories" / "JB" / "Test.json"
    loaded = ec.load_entries("JB", "Test", tmp_path)
    assert loaded == entries
    assert ec.is_current(loaded["a|0|1"], [0, 5], [0, 7])
    assert not ec.is_current(loaded["a|0|1"], [0, 6], [0, 7])
    # Löschen: Kategorie und Notiz leer
    after = ec.apply_changes(loaded, {"a|0|1": (None, "", [0, 5], [0, 7])})
    assert set(after) == {"a|1|1"}


def test_error_categories_folder_is_not_an_annotator(tmp_path, monkeypatch):
    import error_categories as ec
    monkeypatch.setattr(aio, "ANNOTATION_DIR", tmp_path)
    (tmp_path / "JB").mkdir()
    ec.save_entries("JB", "Test", {}, None)
    assert aio.list_annotators() == ["JB"]


# --------------------------------------------------------------------------- Textvarianten

def test_variant_folder():
    assert nm.variant_folder("Test") == "Test"
    assert nm.variant_folder("Test", nm.TEXT_LS_NORMALIZED) == "Test__ls-normalized"
    with pytest.raises(ValueError):
        nm.variant_folder("Test", "gibt-es-nicht")


def test_load_with_variant(corpus_dirs):
    ann_dir, add = corpus_dirs
    add("a")
    add("b", folder_name="Test__ls-normalized", forward=PERFECT)
    norm = ne.load_corpus("JB", "Test", annotation_dir=ann_dir, variant=nm.TEXT_LS_NORMALIZED)
    assert [d.doc for d in norm.docs] == ["b"]
    assert "--normalize-simple" in norm.skipped["a"]
    raw = ne.load_corpus("JB", "Test", annotation_dir=ann_dir)
    assert [d.doc for d in raw.docs] == ["a"]
    assert ne.available_models("Test", nm.TEXT_LS_NORMALIZED) == [ne.DEFAULT_MODEL]
    rows, common = ne.compare_models("JB", "Test", annotation_dir=ann_dir,
                                     variant=nm.TEXT_LS_NORMALIZED)
    assert common == ["b"] and rows[0]["f1"] == 1.0


def test_normalize_simple_sentence():
    import sys
    root = Path(__file__).resolve().parents[1]
    sys.path[:0] = [str(root / "data_preparation" / "features"), str(root / "data_preparation")]
    import run_nli_alignment as rna
    assert (rna.normalize_simple_sentence("Die Bau·stelle ist am Rat·haus.")
            == "Die Baustelle ist am Rathaus.")
    assert rna.normalize_simple_sentence("Offen von 10-15 Uhr.") == "Offen von 10-15 Uhr."
