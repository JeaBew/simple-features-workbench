"""Abgleich der gespeicherten NLI-Ergebnisse mit den Satz-Annotationen.

Ohne Streamlit und ohne Modell: Es werden nur die Dateien gelesen, die
data_preparation/features/run_nli_alignment.py unter
data_preparation/cache/nli/<Modell>/<Korpus>/ ablegt (Modelle: nli_models.py).

Begriffe
  Kante      (i, j) = Originalsatz i ist mit Satz j der vereinfachten Fassung verbunden.
  Gold       Kanten aus der Annotation (mit Linktyp, z. B. "standard", "erlaeuterung").
  Vorhersage alle Paare mit P(Entailment) >= Schwellenwert.
  TP/FP/FN   von beiden gefunden / nur vom Modell / nur in der Annotation.
  Kontext    optional (context=True): Für Original → Leichte Sprache zählt zusätzlich die
             Prüfung "vorheriger LS-Satz + Originalsatz ⊨ LS-Satz" (höherer Wert gilt), damit
             Sätze wie "Sie dauern bis zum Herbst." verständlich werden. Deckt der Vorsatz
             die Hypothese schon allein ab (P >= CONTEXT_LEAK_LIMIT), wird der Kontext
             nicht verwendet, sonst stammt der Treffer vom Vorsatz statt vom Originalsatz.
  Ohne Erläuterungen  optional (without_explanations=True): Sätze der vereinfachten Fassung,
             die in der Annotation eine Verbindung vom Typ "erlaeuterung" haben, fallen mit
             allen ihren Paaren aus der Bewertung. Sie erklären meist einen Begriff mit
             Allgemeinwissen, das nicht aus dem Original folgt, und das Modell verbindet sie
             oft mit vielen Originalsätzen. Bewertet werden dann nur die übrigen Sätze.
  Textvariante  optional (variant="ls-normalized"): Ergebnisse, bei denen die Leichte Sprache
             ohne Mediopunkte/Bindestriche geprüft wurde (run_nli_alignment.py
             --normalize-simple, Ordner <Korpus>__ls-normalized).

Kommandozeile (im Projektordner):
    poetry run python simple-features-workbench/nli_eval.py --annotator JB
    poetry run python simple-features-workbench/nli_eval.py --annotator JB --threshold 0.3 --errors
    poetry run python simple-features-workbench/nli_eval.py --annotator JB --without-explanations
    poetry run python simple-features-workbench/nli_eval.py --annotator JB --model xlmr-large-xnli
    poetry run python simple-features-workbench/nli_eval.py --annotator JB --compare-models
    poetry run python simple-features-workbench/nli_eval.py --annotator JB --compare-models --ls-normalized
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, field
from itertools import groupby
from pathlib import Path
from typing import Any, Iterable

import annotation_io
from annotation_io import LINK_TYPES, read_annotation
from nli_models import (DEFAULT_MODEL, MODELS, TEXT_LS_NORMALIZED, TEXT_RAW, model_label,
                        variant_folder)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
NLI_CACHE_DIR = PROJECT_ROOT / "data_preparation" / "cache" / "nli"

Edge = tuple[int, int]

DIRECTIONS: dict[str, str] = {
    "orig_to_simple": "Original → Leichte Sprache",
    "simple_to_orig": "Leichte Sprache → Original",
    "either": "beide Richtungen (höherer Wert zählt)",
}
DEFAULT_DIRECTION = "orig_to_simple"
DEFAULT_THRESHOLD = 0.5
ENTAILMENT = 0  # Index in [p_entailment, p_neutral, p_contradiction]
CONTEXT_LEAK_LIMIT = 0.3
EXPLANATION = annotation_io.ELABORATION  # Linktyp, den without_explanations ausblendet


# --------------------------------------------------------------------------- Laden

def nli_result_path(corpus: str, doc: str, model: str = DEFAULT_MODEL,
                    variant: str = TEXT_RAW) -> Path:
    return NLI_CACHE_DIR / model / variant_folder(corpus, variant) / f"{doc}.json"


def available_models(corpus: str, variant: str = TEXT_RAW) -> list[str]:
    """Modelle mit mindestens einem gespeicherten Ergebnis für den Korpus.

    Bekannte Modelle in der Reihenfolge von nli_models.MODELS, danach unbekannte Ordner.
    """
    if not NLI_CACHE_DIR.is_dir():
        return []
    folder = variant_folder(corpus, variant)
    found = {d.name for d in NLI_CACHE_DIR.iterdir()
             if d.is_dir() and any((d / folder).glob("*.json"))}
    return [k for k in MODELS if k in found] + sorted(found - MODELS.keys())


def load_nli_result(corpus: str, doc: str, model: str = DEFAULT_MODEL,
                    variant: str = TEXT_RAW) -> dict[str, Any] | None:
    path = nli_result_path(corpus, doc, model, variant)
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def _spans(sentences: list[dict[str, Any]]) -> list[list[int]]:
    return [[s["begin"], s["end"]] for s in sentences]


def incompatibility(annotation: dict[str, Any], nli: dict[str, Any]) -> str | None:
    """Grund, warum NLI-Ergebnis und Annotation nicht zusammenpassen, sonst None."""
    for side, label in (("orig", "Original"), ("simple", "vereinfachte Fassung")):
        if f"{side}_spans" not in nli:
            return "NLI-Ergebnis ohne Satzgrenzen (altes Format), bitte neu berechnen"
        if nli[f"{side}_spans"] != _spans(annotation[f"{side}_sentences"]):
            return f"Satzgrenzen ({label}) weichen von der Annotation ab, bitte NLI neu berechnen"
    return None


@dataclass
class LoadedDoc:
    doc: str
    annotation: dict[str, Any]
    nli: dict[str, Any]


@dataclass
class LoadedCorpus:
    annotator: str
    corpus: str
    model: str = DEFAULT_MODEL
    docs: list[LoadedDoc] = field(default_factory=list)
    variant: str = TEXT_RAW
    skipped: dict[str, str] = field(default_factory=dict)  # doc -> Grund


NOT_DONE = "Annotation nicht fertig"


def load_document(annotator: str, corpus: str, doc: str, only_done: bool = True,
                  annotation_dir: Path | None = None, model: str = DEFAULT_MODEL,
                  variant: str = TEXT_RAW) -> tuple[LoadedDoc | None, str | None]:
    """(Dokument, None) oder (None, Grund), warum es nicht ausgewertet werden kann."""
    path = (annotation_dir or annotation_io.ANNOTATION_DIR) / annotator / corpus / f"{doc}.json"
    try:
        annotation = read_annotation(path)
    except Exception as exc:  # ungültige Datei: melden statt abbrechen
        return None, f"Annotation nicht lesbar ({exc})"
    if annotation is None:
        return None, "keine Annotation"
    if only_done and annotation.get("status") != "done":
        return None, NOT_DONE
    nli = load_nli_result(corpus, doc, model, variant)
    if nli is None:
        flag = "" if variant == TEXT_RAW else " --normalize-simple"
        return None, (f"kein NLI-Ergebnis für {model} "
                      f"(run_nli_alignment.py --model {model}{flag})")
    reason = incompatibility(annotation, nli)
    if reason:
        return None, reason
    return LoadedDoc(doc, annotation, nli), None


def load_corpus(annotator: str, corpus: str, only_done: bool = True,
                annotation_dir: Path | None = None, model: str = DEFAULT_MODEL,
                variant: str = TEXT_RAW) -> LoadedCorpus:
    """Alle Annotationen eines Annotators für einen Korpus samt NLI-Ergebnis laden.

    Dokumente ohne passendes NLI-Ergebnis (oder, mit only_done, nicht fertige) landen
    mit Begründung in .skipped.
    """
    result = LoadedCorpus(annotator, corpus, model, variant=variant)
    folder = (annotation_dir or annotation_io.ANNOTATION_DIR) / annotator / corpus
    for path in sorted(folder.glob("*.json")) if folder.is_dir() else []:
        loaded, reason = load_document(annotator, corpus, path.stem, only_done, annotation_dir,
                                       model, variant)
        if loaded is None:
            result.skipped[path.stem] = reason or "unbekannt"
        else:
            result.docs.append(loaded)
    return result


# --------------------------------------------------------------------------- Kennzahlen

@dataclass
class Counts:
    tp: int = 0
    fp: int = 0
    fn: int = 0

    def __add__(self, other: Counts) -> Counts:
        return Counts(self.tp + other.tp, self.fp + other.fp, self.fn + other.fn)

    @property
    def precision(self) -> float | None:
        return self.tp / (self.tp + self.fp) if self.tp + self.fp else None

    @property
    def recall(self) -> float | None:
        return self.tp / (self.tp + self.fn) if self.tp + self.fn else None

    @property
    def f1(self) -> float | None:
        p, r = self.precision, self.recall
        if p is None or r is None:
            return None
        return 2 * p * r / (p + r) if p + r else 0.0


@dataclass(frozen=True)
class ScoredPair:
    doc: str
    i: int                 # Originalsatz
    j: int                 # Satz der vereinfachten Fassung
    score: float           # P(Entailment) in der gewählten Richtung
    gold_type: str | None  # Linktyp aus der Annotation, None = nicht verbunden
    orig_text: str
    simple_text: str

    @property
    def is_gold(self) -> bool:
        return self.gold_type is not None


def forward_scores(nli: dict[str, Any], context: bool = False) -> list[list[float]]:
    """P(Entailment) Original → Leichte Sprache, optional mit Kontext (siehe oben)."""
    plain = [[p[ENTAILMENT] for p in row] for row in nli["orig_to_simple"]]
    if not context:
        return plain
    ctx, alone = nli.get("orig_to_simple_ctx"), nli.get("simple_prev_to_simple")
    if ctx is None or alone is None:
        raise ValueError("NLI-Ergebnis ohne Kontext-Variante (run_nli_alignment.py "
                         "ohne --no-context neu ausführen)")
    return [
        [max(score, ctx[i][j][ENTAILMENT])
         if ctx[i][j] is not None and alone[j] is not None
         and alone[j][ENTAILMENT] < CONTEXT_LEAK_LIMIT else score
         for j, score in enumerate(row)]
        for i, row in enumerate(plain)
    ]


def score_matrix(nli: dict[str, Any], direction: str = DEFAULT_DIRECTION,
                 context: bool = False) -> list[list[float]]:
    """P(Entailment) je [Originalsatz][vereinfachter Satz] für die gewählte Richtung.

    Der Kontext wirkt nur auf die Richtung Original → Leichte Sprache (auch bei "either").
    """
    if direction not in DIRECTIONS:
        raise ValueError(f"unbekannte Richtung: {direction}")
    backward = nli.get("simple_to_orig")
    if direction != "orig_to_simple" and backward is None:
        raise ValueError("NLI-Ergebnis enthält keine Rückrichtung (mit Rückrichtung neu berechnen)")
    if direction == "simple_to_orig":
        return [[p[ENTAILMENT] for p in row] for row in backward]
    forward = forward_scores(nli, context)
    if direction == "orig_to_simple":
        return forward
    return [[max(f, b[ENTAILMENT]) for f, b in zip(rf, rb)]
            for rf, rb in zip(forward, backward)]


def gold_edges(annotation: dict[str, Any]) -> dict[Edge, str]:
    return {(i, j): link_type for i, j, link_type in annotation["alignment"]}


def explanation_sentences(annotation: dict[str, Any]) -> set[int]:
    """Sätze der vereinfachten Fassung mit mindestens einer Erläuterungs-Verbindung."""
    return {j for _, j, link_type in annotation["alignment"] if link_type == EXPLANATION}


def scored_pairs(loaded: LoadedDoc, direction: str = DEFAULT_DIRECTION,
                 context: bool = False) -> list[ScoredPair]:
    gold = gold_edges(loaded.annotation)
    orig, simple = loaded.nli["orig_sentences"], loaded.nli["simple_sentences"]
    return [
        ScoredPair(loaded.doc, i, j, score, gold.get((i, j)), orig[i], simple[j])
        for i, row in enumerate(score_matrix(loaded.nli, direction, context))
        for j, score in enumerate(row)
    ]


@dataclass
class DocComparison:
    doc: str
    threshold: float
    direction: str
    pairs: list[ScoredPair]
    n_orig: int
    n_simple: int
    no_match_orig: set[int]    # in der Annotation als "kein Gegenstück" markiert
    no_match_simple: set[int]
    context: bool = False
    # ausgeblendete Erläuterungssätze (Index -> Text), nur bei without_explanations
    excluded_simple: dict[int, str] = field(default_factory=dict)

    @property
    def without_explanations(self) -> bool:
        return bool(self.excluded_simple)

    def _predicted(self, p: ScoredPair) -> bool:
        return p.score >= self.threshold

    @property
    def predicted_edges(self) -> set[Edge]:
        return {(p.i, p.j) for p in self.pairs if self._predicted(p)}

    @property
    def true_positives(self) -> list[ScoredPair]:
        return [p for p in self.pairs if p.is_gold and self._predicted(p)]

    @property
    def false_positives(self) -> list[ScoredPair]:
        return [p for p in self.pairs if not p.is_gold and self._predicted(p)]

    @property
    def false_negatives(self) -> list[ScoredPair]:
        return [p for p in self.pairs if p.is_gold and not self._predicted(p)]

    @property
    def counts(self) -> Counts:
        return Counts(len(self.true_positives), len(self.false_positives),
                      len(self.false_negatives))

    def recall_by_type(self) -> dict[str, tuple[int, int]]:
        """Linktyp -> (vom Modell gefunden, in der Annotation insgesamt)."""
        out = {t: (0, 0) for t in LINK_TYPES}
        for p in self.pairs:
            if p.is_gold:
                found, total = out.get(p.gold_type, (0, 0))
                out[p.gold_type] = (found + self._predicted(p), total + 1)
        return out

    def no_match_counts(self, side: str) -> Counts:
        """"Kein Gegenstück" als eigene Klasse je Satz einer Seite ("orig"/"simple").

        tp: Annotation und Modell finden keine Verbindung
        fp: Modell findet nichts, Annotation hat eine Verbindung
        fn: Annotation sagt "kein Gegenstück", Modell findet trotzdem eine Verbindung
        Sätze ohne Verbindung und ohne Markierung (unvollständig annotiert) zählen nicht.
        """
        n, marked = ((self.n_orig, self.no_match_orig) if side == "orig"
                     else (self.n_simple, self.no_match_simple))
        index = 0 if side == "orig" else 1
        gold_linked = {(p.i, p.j)[index] for p in self.pairs if p.is_gold}
        pred_linked = {e[index] for e in self.predicted_edges}
        counts = Counts()
        for k in range(n):
            if side == "simple" and k in self.excluded_simple:
                continue
            if k not in marked and k not in gold_linked:
                continue
            gold_none, pred_none = k in marked, k not in pred_linked
            counts.tp += gold_none and pred_none
            counts.fp += pred_none and not gold_none
            counts.fn += gold_none and not pred_none
        return counts


def compare_document(loaded: LoadedDoc, threshold: float = DEFAULT_THRESHOLD,
                     direction: str = DEFAULT_DIRECTION, context: bool = False,
                     without_explanations: bool = False) -> DocComparison:
    no_match = loaded.annotation.get("no_match", {})
    pairs = scored_pairs(loaded, direction, context)
    excluded: dict[int, str] = {}
    if without_explanations:
        simple = loaded.nli["simple_sentences"]
        excluded = {j: simple[j] for j in sorted(explanation_sentences(loaded.annotation))}
        pairs = [p for p in pairs if p.j not in excluded]
    return DocComparison(
        doc=loaded.doc,
        threshold=threshold,
        direction=direction,
        pairs=pairs,
        n_orig=len(loaded.nli["orig_sentences"]),
        n_simple=len(loaded.nli["simple_sentences"]),
        no_match_orig=set(no_match.get("orig", [])),
        no_match_simple=set(no_match.get("simple", [])) - excluded.keys(),
        context=context,
        excluded_simple=excluded,
    )


@dataclass
class CorpusComparison:
    threshold: float
    direction: str
    docs: list[DocComparison]
    skipped: dict[str, str]
    context: bool = False
    without_explanations: bool = False
    model: str = DEFAULT_MODEL

    @property
    def n_excluded_simple(self) -> int:
        return sum(len(d.excluded_simple) for d in self.docs)

    @property
    def pairs(self) -> list[ScoredPair]:
        return [p for d in self.docs for p in d.pairs]

    @property
    def counts(self) -> Counts:
        return sum((d.counts for d in self.docs), Counts())

    def recall_by_type(self) -> dict[str, tuple[int, int]]:
        out: dict[str, tuple[int, int]] = {}
        for d in self.docs:
            for t, (found, total) in d.recall_by_type().items():
                f0, t0 = out.get(t, (0, 0))
                out[t] = (f0 + found, t0 + total)
        return out

    def no_match_counts(self, side: str) -> Counts:
        return sum((d.no_match_counts(side) for d in self.docs), Counts())

    @property
    def false_positives(self) -> list[ScoredPair]:
        return [p for d in self.docs for p in d.false_positives]

    @property
    def false_negatives(self) -> list[ScoredPair]:
        return [p for d in self.docs for p in d.false_negatives]


def compare_corpus(loaded: LoadedCorpus, threshold: float = DEFAULT_THRESHOLD,
                   direction: str = DEFAULT_DIRECTION, context: bool = False,
                   without_explanations: bool = False) -> CorpusComparison:
    return CorpusComparison(
        threshold, direction,
        [compare_document(d, threshold, direction, context, without_explanations)
         for d in loaded.docs],
        dict(loaded.skipped),
        context,
        without_explanations,
        loaded.model,
    )


# --------------------------------------------------------------------------- Modellvergleich

def load_common(annotator: str, corpus: str, models: Iterable[str] | None = None,
                only_done: bool = True, annotation_dir: Path | None = None,
                variant: str = TEXT_RAW) -> tuple[dict[str, LoadedCorpus], list[str]]:
    """Korpus je Modell laden, beschränkt auf Dokumente, die alle Modelle haben."""
    models = list(models) if models is not None else available_models(corpus, variant)
    loaded = {m: load_corpus(annotator, corpus, only_done, annotation_dir, m, variant)
              for m in models}
    common = (set.intersection(*({d.doc for d in lc.docs} for lc in loaded.values()))
              if loaded else set())
    restricted = {m: LoadedCorpus(lc.annotator, lc.corpus, m,
                                  [d for d in lc.docs if d.doc in common], variant=variant)
                  for m, lc in loaded.items()}
    return restricted, sorted(common)


def compare_models(annotator: str, corpus: str, models: Iterable[str] | None = None,
                   threshold: float = DEFAULT_THRESHOLD, direction: str = DEFAULT_DIRECTION,
                   context: bool = False, without_explanations: bool = False,
                   only_done: bool = True, annotation_dir: Path | None = None,
                   variant: str = TEXT_RAW) -> tuple[list[dict[str, Any]], list[str]]:
    """Kennzahlen je Modell auf denselben Dokumenten.

    Ausgewertet werden nur Dokumente, die für alle Modelle ein passendes Ergebnis haben,
    sonst wären die Zahlen nicht vergleichbar. Gibt (Zeilen, gemeinsame Dokumente) zurück.
    Ein Modell, das die Einstellung nicht unterstützt (z. B. Kontext fehlt), bekommt eine
    Zeile mit "error".
    """
    loaded, common = load_common(annotator, corpus, models, only_done, annotation_dir, variant)
    rows = []
    for m, lc in loaded.items():
        row: dict[str, Any] = {"model": m, "label": model_label(m), "docs": len(lc.docs)}
        try:
            cmp = compare_corpus(lc, threshold, direction, context, without_explanations)
        except ValueError as e:
            rows.append(row | {"error": str(e)})
            continue
        c, pairs = cmp.counts, cmp.pairs
        curve = threshold_curve(pairs)
        best = best_threshold(curve) or {}
        gold = [p.score for p in pairs if p.is_gold]
        other = [p.score for p in pairs if not p.is_gold]
        row |= {
            "precision": c.precision, "recall": c.recall, "f1": c.f1,
            "tp": c.tp, "fp": c.fp, "fn": c.fn,
            "best_f1": best.get("f1"), "best_threshold": best.get("threshold"),
            "average_precision": average_precision(pairs),
            "mean_gold": sum(gold) / len(gold) if gold else None,
            "mean_other": sum(other) / len(other) if other else None,
            "curve": [(r["threshold"], r["f1"]) for r in curve],
        }
        rows.append(row)
    return rows, sorted(common)


# --------------------------------------------------------------------------- Fehleranalyse

MISSED, FALSE_LINK = "fn", "fp"
ERROR_KINDS = {MISSED: "übersehen", FALSE_LINK: "fälschlich verbunden"}


@dataclass
class PairErrors:
    """Ein Satzpaar, bei dem mindestens ein Modell falsch liegt."""
    doc: str
    i: int
    j: int
    gold_type: str | None
    orig_text: str
    simple_text: str
    scores: dict[str, float]   # Modell -> P(Entailment)
    wrong: dict[str, bool]     # Modell -> Fehler?

    @property
    def kind(self) -> str:
        """In der Annotation verbunden -> übersehen, sonst fälschlich verbunden."""
        return MISSED if self.gold_type else FALSE_LINK

    @property
    def n_wrong(self) -> int:
        return sum(self.wrong.values())

    @property
    def key(self) -> str:
        return pair_key(self.doc, self.i, self.j)


def pair_key(doc: str, i: int, j: int) -> str:
    return f"{doc}|{i}|{j}"


@dataclass
class ErrorAnalysis:
    models: list[str]                  # Modelle, die ausgewertet werden konnten
    thresholds: dict[str, float]       # Modell -> verwendeter Schwellenwert
    docs: list[str]
    pairs: list[PairErrors]
    loaded: dict[str, LoadedCorpus]    # für die Detailansicht
    failed: dict[str, str] = field(default_factory=dict)  # Modell -> Grund

    def summary(self) -> list[dict[str, Any]]:
        """Je Modell: übersehen, fälschlich, davon nur bei diesem Modell."""
        rows = []
        for m in self.models:
            mine = [p for p in self.pairs if p.wrong[m]]
            rows.append({
                "model": m, "label": model_label(m), "threshold": self.thresholds[m],
                MISSED: sum(p.kind == MISSED for p in mine),
                FALSE_LINK: sum(p.kind == FALSE_LINK for p in mine),
                "only_this": sum(p.n_wrong == 1 for p in mine),
            })
        return rows

    def wrong_in_all(self) -> list[PairErrors]:
        return [p for p in self.pairs if p.n_wrong == len(self.models)]

    def nli_of(self, doc: str) -> dict[str, Any]:
        """NLI-Ergebnis (Sätze, Spans) eines Dokuments; die Sätze sind bei allen Modellen gleich."""
        return next(d.nli for d in self.loaded[self.models[0]].docs if d.doc == doc)

    def annotation_of(self, doc: str) -> dict[str, Any]:
        return next(d.annotation for d in self.loaded[self.models[0]].docs if d.doc == doc)

    def spans(self, doc: str, i: int, j: int) -> tuple[list[int], list[int]]:
        nli = self.nli_of(doc)
        return list(nli["orig_spans"][i]), list(nli["simple_spans"][j])

    def probabilities(self, doc: str, i: int, j: int) -> dict[str, dict[str, list[float]]]:
        """Modell -> {Prüfung -> [p_ent, p_neu, p_con]} für ein Satzpaar."""
        out: dict[str, dict[str, list[float]]] = {}
        for m in self.models:
            nli = next(d.nli for d in self.loaded[m].docs if d.doc == doc)
            rows = {"Original → LS": nli["orig_to_simple"][i][j]}
            ctx = nli.get("orig_to_simple_ctx")
            if ctx is not None and ctx[i][j] is not None:
                rows["Original → LS mit Vorsatz"] = ctx[i][j]
            if nli.get("simple_to_orig") is not None:
                rows["LS → Original"] = nli["simple_to_orig"][i][j]
            out[m] = rows
        return out


def analyze_errors(annotator: str, corpus: str, models: Iterable[str] | None = None,
                   threshold: float = DEFAULT_THRESHOLD, per_model_best: bool = False,
                   direction: str = DEFAULT_DIRECTION, context: bool = False,
                   without_explanations: bool = False, only_done: bool = True,
                   annotation_dir: Path | None = None, variant: str = TEXT_RAW) -> ErrorAnalysis:
    """Alle Satzpaare, bei denen mindestens ein Modell falsch liegt, mit allen Modellwerten.

    per_model_best: Jedes Modell bekommt seinen besten Schwellenwert (max. F1 auf genau
    diesen Dokumenten und Einstellungen) statt des einheitlichen threshold.
    """
    loaded, common = load_common(annotator, corpus, models, only_done, annotation_dir, variant)
    comparisons: dict[str, CorpusComparison] = {}
    thresholds: dict[str, float] = {}
    failed: dict[str, str] = {}
    for m, lc in loaded.items():
        try:
            cmp = compare_corpus(lc, threshold, direction, context, without_explanations)
        except ValueError as e:
            failed[m] = str(e)
            continue
        if per_model_best:
            best = best_threshold(threshold_curve(cmp.pairs))
            if best:
                cmp = compare_corpus(lc, best["threshold"], direction, context,
                                     without_explanations)
        comparisons[m] = cmp
        thresholds[m] = cmp.threshold

    by_pair: dict[tuple[str, int, int], PairErrors] = {}
    for m, cmp in comparisons.items():
        for p in cmp.pairs:
            k = (p.doc, p.i, p.j)
            entry = by_pair.get(k)
            if entry is None:
                entry = by_pair[k] = PairErrors(p.doc, p.i, p.j, p.gold_type, p.orig_text,
                                                p.simple_text, {}, {})
            entry.scores[m] = p.score
            entry.wrong[m] = p.is_gold != (p.score >= cmp.threshold)
    pairs = [e for e in by_pair.values() if e.n_wrong]
    pairs.sort(key=lambda e: (e.doc, e.i, e.j))
    return ErrorAnalysis(list(comparisons), thresholds, common, pairs,
                         {m: loaded[m] for m in comparisons}, failed)


# --------------------------------------------------------------------------- Schwellenwerte

def default_thresholds(step: float = 0.01) -> list[float]:
    n = round(1 / step)
    return [round(k * step, 4) for k in range(n + 1)]


def threshold_curve(pairs: Iterable[ScoredPair],
                    thresholds: Iterable[float] | None = None) -> list[dict[str, Any]]:
    """Precision/Recall/F1 (und Recall je Linktyp) für jeden Schwellenwert."""
    pairs = list(pairs)
    types = sorted({p.gold_type for p in pairs if p.is_gold})
    rows = []
    for t in thresholds if thresholds is not None else default_thresholds():
        c = Counts()
        found = dict.fromkeys(types, 0)
        total = dict.fromkeys(types, 0)
        for p in pairs:
            hit = p.score >= t
            if p.is_gold:
                total[p.gold_type] += 1
                found[p.gold_type] += hit
                c.tp += hit
                c.fn += not hit
            else:
                c.fp += hit
        row = {"threshold": t, "tp": c.tp, "fp": c.fp, "fn": c.fn,
               "precision": c.precision, "recall": c.recall, "f1": c.f1}
        for typ in types:
            row[f"recall_{typ}"] = found[typ] / total[typ] if total[typ] else None
        rows.append(row)
    return rows


def average_precision(pairs: Iterable[ScoredPair]) -> float | None:
    """Fläche unter der Precision-Recall-Kurve, unabhängig vom Schwellenwert.

    Paare nach Wert absteigend sortiert; an jeder Gold-Kante wird die Precision bis dahin
    gemessen und gemittelt. 1 = alle Gold-Kanten stehen vor allen anderen Paaren.
    Gleiche Werte zählen als ein Block (Precision am Ende des Blocks).
    """
    pairs = sorted(pairs, key=lambda p: -p.score)
    n_gold = sum(p.is_gold for p in pairs)
    if not n_gold:
        return None
    total, seen, hits = 0.0, 0, 0
    for _, group in groupby(pairs, key=lambda p: p.score):
        block = list(group)
        seen += len(block)
        gold_in_block = sum(p.is_gold for p in block)
        hits += gold_in_block
        total += gold_in_block * hits / seen
    return total / n_gold


def best_threshold(curve: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Zeile mit dem höchsten F1 (bei Gleichstand der niedrigste Schwellenwert)."""
    rows = [r for r in curve if r["f1"] is not None]
    return max(rows, key=lambda r: (r["f1"], -r["threshold"])) if rows else None


# --------------------------------------------------------------------------- Kommandozeile

def _fmt(x: float | None) -> str:
    return "–" if x is None else f"{x:.2f}"


def _print_report(cmp: CorpusComparison, curve: list[dict[str, Any]], show_errors: bool) -> None:
    c = cmp.counts
    hf_name = MODELS[cmp.model].name if cmp.model in MODELS else cmp.model
    print(f"Modell: {model_label(cmp.model)} ({hf_name})")
    print(f"Richtung: {DIRECTIONS[cmp.direction]}, Kontext {'an' if cmp.context else 'aus'}, "
          f"Schwellenwert {cmp.threshold:.2f}, {len(cmp.docs)} Dokumente")
    if cmp.without_explanations:
        print(f"Ohne Erläuterungen: {cmp.n_excluded_simple} Sätze der vereinfachten Fassung "
              "ausgeblendet")
    for doc, reason in cmp.skipped.items():
        print(f"  übersprungen: {doc}: {reason}")
    print(f"\nKanten   TP {c.tp}  FP {c.fp}  FN {c.fn}   "
          f"Precision {_fmt(c.precision)}  Recall {_fmt(c.recall)}  F1 {_fmt(c.f1)}")
    for t, (found, total) in cmp.recall_by_type().items():
        if total:
            label = LINK_TYPES.get(t, {}).get("label", t)
            print(f"  Recall {label:12} {found}/{total} = {found / total:.2f}")
    for side, label in (("orig", "Original"), ("simple", "Leichte Sprache")):
        n = cmp.no_match_counts(side)
        print(f"Kein Gegenstück ({label}): beide {n.tp}, nur Modell {n.fp}, "
              f"nur Annotation {n.fn}")

    print("\nDokument                 P     R     F1")
    for d in cmp.docs:
        dc = d.counts
        print(f"  {d.doc:22} {_fmt(dc.precision):5} {_fmt(dc.recall):5} {_fmt(dc.f1)}")

    best = best_threshold(curve)
    if best:
        print(f"\nBester F1 {best['f1']:.2f} bei Schwellenwert {best['threshold']:.2f} "
              f"(P {_fmt(best['precision'])}, R {_fmt(best['recall'])})")
    print("Schwellenwert  P     R     F1    " + "  ".join(
        k.removeprefix("recall_") for k in curve[0] if k.startswith("recall_")))
    for row in curve:
        if round(row["threshold"] * 100) % 10 == 0:
            extra = "  ".join(f"{_fmt(v):>8}" for k, v in row.items() if k.startswith("recall_"))
            print(f"  {row['threshold']:.1f}         {_fmt(row['precision']):5} "
                  f"{_fmt(row['recall']):5} {_fmt(row['f1']):5} {extra}")

    if show_errors:
        for title, items in (("Übersehen (FN)", cmp.false_negatives),
                             ("Fälschlich gefunden (FP)", cmp.false_positives)):
            print(f"\n{title}: {len(items)}")
            for p in sorted(items, key=lambda p: -p.score if title.endswith("(FP)") else p.score):
                typ = f" [{p.gold_type}]" if p.gold_type else ""
                print(f"  {p.score:.3f} {p.doc} O{p.i}→L{p.j}{typ}\n"
                      f"      O: {p.orig_text}\n      L: {p.simple_text}")


def _print_model_comparison(rows: list[dict[str, Any]], common: list[str]) -> None:
    print(f"Modellvergleich auf {len(common)} gemeinsamen Dokumenten\n")
    print(f"{'Modell':28} {'P':>5} {'R':>5} {'F1':>5}  {'bester F1':>9} {'bei':>5}  "
          f"{'AP':>5}  {'Ø Gold':>6} {'Ø Rest':>6}")
    for r in rows:
        if "error" in r:
            print(f"{r['label']:28} {r['error']}")
            continue
        print(f"{r['label']:28} {_fmt(r['precision']):>5} {_fmt(r['recall']):>5} "
              f"{_fmt(r['f1']):>5}  {_fmt(r['best_f1']):>9} {_fmt(r['best_threshold']):>5}  "
              f"{_fmt(r['average_precision']):>5}  {_fmt(r['mean_gold']):>6} "
              f"{_fmt(r['mean_other']):>6}")


def main() -> None:
    parser = argparse.ArgumentParser(description="NLI-Ergebnisse mit Annotationen abgleichen")
    parser.add_argument("--annotator", required=True)
    parser.add_argument("--corpus", default="Testkorpus")
    parser.add_argument("--model", default=DEFAULT_MODEL,
                        help=f"Modellschlüssel aus nli_models.py (Standard: {DEFAULT_MODEL})")
    parser.add_argument("--compare-models", action="store_true",
                        help="alle Modelle mit gespeicherten Ergebnissen vergleichen")
    parser.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD)
    parser.add_argument("--direction", default=DEFAULT_DIRECTION, choices=sorted(DIRECTIONS))
    parser.add_argument("--context", action="store_true",
                        help="vorherigen LS-Satz als Kontext mitprüfen (Original → Leichte Sprache)")
    parser.add_argument("--without-explanations", action="store_true",
                        help="Erläuterungssätze (Linktyp 'erlaeuterung') nicht bewerten")
    parser.add_argument("--include-unfinished", action="store_true",
                        help="auch Annotationen mit Status 'in Bearbeitung' auswerten")
    parser.add_argument("--errors", action="store_true", help="FN- und FP-Listen ausgeben")
    parser.add_argument("--ls-normalized", action="store_true",
                        help="Ergebnisse mit normalisierter Leichter Sprache (ohne Mediopunkte) "
                             "auswerten (run_nli_alignment.py --normalize-simple)")
    args = parser.parse_args()
    variant = TEXT_LS_NORMALIZED if args.ls_normalized else TEXT_RAW

    if args.compare_models:
        rows, common = compare_models(
            args.annotator, args.corpus, threshold=args.threshold, direction=args.direction,
            context=args.context, without_explanations=args.without_explanations,
            only_done=not args.include_unfinished, variant=variant)
        if not rows:
            parser.error(f"keine NLI-Ergebnisse für {args.corpus}")
        _print_model_comparison(rows, common)
        return
    loaded = load_corpus(args.annotator, args.corpus, only_done=not args.include_unfinished,
                         model=args.model, variant=variant)
    if not loaded.docs:
        parser.error(f"keine auswertbaren Dokumente: {loaded.skipped or 'keine Annotationen'}")
    cmp = compare_corpus(loaded, args.threshold, args.direction, args.context,
                         args.without_explanations)
    _print_report(cmp, threshold_curve(cmp.pairs), args.errors)


if __name__ == "__main__":
    main()
