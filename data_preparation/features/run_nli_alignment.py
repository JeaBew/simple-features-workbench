"""NLI-Wahrscheinlichkeiten für alle Satzpaare eines gepaarten Korpus berechnen.

Für jedes Dokument wird jeder Originalsatz gegen jeden Satz der vereinfachten Fassung
geprüft (Modelle aus simple-features-workbench/nli_models.py, Standard: das Modell aus
nli.py / app.py). Gespeichert werden die
Wahrscheinlichkeiten aller drei Labels, damit der Abgleich mit den Annotationen später
mit beliebigem Schwellenwert laufen kann, ohne das Modell erneut zu starten.

Die Sätze kommen aus denselben CAS-Dateien wie im Annotationstool (spaCy-Satzgrenzen),
deshalb passen die Satznummern direkt zu den Kanten in annotations/<Annotator>/<Korpus>/.

Textvariante --normalize-simple: Die Sätze der Leichten Sprache werden vor der Prüfung
normalisiert (Mediopunkte und Bindestriche zwischen Buchstaben entfernt, wie in
data_preparation/normalizer.py: "Fahr·rad" -> "Fahrrad"). Der Originaltext bleibt
unverändert (dort stehen Bindestriche wie in "Sonn- und Feiertagen", die nicht wegsollen).
Ergebnisse dann unter data_preparation/cache/nli/<Modell>/<Korpus>__ls-normalized/.

Ausgabe: data_preparation/cache/nli/<Modell>/<Korpus>/<doc>.json mit
    orig_sentences / simple_sentences             Satztexte
    orig_spans / simple_spans                     [begin, end] je Satz (wie in den
                                                  Annotationen, zum Abgleich)
    orig_to_simple[i][j] = [p_ent, p_neu, p_con]  Prämisse = Originalsatz i,
                                                  Hypothese = vereinfachter Satz j
    simple_to_orig[i][j] = [p_ent, p_neu, p_con]  Prämisse = vereinfachter Satz j,
                                                  Hypothese = Originalsatz i
Beide Matrizen sind gleich indiziert ([Original][Vereinfacht]), nur die Richtung der
Prüfung ist umgekehrt.

Kontext-Variante (abschaltbar mit --no-context), damit Sätze wie "Sie dauern bis zum Herbst."
verständlich werden:
    orig_to_simple_ctx[i][j] = [p_ent, p_neu, p_con]  Prämisse = vereinfachter Satz j-1 +
                                                      Originalsatz i, Hypothese = Satz j
                                                      (für j = 0: null, kein Vorsatz)
    simple_prev_to_simple[j] = [p_ent, p_neu, p_con]  Prämisse = vereinfachter Satz j-1,
                                                      Hypothese = Satz j (für j = 0: null).
                                                      Zeigt, ob der Vorsatz die Hypothese
                                                      schon allein abdeckt.

Start (im Projektordner):
    poetry run python data_preparation/features/run_nli_alignment.py
    poetry run python data_preparation/features/run_nli_alignment.py --corpus ASGC --docs 01_x
    poetry run python data_preparation/features/run_nli_alignment.py --model xlmr-large-xnli
    poetry run python data_preparation/features/run_nli_alignment.py --model all
    poetry run python data_preparation/features/run_nli_alignment.py --model all --normalize-simple
    poetry run python data_preparation/features/run_nli_alignment.py --list-models
Vorhandene Ergebnisse mit gleichem Modell und gleichen Sätzen werden übersprungen
(--overwrite erzwingt eine Neuberechnung).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "simple-features-workbench"))

from corpus_utils import CACHE_DIR, PAIRED_CORPORA, get_paired_files, load_sentences  # noqa: E402
from nli_models import (DEFAULT_MODEL, LABELS, MODELS, TEXT_LS_NORMALIZED, TEXT_RAW,  # noqa: E402
                        NliModel, variant_folder)

NLI_CACHE_DIR = CACHE_DIR / "nli"
SCHEMA_VERSION = 4  # 2: orig_spans/simple_spans, 3: Kontext-Variante, 4: Modellordner


def result_path(model_key: str, corpus: str, doc: str, variant: str = TEXT_RAW) -> Path:
    return NLI_CACHE_DIR / model_key / variant_folder(corpus, variant) / f"{doc}.json"


def normalize_simple_sentence(text: str) -> str:
    """Mediopunkte und Bindestriche wie normalizer.normalize_token entfernen, Wort für Wort.

    Wörter mit Ziffern behalten ihre Bindestriche ("10-15 Uhr"), nur Mediopunkte fallen weg.
    """
    from normalizer import normalize_token  # braucht data_preparation/ im Pfad (siehe main)

    words = []
    for word in text.split(" "):
        if any(ch.isdigit() for ch in word):
            words.append(word.replace("·", ""))
        else:
            words.append(normalize_token(word))
    return " ".join(words)


def is_up_to_date(path: Path, model_name: str, orig: list[dict], simple: list[dict],
                  reverse: bool, context: bool) -> bool:
    if not path.exists():
        return False
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    return (
        data.get("schema_version") in (3, SCHEMA_VERSION)
        and data.get("model") == model_name
        and data.get("orig_sentences") == [s["text"] for s in orig]
        and data.get("simple_sentences") == [s["text"] for s in simple]
        and data.get("orig_spans") == spans(orig)
        and data.get("simple_spans") == spans(simple)
        and (not reverse or data.get("simple_to_orig") is not None)
        and (not context or data.get("orig_to_simple_ctx") is not None)
    )


def spans(sentences: list[dict]) -> list[list[int]]:
    return [[s["begin"], s["end"]] for s in sentences]


def to_matrix(flat: list[list[float]], rows: int, cols: int) -> list[list[list[float]]]:
    return [[[round(p, 5) for p in flat[i * cols + j]] for j in range(cols)]
            for i in range(rows)]


def process_document(nli, corpus: str, doc: str, orig_path: Path, simple_path: Path,
                     reverse: bool, context: bool, batch_size: int, overwrite: bool,
                     variant: str = TEXT_RAW) -> str:
    orig_sents = load_sentences(orig_path)
    simple_sents = load_sentences(simple_path)
    if variant == TEXT_LS_NORMALIZED:
        simple_sents = [s | {"text": normalize_simple_sentence(s["text"])} for s in simple_sents]
    out = result_path(nli.key, corpus, doc, variant)
    if not overwrite and is_up_to_date(out, nli.MODEL_NAME, orig_sents, simple_sents, reverse,
                                       context):
        return "übersprungen (aktuell)"
    orig = [s["text"] for s in orig_sents]
    simple = [s["text"] for s in simple_sents]

    pairs = [(o, s) for o in orig for s in simple]
    forward = nli.classify_probs_batch(pairs, batch_size=batch_size)
    backward = (nli.classify_probs_batch([(s, o) for o, s in pairs], batch_size=batch_size)
                if reverse else None)
    ctx_matrix = prev_alone = None
    if context and len(simple) > 1:
        # Vorsatz + Originalsatz -> Satz j, nur für j >= 1
        ctx_pairs = [(f"{simple[j - 1]} {o}", simple[j])
                     for o in orig for j in range(1, len(simple))]
        ctx_flat = nli.classify_probs_batch(ctx_pairs, batch_size=batch_size)
        ctx_inner = to_matrix(ctx_flat, len(orig), len(simple) - 1)
        ctx_matrix = [[None, *row] for row in ctx_inner]
        alone = nli.classify_probs_batch(
            [(simple[j - 1], simple[j]) for j in range(1, len(simple))], batch_size=batch_size)
        prev_alone = [None, *[[round(p, 5) for p in a] for a in alone]]
    elif context:
        ctx_matrix = [[None] * len(simple) for _ in orig]
        prev_alone = [None] * len(simple)

    data = {
        "schema_version": SCHEMA_VERSION,
        "model": nli.MODEL_NAME,
        "model_key": nli.key,
        "text_variant": variant,
        "labels": list(LABELS),
        "native_labels": nli.native_labels,
        "corpus": corpus,
        "doc": doc,
        "orig_file": str(orig_path.relative_to(PROJECT_ROOT)),
        "simple_file": str(simple_path.relative_to(PROJECT_ROOT)),
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "orig_sentences": orig,
        "simple_sentences": simple,
        "orig_spans": spans(orig_sents),
        "simple_spans": spans(simple_sents),
        "orig_to_simple": to_matrix(forward, len(orig), len(simple)),
        "simple_to_orig": (to_matrix(backward, len(orig), len(simple))
                           if backward is not None else None),
        "orig_to_simple_ctx": ctx_matrix,
        "simple_prev_to_simple": prev_alone,
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(tmp, out)
    return f"{len(orig)}×{len(simple)} Paare"


def pick_device(requested: str) -> str:
    import torch
    if requested != "auto":
        return requested
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--corpus", default="Testkorpus", choices=sorted(PAIRED_CORPORA))
    parser.add_argument("--model", nargs="*", default=[DEFAULT_MODEL],
                        help=f"Modellschlüssel (Standard: {DEFAULT_MODEL}) oder 'all'")
    parser.add_argument("--list-models", action="store_true", help="bekannte Modelle anzeigen")
    parser.add_argument("--docs", nargs="*", help="nur diese Dokumente (Basisnamen)")
    parser.add_argument("--no-reverse", action="store_true",
                        help="nur Original → Vereinfacht prüfen, nicht auch umgekehrt")
    parser.add_argument("--no-context", action="store_true",
                        help="Kontext-Variante (vorheriger vereinfachter Satz) nicht berechnen")
    parser.add_argument("--normalize-simple", action="store_true",
                        help="Leichte Sprache ohne Mediopunkte/Bindestriche prüfen "
                             "(eigener Cache-Ordner <Korpus>__ls-normalized)")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", default="auto", help="auto, cpu, mps oder cuda")
    args = parser.parse_args()
    if args.list_models:
        for m in MODELS.values():
            print(f"  {m.key:22} {m.name:58} {m.note}")
        return
    model_keys = list(MODELS) if args.model == ["all"] else args.model
    unknown = [k for k in model_keys if k not in MODELS]
    if unknown:
        parser.error(f"unbekannte Modelle: {', '.join(unknown)} (siehe --list-models)")

    paired = get_paired_files(args.corpus)
    if args.docs:
        missing = sorted(set(args.docs) - paired.keys())
        if missing:
            parser.error(f"unbekannte Dokumente: {', '.join(missing)}")
        paired = {d: paired[d] for d in args.docs}
    if not paired:
        parser.error(f"keine Dokumentpaare für {args.corpus} gefunden")

    variant = TEXT_LS_NORMALIZED if args.normalize_simple else TEXT_RAW
    if args.normalize_simple:
        sys.path.insert(0, str(PROJECT_ROOT / "data_preparation"))  # für normalizer.py
    device = pick_device(args.device)
    for key in model_keys:
        nli = NliModel(key, device)  # lädt das Modell (beim ersten Mal auch Download)
        print(f"Modell {nli.MODEL_NAME} ({key}) auf {device}, {len(paired)} Dokumente, "
              f"Ausgabe nach {NLI_CACHE_DIR / key / variant_folder(args.corpus, variant)}")
        started = time.perf_counter()
        for doc, (orig_path, simple_path) in paired.items():
            t0 = time.perf_counter()
            status = process_document(nli, args.corpus, doc, orig_path, simple_path,
                                      reverse=not args.no_reverse, context=not args.no_context,
                                      batch_size=args.batch_size, overwrite=args.overwrite,
                                      variant=variant)
            print(f"  {doc:28} {status:24} {time.perf_counter() - t0:5.1f} s")
        print(f"fertig in {time.perf_counter() - started:.1f} s")
        del nli


if __name__ == "__main__":
    main()
