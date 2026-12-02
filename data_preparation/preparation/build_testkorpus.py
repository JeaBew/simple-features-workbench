"""CAS/XMI-Dateien für den Testkorpus erzeugen.

Der Testkorpus besteht aus 20 ausgedachten Lokalnachrichten (Stadt "Weidenstedt") und
ihren Fassungen in Leichter Sprache. Die Rohtexte liegen unter
    data_preparation/data/testkorpus/orig/*.txt
    data_preparation/data/testkorpus/easy/*.txt
(gleiche Dateinamen in beiden Ordnern). Dieses Skript erzeugt wie für die anderen Korpora
1. die vorverarbeiteten CAS-Dateien (py_lift/spaCy), gelesen vom Annotationstool und vom
   Vergleichsmodus in app.py:
       data_preparation/cache/data-testkorpus-orig/
       data_preparation/cache/data-testkorpus-easy/
2. die normalisierten CAS-Dateien mit zusätzlicher "NormalizedView" (normalizer.py),
   gelesen von der Einzelansicht in app.py:
       data_preparation/cache/normalized/TESTKORPUS_ORIG/
       data_preparation/cache/normalized/TESTKORPUS_EASY/

Start (im Projektordner):
    poetry run python data_preparation/preparation/build_testkorpus.py
Vorhandene Dateien des Testkorpus werden überschrieben, andere Korpora bleiben unberührt.
"""

import os
import sys
from pathlib import Path

DATA_PREP = Path(__file__).resolve().parent.parent
SENTENCE_TYPE = "de.tudarmstadt.ukp.dkpro.core.api.segmentation.type.Sentence"

# normalizer.py importiert "utils" ohne Paketpfad und erwartet relative Korpuspfade
# ("data/…") vom Ordner data_preparation aus – wie bei den anderen Korpora.
sys.path[:0] = [str(DATA_PREP), str(DATA_PREP.parent)]
os.chdir(DATA_PREP)

from data_preparation.constants import TESTKORPUS_EASY, TESTKORPUS_ORIG  # noqa: E402
from normalizer import CasNormalizer, normalize_token  # noqa: E402
from utils import get_cache_dir_for_folder, prep  # noqa: E402

CORPORA = {"TESTKORPUS_ORIG": TESTKORPUS_ORIG, "TESTKORPUS_EASY": TESTKORPUS_EASY}


def build_cas_cache() -> None:
    for name, corpus_dir in CORPORA.items():
        out_dir = get_cache_dir_for_folder(corpus_dir)  # cache/data-testkorpus-<variante>
        out_dir.mkdir(parents=True, exist_ok=True)
        for txt in sorted(corpus_dir.glob("*.txt")):
            cas = prep.run(txt.read_text(encoding="utf-8").strip())
            cas.to_xmi(str(out_dir / f"{txt.stem}.xmi"))
            n = len(list(cas.select(SENTENCE_TYPE)))
            print(f"{name:16}  {txt.stem:22}  {n:2} Sätze")


def build_normalized() -> None:
    normalizer = CasNormalizer(
        source_view_name="_InitialView",
        target_view_name="NormalizedView",
        token_function=normalize_token,
        overwrite=True,
        verbose=False,
    )
    result = normalizer.normalize_corpora(corpora=CORPORA, use_input_cache=True)
    for name, paths in result.items():
        print(f"normalisiert: {name}: {len(paths)} Dateien")


if __name__ == "__main__":
    build_cas_cache()
    build_normalized()
