"""NLI-Modelle, die für den Abgleich mit den Annotationen verglichen werden.

Jedes Modell hat einen kurzen Schlüssel. Unter diesem Schlüssel liegen die Ergebnisse
im Cache: data_preparation/cache/nli/<Schlüssel>/<Korpus>/<doc>.json.

Die Modelle ordnen ihre Labels unterschiedlich an (id2label in der Modellkonfiguration),
manche kennen nur zwei Klassen (entailment / not_entailment). load_model() gibt deshalb
immer [p_entailment, p_neutral, p_contradiction] zurück. Bei Zwei-Klassen-Modellen steht
"not_entailment" bei neutral und contradiction ist 0. Für den Abgleich zählt ohnehin nur
p_entailment.

Dieses Modul lädt nichts beim Import (anders als nli.py, das app.py verwendet).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

LABELS = ("entailment", "neutral", "contradiction")  # Reihenfolge der Ausgabe


@dataclass(frozen=True)
class ModelInfo:
    key: str
    name: str      # Hugging-Face-ID
    label: str     # kurz, für Tabellen
    note: str      # eine Zeile zur Einordnung
    tokenizer: str | None = None  # abweichende Tokenizer-Quelle (None = wie name)


MODELS: dict[str, ModelInfo] = {m.key: m for m in (
    ModelInfo("mdeberta-2mil7", "MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7",
              "mDeBERTa 2mil7", "mehrsprachig, base; das Modell aus app.py"),
    ModelInfo("mdeberta-mnli-xnli", "MoritzLaurer/mDeBERTa-v3-base-mnli-xnli",
              "mDeBERTa MNLI-XNLI", "mehrsprachig, base; Vorgänger von 2mil7"),
    # Das Repo enthält kein tokenizer.json; der Tokenizer ist der unveränderte von
    # xlm-roberta-large (ohne sentencepiece lässt er sich sonst nicht laden).
    ModelInfo("xlmr-large-xnli", "joeddav/xlm-roberta-large-xnli",
              "XLM-R large XNLI", "mehrsprachig, large",
              tokenizer="FacebookAI/xlm-roberta-large"),
    ModelInfo("bge-m3-zeroshot", "MoritzLaurer/bge-m3-zeroshot-v2.0",
              "bge-m3 zeroshot", "mehrsprachig, large; nur 2 Klassen"),
    ModelInfo("gbert-german-zeroshot", "kaixkhazaki/german-zeroshot",
              "GBERT large (kaixkhazaki)", "nur Deutsch, large; XNLI-de"),
    ModelInfo("gbert-sahajtomar", "Sahajtomar/German_Zeroshot",
              "GBERT large (Sahajtomar)", "nur Deutsch, large; XNLI-de, 2021"),
)}
DEFAULT_MODEL = "mdeberta-2mil7"

# Textvarianten: Mit welchem Text wurde das Modell gefüttert? Die Satzgrenzen (Spans) sind
# in allen Varianten gleich, nur der Satztext für das Modell unterscheidet sich.
TEXT_RAW = "raw"
TEXT_LS_NORMALIZED = "ls-normalized"
TEXT_VARIANTS: dict[str, str] = {
    TEXT_RAW: "Text wie in der CAS",
    TEXT_LS_NORMALIZED: "Leichte Sprache ohne Mediopunkte und Bindestriche "
                        "(Fahr·rad -> Fahrrad), Original unverändert",
}


def variant_folder(corpus: str, variant: str = TEXT_RAW) -> str:
    """Ordnername unter cache/nli/<Modell>/ für Korpus und Textvariante."""
    if variant not in TEXT_VARIANTS:
        raise ValueError(f"unbekannte Textvariante {variant!r}")
    return corpus if variant == TEXT_RAW else f"{corpus}__{variant}"


def model_label(key: str) -> str:
    info = MODELS.get(key)
    return info.label if info else key


def output_order(id2label: dict[Any, str]) -> list[int | None]:
    """Für entailment, neutral, contradiction den Index in der Modellausgabe (None = fehlt).

    Zwei-Klassen-Modelle: "not_entailment" übernimmt neutral, contradiction fehlt.
    """
    by_name = {str(label).lower().replace("-", "_"): int(idx) for idx, label in id2label.items()}
    if "entailment" not in by_name:
        raise ValueError(f"Modell hat kein Label 'entailment': {id2label}")
    if "not_entailment" in by_name and len(by_name) == 2:
        return [by_name["entailment"], by_name["not_entailment"], None]
    missing = [name for name in LABELS if name not in by_name]
    if missing:
        raise ValueError(f"Labels {missing} fehlen im Modell: {id2label}")
    return [by_name[name] for name in LABELS]


class NliModel:
    """Ein geladenes Modell mit einheitlicher Ausgabe [p_ent, p_neu, p_con]."""

    def __init__(self, key: str, device: str = "cpu") -> None:
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        if key not in MODELS:
            raise ValueError(f"unbekanntes Modell {key!r}, bekannt: {', '.join(MODELS)}")
        self.key = key
        self.MODEL_NAME = MODELS[key].name
        self.tokenizer = AutoTokenizer.from_pretrained(MODELS[key].tokenizer or self.MODEL_NAME)
        self.model = (AutoModelForSequenceClassification.from_pretrained(self.MODEL_NAME)
                      .eval().to(device))
        self.native_labels = [self.model.config.id2label[i]
                              for i in range(self.model.config.num_labels)]
        self.order = output_order(self.model.config.id2label)

    def classify_probs_batch(self, pairs: list[tuple[str, str]],
                             batch_size: int = 32) -> list[list[float]]:
        import torch

        results: list[list[float]] = []
        for start in range(0, len(pairs), batch_size):
            chunk = pairs[start:start + batch_size]
            inputs = self.tokenizer(
                [p for p, _ in chunk], [h for _, h in chunk],
                truncation=True, padding=True, return_tensors="pt",
            ).to(self.model.device)
            with torch.no_grad():
                probs = self.model(**inputs).logits.softmax(dim=-1).cpu()
            results.extend([[float(row[i]) if i is not None else 0.0 for i in self.order]
                            for row in probs])
        return results
