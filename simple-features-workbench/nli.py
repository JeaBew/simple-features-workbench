import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import re

ABBREVIATIONS = ["z. B.", "d. h.", "u. a.", "ca.", "Dr.", "Nr.", "bzw.", "usw."]

def split_sentences(text: str) -> list[str]:
    if not text or not text.strip():
        return []
    protected = text
    for i, abbr in enumerate(ABBREVIATIONS):
        protected = protected.replace(abbr, abbr.replace(".", f"<DOT{i}>"))
    parts = re.split(r"(?<=[.!?])(?:\s+|(?=[A-ZÄÖÜ]))", protected)
    result = []
    for p in parts:
        for i in range(len(ABBREVIATIONS)):
            p = p.replace(f"<DOT{i}>", ".")
        if p.strip():
            result.append(p.strip())
    return result

MODEL_NAME = "MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7"

# Modell nur einmal laden, nicht bei jedem Aufruf
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME).eval()

# Modellausgabe (Index) -> gewünschter Code, über den Labelnamen
LABEL_TO_CODE = {"entailment": 0, "neutral": 1, "contradiction": 2}
OUTPUT_TO_CODE = {
    idx: LABEL_TO_CODE[label.lower()]
    for idx, label in model.config.id2label.items()
}
def classify(premise: str, hypothesis: str) -> tuple[int, float]:
    """Gibt (Code, Wahrscheinlichkeit) zurück.

    Code: 0 = entailment, 1 = neutral, 2 = contradiction.
    Die Wahrscheinlichkeit gehört zum gewählten Fall.
    """
    inputs = tokenizer(premise, hypothesis, truncation=True, return_tensors="pt")
    with torch.no_grad():
        logits = model(**inputs).logits
    probs = logits.softmax(dim=-1)[0]
    best_index = int(probs.argmax())
    return OUTPUT_TO_CODE[best_index], float(probs[best_index])

LABELS = ("entailment", "neutral", "contradiction")  # Reihenfolge = Code 0, 1, 2


def classify_probs_batch(
    pairs: list[tuple[str, str]],
    batch_size: int = 32,
) -> list[list[float]]:
    """Wahrscheinlichkeiten aller drei Labels für viele (Prämisse, Hypothese)-Paare.

    Gibt pro Paar [p_entailment, p_neutral, p_contradiction] zurück (Reihenfolge wie
    LABELS, unabhängig von der internen Label-Reihenfolge des Modells).
    Läuft auf dem Gerät, auf dem das Modell liegt (z. B. nach model.to("mps")).
    """
    code_to_output = {code: idx for idx, code in OUTPUT_TO_CODE.items()}
    order = [code_to_output[code] for code in range(len(LABELS))]
    results: list[list[float]] = []
    for start in range(0, len(pairs), batch_size):
        chunk = pairs[start:start + batch_size]
        inputs = tokenizer(
            [p for p, _ in chunk], [h for _, h in chunk],
            truncation=True, padding=True, return_tensors="pt",
        ).to(model.device)
        with torch.no_grad():
            probs = model(**inputs).logits.softmax(dim=-1).cpu()
        results.extend([[float(row[i]) for i in order] for row in probs])
    return results


def find_entailments(split_text: list[str], split_simple_text: list[str]) -> list[tuple[int, list[tuple[int, float]]]]:
    """Prüft jeden Originalsatz gegen jeden vereinfachten Satz.

    Premise = Satz aus split_text, Hypothese = Satz aus split_simple_text.
    Gibt für jeden Originalsatz mit mindestens einem Entailment einen Eintrag
    (index_1, [(index_2, prob), ...]) zurück.
    """
    entailments = []
    for i, original in enumerate(split_text):
        matches = []
        for j, simple in enumerate(split_simple_text):
            code, prob = classify(original, simple)
            if code == 0:  # entailment
                matches.append((j, prob))
        if matches:
            entailments.append((i, matches))
    return entailments

def run_nli_pipeline(
    text: str,
    simple_text: str,
) -> tuple[list[str], list[str], list[tuple[int, list[tuple[int, float]]]]]:
    """Zerlegt beide Texte in Sätze und prüft jeden Originalsatz gegen jeden vereinfachten Satz.

    Gibt (split_text, split_simple_text, found_entailments) zurück.
    """
    split_text = split_sentences(text)
    split_simple_text = split_sentences(simple_text)
    found_entailments = find_entailments(split_text, split_simple_text)
    return split_text, split_simple_text, found_entailments

#text = 'Ich mag Äpfel. Kartoffeln mag ich auch weil sie so schön weich werden. Ich mag keinen Fisch, aber dafür Reis seht gerne.'
#simple_text = 'Ich esse gerne Äpfel. Ich esse gerne Kartoffeln. Ich mag Fisch. Ich mag Reis. Ich mag Äpfel.'

#split_text = split_sentences(text)
#split_simple_text = split_sentences(simple_text)

#found_entailments = find_entailments(split_text, split_simple_text)

#print(found_entailments)