"""Streamlit-App zur manuellen Satz-Alignierung von Original- und vereinfachten Texten.

Start:
    poetry run streamlit run simple-features-workbench/annotationtool.py

Modus "Annotieren": Sätze verbinden (Liste oder grafisch), Status "In Bearbeitung"/"Fertig".
Modus "Auswertung": Visualisierung, Gruppen, Korpusstatistik und Export sowie der Abgleich
mit gespeicherten NLI-Ergebnissen (nli_eval.py, erzeugt mit
data_preparation/features/run_nli_alignment.py).

Datenformat, Prüfung und Speicherung stehen in annotation_io.py.
In der JSON-Datei stehen keine Satztexte, nur ID und Zeichenpositionen (begin/end).
Die Texte werden beim Laden immer aus der CAS ergänzt.
"""

import hashlib
import html
import json
import re
from datetime import datetime
from pathlib import Path
from typing import Any, NamedTuple

import pandas as pd
import streamlit as st

from annotation_io import (
    ANNOTATION_DIR,
    DEFAULT_LINK_TYPE,
    ELABORATION,
    LINK_TYPES,
    InvalidAnnotation,
    annotation_content,
    annotation_path,
    attach_texts,
    doc_status,
    is_int,
    list_annotators,
    new_annotation,
    now_iso,
    read_annotation,
    strip_texts,
    validate_annotation,
    write_annotation,
)
from corpus_utils import PAIRED_CORPORA, get_corpus_dirs, get_paired_files, load_sentences
import error_categories
import nli_eval
import nli_models

STATUS_ICONS = {"done": "✅", "in_progress": "✏️", "new": "▫️", "invalid": "⚠️"}

# Für alle Auswahlfelder mit Satz-IDs (O0, S12, …): Ohne "Alle auswählen"-Eintrag, der in
# Streamlit vorausgewählt ist (Tippen von "S1" + Enter hätte sonst S1, S10–S19 gewählt), und
# Filtern nach Anfang statt unscharf.
ID_SELECT_OPTIONS: dict[str, Any] = {"select_all": False, "filter_mode": "prefix"}

GROUP_COLORS = [
    "#2a78d6", "#e8743b", "#19a979", "#d6455d", "#8e6cc9",
    "#c9a20f", "#13a4b4", "#c45ab3", "#6b8e23", "#945d3c",
]


# ---------------------------------------------------------------------------
# Daten laden und speichern
# ---------------------------------------------------------------------------

@st.cache_data(show_spinner=False)
def cached_paired_files(corpus_name: str) -> dict[str, tuple[Path, Path]]:
    return get_paired_files(corpus_name)


@st.cache_data(show_spinner="Lade Sätze aus der CAS …")
def cached_sentences(xmi_path_str: str) -> list[dict[str, Any]]:
    return load_sentences(Path(xmi_path_str))


# ---------------------------------------------------------------------------
# Alignierung auswerten
# ---------------------------------------------------------------------------

def compute_groups(data: dict[str, Any]) -> list[dict[str, Any]]:
    """Zusammenhängende Gruppen (Union-Find) über Original- und vereinfachte Sätze."""
    parent: dict[tuple[str, int], tuple[str, int]] = {}

    def find(x: tuple[str, int]) -> tuple[str, int]:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for s in data["orig_sentences"]:
        parent[("o", s["id"])] = ("o", s["id"])
    for s in data["simple_sentences"]:
        parent[("s", s["id"])] = ("s", s["id"])
    for o, s, _ in data["alignment"]:
        if ("o", o) in parent and ("s", s) in parent:
            parent[find(("o", o))] = find(("s", s))

    members: dict[tuple[str, int], dict[str, list[int]]] = {}
    for node in parent:
        side, idx = node
        members.setdefault(find(node), {"o": [], "s": []})[side].append(idx)

    no_match_o = set(data["no_match"]["orig"])
    no_match_s = set(data["no_match"]["simple"])

    groups = []
    for m in members.values():
        o_ids, s_ids = sorted(m["o"]), sorted(m["s"])
        n_o, n_s = len(o_ids), len(s_ids)
        if n_o and n_s:
            kind = f"{'1' if n_o == 1 else 'n'}:{'1' if n_s == 1 else 'n'}"
            kind = "n:m" if kind == "n:n" else kind
        elif n_o:
            kind = "gestrichen" if o_ids[0] in no_match_o else "offen"
        else:
            kind = "hinzugefügt" if s_ids[0] in no_match_s else "offen"
        o_set = set(o_ids)
        links = [edge for edge in data["alignment"] if edge[0] in o_set]
        groups.append({"orig": o_ids, "simple": s_ids, "type": kind, "links": links})

    groups.sort(key=lambda g: (min(g["orig"], default=10**9), min(g["simple"], default=10**9)))
    return groups


# ---------------------------------------------------------------------------
# Hilfsfunktionen für die Anzeige
# ---------------------------------------------------------------------------

_MD_SPECIAL = re.compile(r"([\\`*_{}\[\]()#+\-.!|<>$~])")


def md_escape(text: str) -> str:
    return _MD_SPECIAL.sub(r"\\\1", text)


def sanitize_annotator(name: str) -> str:
    # Führende "_" sind für interne Ordner reserviert
    return re.sub(r"[^A-Za-z0-9_-]", "", name.strip().replace(" ", "_")).lstrip("_")


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------

class Selection(NamedTuple):
    mode: str  # "annotieren" oder "auswertung"
    annotator: str
    corpus: str
    doc: str
    orig_path: Path
    simple_path: Path


MODES = {"annotieren": "✏️ Annotieren", "auswertung": "📊 Auswertung"}


def render_sidebar() -> Selection | None:
    mode = st.sidebar.radio(
        "Modus",
        list(MODES),
        format_func=MODES.get,
        key="mode",
        horizontal=True,
        label_visibility="collapsed",
    )
    st.sidebar.divider()

    raw_name = st.sidebar.text_input(
        "Annotator:in",
        key="annotator",
        help="Kürzel oder Name. Erlaubt: Buchstaben, Ziffern, _ und -.",
    )
    annotator = sanitize_annotator(raw_name)
    if not annotator:
        st.sidebar.info("Bitte zuerst ein Kürzel eingeben.")
        return None
    if annotator != raw_name:
        st.sidebar.caption(f"Gespeichert als `{annotator}`")

    corpus_name = st.sidebar.selectbox("Korpus", list(PAIRED_CORPORA), key="corpus")
    for d in get_corpus_dirs(corpus_name):
        if not d.is_dir():
            st.sidebar.error(f"Ordner nicht gefunden: `{d}`")
            return None

    pairs = cached_paired_files(corpus_name)
    docs = list(pairs)
    if not docs:
        st.sidebar.warning("Keine Dokumentpaare gefunden.")
        return None

    statuses = {doc: doc_status(annotation_path(annotator, corpus_name, doc)) for doc in docs}
    # Das geöffnete Dokument wird erst nach der Seitenleiste gespeichert. Ein gerade
    # geänderter Status (z. B. "fertig") steht dann noch nicht in der Datei.
    active = st.session_state.get("active_prefix", "")
    active_data = st.session_state.get(f"{active}|data")
    for doc in docs:
        if active == f"{annotator}|{corpus_name}|{doc}" and active_data is not None:
            statuses[doc] = active_data["status"]
    n_done = sum(s == "done" for s in statuses.values())
    st.sidebar.progress(n_done / len(docs), text=f"{n_done} von {len(docs)} fertig")

    doc_key = f"doc_select|{corpus_name}"

    def current_doc() -> str:
        """Ausgewähltes Dokument. Ändert sich das Symbol vor dem Namen (z. B. ✏️ -> ✅),
        liefert Streamlit statt des Namens manchmal die alte Beschriftung zurück."""
        value = st.session_state.get(doc_key)
        if value in docs:
            return value
        if isinstance(value, str):
            name = value.split(None, 1)[-1].strip()
            if name in docs:
                return name
        return docs[0]

    st.session_state[doc_key] = current_doc()

    def step(delta: int) -> None:
        i = docs.index(current_doc())
        st.session_state[doc_key] = docs[(i + delta) % len(docs)]

    def next_open() -> None:
        i = docs.index(current_doc())
        for k in range(1, len(docs) + 1):
            candidate = docs[(i + k) % len(docs)]
            if statuses[candidate] != "done":
                st.session_state[doc_key] = candidate
                return

    doc = st.sidebar.selectbox(
        "Dokument",
        docs,
        key=doc_key,
        format_func=lambda d: f"{STATUS_ICONS[statuses[d]]} {d}",
    )

    c1, c2, c3 = st.sidebar.columns(3)
    c1.button("◀", on_click=step, args=(-1,), width="stretch", help="Vorheriges Dokument")
    c2.button("▶", on_click=step, args=(1,), width="stretch", help="Nächstes Dokument")
    c3.button("⏭", on_click=next_open, width="stretch", help="Nächstes nicht fertiges Dokument")

    st.sidebar.caption(f"Dokument {docs.index(doc) + 1} von {len(docs)}")

    return Selection(mode, annotator, corpus_name, doc, *pairs[doc])


# ---------------------------------------------------------------------------
# Tab: Annotieren
# ---------------------------------------------------------------------------

def init_session_state(prefix: str, data: dict[str, Any]) -> None:
    """Widget-Zustände beim Wechsel auf ein Dokument aus der gespeicherten Annotation setzen.

    Streamlit verwirft Widget-Werte von Dokumenten, die gerade nicht angezeigt werden.
    Deshalb wird bei jedem Dokumentwechsel neu aus der Datei initialisiert.
    """
    if st.session_state.get("active_prefix") == prefix:
        return
    set_widget_state(prefix, data, data["alignment"], data["no_match"])
    st.session_state[f"{prefix}|status"] = status_choice(data["status"])
    st.session_state[f"{prefix}|data"] = data
    st.session_state[f"{prefix}|saved"] = annotation_content(data)
    st.session_state["active_prefix"] = prefix


def set_widget_state(
        prefix: str,
        data: dict[str, Any],
        alignment: list[list[Any]],
        no_match: dict[str, list[int]],
) -> None:
    """Formular-Widgets auf eine bestimmte Alignierung setzen.

    Die Widgets im Tab "Annotieren" sind die Quelle der Wahrheit. Wer die Alignierung
    anders ändert (z. B. der grafische Editor), setzt deshalb diese Widget-Werte.
    """
    links: dict[int, list[int]] = {}
    elaborations: dict[int, list[int]] = {}
    for o, s, link_type in alignment:
        links.setdefault(o, []).append(s)
        if link_type == ELABORATION:
            elaborations.setdefault(o, []).append(s)
    for sent in data["orig_sentences"]:
        i = sent["id"]
        st.session_state[f"{prefix}|o{i}"] = sorted(links.get(i, []))
        st.session_state[f"{prefix}|oe{i}"] = sorted(elaborations.get(i, []))
        st.session_state[f"{prefix}|onm{i}"] = i in no_match["orig"]
    for sent in data["simple_sentences"]:
        j = sent["id"]
        st.session_state[f"{prefix}|snm{j}"] = j in no_match["simple"]


def collect_from_widgets(prefix: str, data: dict[str, Any]) -> None:
    alignment = []
    no_match_o = []
    for sent in data["orig_sentences"]:
        i = sent["id"]
        targets = st.session_state.get(f"{prefix}|o{i}", [])
        elaborated = set(st.session_state.get(f"{prefix}|oe{i}") or [])
        alignment.extend(
            [i, j, ELABORATION if j in elaborated else DEFAULT_LINK_TYPE] for j in targets
        )
        if not targets and st.session_state.get(f"{prefix}|onm{i}"):
            no_match_o.append(i)

    linked_s = {j for _, j, _ in alignment}
    no_match_s = [
        sent["id"] for sent in data["simple_sentences"]
        if sent["id"] not in linked_s and st.session_state.get(f"{prefix}|snm{sent['id']}")
    ]

    data["alignment"] = sorted(alignment)
    data["no_match"] = {"orig": no_match_o, "simple": no_match_s}
    if data["status"] == "new" and (alignment or no_match_o or no_match_s):
        data["status"] = "in_progress"


def persist(prefix: str, path: Path, data: dict[str, Any]) -> bool:
    """Speichern, falls sich etwas geändert hat. Gibt True zurück, wenn gespeichert wurde."""
    content = annotation_content(data)
    if content == st.session_state[f"{prefix}|saved"]:
        return False
    data["updated"] = now_iso()
    write_annotation(path, data)
    st.session_state[f"{prefix}|saved"] = content
    return True


STATUS_CHOICES = {"in_progress": "✏️ In Bearbeitung", "done": "✅ Fertig"}


def status_choice(status: str) -> str:
    """Wert für den Status-Umschalter ("new" wird als "In Bearbeitung" angezeigt)."""
    return "done" if status == "done" else "in_progress"


def is_readonly(data: dict[str, Any]) -> bool:
    return data["status"] == "done"


def on_status_change(prefix: str) -> None:
    data = st.session_state[f"{prefix}|data"]
    value = st.session_state.get(f"{prefix}|status")
    if value is None:
        # Aktive Option erneut angeklickt (abgewählt) -> bisherigen Status behalten
        st.session_state[f"{prefix}|status"] = status_choice(data["status"])
        return
    if value != status_choice(data["status"]):
        if value != "done":
            unlock_widgets(prefix, data)
        data["status"] = value


def reopen_document(prefix: str) -> None:
    data = st.session_state[f"{prefix}|data"]
    unlock_widgets(prefix, data)
    data["status"] = "in_progress"
    st.session_state[f"{prefix}|status"] = "in_progress"


def unlock_widgets(prefix: str, data: dict[str, Any]) -> None:
    """Im Schreibschutz werden keine Formular-Widgets gezeichnet, deshalb verwirft Streamlit
    ihre Werte. Beim Entsperren werden sie aus den gespeicherten Daten neu gesetzt."""
    set_widget_state(prefix, data, data["alignment"], data["no_match"])


def faded_chip(label: str, color: str, dashed: bool = False) -> str:
    """Chip in blasser Gruppenfarbe (label und color stammen nur aus dieser App)."""
    style = (
        f"display:inline-block;margin:2px 4px 2px 0;padding:1px 9px;border-radius:12px;"
        f"font-size:13px;color:#444;background:{color}26;"
        f"border:1.5px {'dashed' if dashed else 'solid'} {color}99;"
    )
    return f'<span style="{style}">{html.escape(label)}</span>'


def format_saved_time(iso: str | None) -> str:
    if not iso:
        return ""
    t = datetime.fromisoformat(iso)
    if t.date() == datetime.now().date():
        return t.strftime("%H:%M:%S")
    return t.strftime("%d.%m.%Y, %H:%M")


def render_status_bar(
        prefix: str,
        data: dict[str, Any],
        open_o: list[int],
        open_s: list[int],
        saved_now: bool,
) -> None:
    c1, c2, c3 = st.columns([1.3, 1.2, 2], vertical_alignment="center")
    c1.segmented_control(
        "Status",
        options=list(STATUS_CHOICES),
        format_func=STATUS_CHOICES.get,
        key=f"{prefix}|status",
        on_change=on_status_change,
        args=(prefix,),
        label_visibility="collapsed",
    )

    if saved_now:
        c2.markdown(f":green[💾 **Gespeichert** · {format_saved_time(data['updated'])}]")
    elif data.get("updated"):
        c2.markdown(f":gray[💾 Alle Änderungen gespeichert · {format_saved_time(data['updated'])}]")
    else:
        c2.markdown(":gray[Noch keine Änderungen]")

    n_open = len(open_o) + len(open_s)
    summary = (
        f"{len(data['alignment'])} {'Verbindung' if len(data['alignment']) == 1 else 'Verbindungen'} · "
        f"offen: {len(open_o)} Original, {len(open_s)} vereinfacht"
    )
    if n_open:
        with c3.expander(summary):
            st.markdown(
                ", ".join([f"O{i}" for i in open_o] + [f"S{j}" for j in open_s])
            )
    else:
        c3.markdown(f"{summary} ✓")

    if is_readonly(data):
        b1, b2 = st.columns([4, 1], vertical_alignment="center")
        b1.info(
            "Dieses Dokument ist als **fertig** markiert und schreibgeschützt.",
            icon="🔒",
        )
        b2.button(
            "Weiter bearbeiten",
            on_click=reopen_document,
            args=(prefix,),
            width="stretch",
            key=f"{prefix}|reopen",
        )


def open_sentences(data: dict[str, Any]) -> tuple[list[int], list[int]]:
    """Weder verbundene noch als "kein Gegenstück" markierte Sätze."""
    linked_o = {o for o, _, _ in data["alignment"]}
    linked_s = {s for _, s, _ in data["alignment"]}
    open_o = [
        s["id"] for s in data["orig_sentences"]
        if s["id"] not in linked_o and s["id"] not in data["no_match"]["orig"]
    ]
    open_s = [
        s["id"] for s in data["simple_sentences"]
        if s["id"] not in linked_s and s["id"] not in data["no_match"]["simple"]
    ]
    return open_o, open_s


def render_readonly_list(data: dict[str, Any]) -> None:
    """Listenansicht für fertige Dokumente: Verbindungen als blasse Chips in Gruppenfarben."""
    color_of, _ = group_styles(compute_groups(data))
    targets: dict[int, list[tuple[int, str]]] = {}
    sources: dict[int, list[tuple[int, str]]] = {}
    for o, s, t in data["alignment"]:
        targets.setdefault(o, []).append((s, t))
        sources.setdefault(s, []).append((o, t))
    no_match_o = set(data["no_match"]["orig"])
    no_match_s = set(data["no_match"]["simple"])

    def chips(side: str, idx: int, links: list[tuple[int, str]], no_match: bool, arrow: str) -> str:
        color = color_of[(side, idx)]
        if links:
            other = "S" if side == "o" else "O"
            parts = []
            for k, t in sorted(links):
                short = LINK_TYPES[t]["short"]
                label = f"{arrow} {other}{k}" + (f" ({short})" if short else "")
                parts.append(faded_chip(label, color, dashed=bool(LINK_TYPES[t]["dash"])))
            return "".join(parts)
        if no_match:
            return faded_chip("gestrichen" if side == "o" else "neu hinzugefügt", color)
        return faded_chip("offen", "#e8743b")

    left, right = st.columns(2, gap="large")
    for col, side, title, sentences, links, no_match, label, arrow in (
            (left, "o", "Original", data["orig_sentences"], targets, no_match_o, "O", "→"),
            (right, "s", "Vereinfacht", data["simple_sentences"], sources, no_match_s, "S", "←"),
    ):
        with col:
            st.subheader(f"{title} ({len(sentences)} Sätze)")
            for sent in sentences:
                i = sent["id"]
                with st.container(border=True):
                    st.markdown(f"**{label}{i}** &nbsp; {md_escape(sent['text'])}")
                    st.html(chips(side, i, links.get(i, []), i in no_match, arrow))


def render_annotation_tab(
        prefix: str,
        path: Path,
        data: dict[str, Any],
        status_slot: Any,
) -> None:
    orig = data["orig_sentences"]
    simple = data["simple_sentences"]
    simple_ids = [s["id"] for s in simple]
    readonly = is_readonly(data)
    if readonly:
        # Keine Formular-Widgets: Daten bleiben unverändert, nur der Status kann sich
        # gerade geändert haben und muss gespeichert werden.
        render_readonly_list(data)
        saved_now = persist(prefix, path, data)
        open_o, open_s = open_sentences(data)
        with status_slot:
            render_status_bar(prefix, data, open_o, open_s, saved_now)
        return

    with st.expander("Anleitung"):
        st.markdown(
            "- Wähle für jeden **Originalsatz (O)** die vereinfachten Sätze **(S)**, zu denen er gehört.\n"
            "- Mehrere Auswahlen = Satz wurde aufgeteilt. Mehrere O-Sätze mit demselben S = zusammengefasst.\n"
            "- **Erläuterung**: Unter der Auswahl die S-Sätze anklicken, die den Originalsatz erläutern. "
            "Diese Verbindungen werden in der grafischen Ansicht und in der Auswertung gestrichelt gezeichnet.\n"
            "- **kein Gegenstück**: Satz wurde gestrichen (O) bzw. neu hinzugefügt (S).\n"
            "- Rechts siehst du, welche vereinfachten Sätze schon verknüpft sind.\n"
            "- Jede Änderung wird sofort gespeichert (Anzeige oben).\n"
            "- Mit **Status → Fertig** wird das Dokument schreibgeschützt. "
            "„Weiter bearbeiten“ hebt das wieder auf."
        )

    left, right = st.columns(2, gap="large")

    with left:
        st.subheader(f"Original ({len(orig)} Sätze)")
        for sent in orig:
            i = sent["id"]
            ms_key = f"{prefix}|o{i}"
            with st.container(border=True):
                st.markdown(f"**O{i}** &nbsp; {md_escape(sent['text'])}")
                c1, c2 = st.columns([4, 1.3], vertical_alignment="center")
                c1.multiselect(
                    f"O{i} gehört zu",
                    options=simple_ids,
                    key=ms_key,
                    format_func=lambda j: f"S{j}",
                    placeholder="Vereinfachte Sätze wählen …",
                    label_visibility="collapsed",
                    **ID_SELECT_OPTIONS,
                    disabled=readonly,
                )
                c2.checkbox(
                    "kein Gegenstück",
                    key=f"{prefix}|onm{i}",
                    disabled=readonly or bool(st.session_state.get(ms_key)),
                )
                targets = st.session_state.get(ms_key) or []
                if targets:
                    el_key = f"{prefix}|oe{i}"
                    # Abgewählte Sätze auch aus der Erläuterungs-Auswahl entfernen
                    st.session_state[el_key] = [
                        j for j in (st.session_state.get(el_key) or []) if j in targets
                    ]
                    st.pills(
                        "Erläuterung",
                        options=targets,
                        selection_mode="multi",
                        key=el_key,
                        format_func=lambda j: f"S{j}",
                        help="Verbindungen anklicken, die eine Erläuterung sind.",
                        disabled=readonly,
                    )

    # Verknüpfungen nach dem Rendern der Original-Widgets einsammeln
    linked_from: dict[int, list[str]] = {}
    for sent in orig:
        i = sent["id"]
        elaborated = set(st.session_state.get(f"{prefix}|oe{i}") or [])
        for j in st.session_state.get(f"{prefix}|o{i}", []):
            suffix = f" ({LINK_TYPES[ELABORATION]['short']})" if j in elaborated else ""
            linked_from.setdefault(j, []).append(f"O{i}{suffix}")

    with right:
        st.subheader(f"Vereinfacht ({len(simple)} Sätze)")
        for sent in simple:
            j = sent["id"]
            sources = linked_from.get(j, [])
            with st.container(border=True):
                st.markdown(f"**S{j}** &nbsp; {md_escape(sent['text'])}")
                c1, c2 = st.columns([4, 1.3], vertical_alignment="center")
                if sources:
                    c1.markdown(":green-badge[← " + ", ".join(sources) + "]")
                elif st.session_state.get(f"{prefix}|snm{j}"):
                    c1.markdown(":gray-badge[neu hinzugefügt]")
                else:
                    c1.markdown(":orange-badge[offen]")
                c2.checkbox(
                    "kein Gegenstück",
                    key=f"{prefix}|snm{j}",
                    disabled=readonly or bool(sources),
                )

    collect_from_widgets(prefix, data)
    open_o, open_s = open_sentences(data)

    saved_now = persist(prefix, path, data)
    with status_slot:
        render_status_bar(prefix, data, open_o, open_s, saved_now)


# ---------------------------------------------------------------------------
# Tab: Grafisch annotieren
# ---------------------------------------------------------------------------

GRAPH_CSS = """
.ae-root { font-family: system-ui, -apple-system, sans-serif; font-size: 14px; color: #222; }
.ae-toolbar { position: sticky; top: 0; z-index: 5; display: flex; flex-wrap: wrap; gap: 8px 14px;
              align-items: center; padding: 10px 12px; margin-bottom: 12px; background: #f6f7f9;
              border: 1px solid #e3e5e8; border-radius: 8px; }
.ae-group { display: inline-flex; gap: 4px; align-items: center; }
.ae-label { color: #555; margin-right: 2px; }
.ae-btn { font: inherit; padding: 4px 10px; border-radius: 6px; border: 1px solid #c9cdd2;
          background: #fff; color: #222; cursor: pointer; }
.ae-btn:hover:not(:disabled) { border-color: #2a78d6; }
.ae-btn:disabled { opacity: .45; cursor: default; }
.ae-btn.on { background: #2a78d6; border-color: #2a78d6; color: #fff; }
.ae-btn.primary { background: #2a78d6; border-color: #2a78d6; color: #fff; }
.ae-btn.danger { border-color: #d6455d; color: #d6455d; }
.ae-info { color: #444; flex: 1 1 260px; }
.ae-legend { display: inline-flex; gap: 12px; color: #555; font-size: 13px; }
.ae-legend span { display: inline-flex; align-items: center; gap: 5px; }
.ae-wrap { position: relative; display: grid; grid-template-columns: 1fr 120px 1fr; }
.ae-col h4 { margin: 4px 0 10px; font-size: 15px; color: #444; }
.ae-sent { background: #fff; border: 1px solid #e3e5e8; border-left: 6px solid; border-right: 6px solid;
           border-radius: 6px; padding: 6px 10px; margin-bottom: 8px; line-height: 1.4; cursor: pointer;
           user-select: none; transition: box-shadow .1s; }
.ae-sent:hover { box-shadow: 0 0 0 2px #2a78d655; }
.ae-root.ro .ae-sent { cursor: default; }
.ae-root.ro .ae-sent:hover { box-shadow: none; }
.ae-root.ro .ae-svg path.line { opacity: .4; }
.ae-sent.sel { box-shadow: 0 0 0 3px #2a78d6; background: #eef5ff; }
.ae-sent.nomatch { border-top-style: dashed; border-bottom-style: dashed; color: #666; }
.ae-id { font-weight: 700; color: #555; margin-right: 4px; }
.ae-svg { position: absolute; inset: 0; width: 100%; height: 100%; pointer-events: none; overflow: visible; }
.ae-svg path { fill: none; }
.ae-svg path.line { stroke-width: 2.5; opacity: .8; }
.ae-svg path.line.sel { stroke-width: 5; opacity: 1; }
.ae-svg path.hit { stroke: transparent; stroke-width: 14; pointer-events: stroke; cursor: pointer; }
"""

GRAPH_JS = """
const NS = "http://www.w3.org/2000/svg";

function el(tag, cls, text) {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  if (text !== undefined) e.textContent = text;
  return e;
}

export default function (component) {
  const { data, setTriggerValue, parentElement } = component;

  let root = parentElement.querySelector(".ae-root");
  if (!root) {
    root = el("div", "ae-root");
    parentElement.appendChild(root);
  }
  // UI-Zustand (Auswahl) überlebt Reruns, wird aber beim Dokumentwechsel zurückgesetzt
  const S = root._ae || (root._ae = {});
  if (S.doc !== data.doc) {
    Object.assign(S, { doc: data.doc, selO: new Set(), selS: new Set(), edge: null,
                       linkType: data.default_type });
  }
  const edgeExists = (e) => e && data.edges.some(([o, s]) => o === e[0] && s === e[1]);
  if (!edgeExists(S.edge)) S.edge = null;

  const typeOf = Object.fromEntries(data.types.map((t) => [t.key, t]));
  const ids = (set, p) => [...set].sort((a, b) => a - b).map((i) => p + i).join(", ");

  function send(action) {
    setTriggerValue("action", { ...action, nonce: Date.now() });
    S.selO.clear(); S.selS.clear(); S.edge = null;
    render();
  }

  let resizeObs = null;

  function render() {
    root.replaceChildren();
    root.classList.toggle("ro", !!data.readonly);
    if (resizeObs) resizeObs.disconnect();

    // ---------- Werkzeugleiste ----------
    const bar = el("div", "ae-toolbar");
    if (data.readonly) {
      S.selO.clear(); S.selS.clear(); S.edge = null;
      bar.append(el("div", "ae-info", "🔒 Schreibgeschützt: Das Dokument ist als fertig markiert. Zum Ändern oben „Weiter bearbeiten“ klicken."));
    } else {
    const typeGroup = el("div", "ae-group");
    typeGroup.append(el("span", "ae-label", "Art:"));
    const currentType = S.edge
      ? data.edges.find(([o, s]) => o === S.edge[0] && s === S.edge[1])[3]
      : S.linkType;
    for (const t of data.types) {
      const b = el("button", "ae-btn" + (t.key === currentType ? " on" : ""), t.label);
      b.onclick = () => {
        if (S.edge) send({ type: "set_type", edge: S.edge, link_type: t.key });
        else { S.linkType = t.key; render(); }
      };
      typeGroup.append(b);
    }
    bar.append(typeGroup);

    const hasSel = S.selO.size + S.selS.size > 0;
    const actions = el("div", "ae-group");
    if (S.edge) {
      const del = el("button", "ae-btn danger", "Verbindung löschen");
      del.onclick = () => send({ type: "delete", edge: S.edge });
      actions.append(del);
    } else {
      const conn = el("button", "ae-btn primary", "Verbinden");
      conn.disabled = !(S.selO.size && S.selS.size);
      conn.onclick = () => send({ type: "connect", orig: [...S.selO], simple: [...S.selS],
                                  link_type: S.linkType });
      const nm = el("button", "ae-btn", "Kein Gegenstück");
      nm.disabled = !hasSel;
      nm.title = "Ausgewählte, unverbundene Sätze als gestrichen bzw. hinzugefügt markieren (erneut klicken hebt auf)";
      nm.onclick = () => send({ type: "no_match", orig: [...S.selO], simple: [...S.selS] });
      actions.append(conn, nm);
    }
    const clear = el("button", "ae-btn", "Auswahl aufheben");
    clear.disabled = !hasSel && !S.edge;
    clear.onclick = () => { S.selO.clear(); S.selS.clear(); S.edge = null; render(); };
    actions.append(clear);
    bar.append(actions);

    let info;
    if (S.edge) {
      info = `Verbindung O${S.edge[0]} → S${S.edge[1]} (${typeOf[currentType].label}): Art wählen oder löschen.`;
    } else if (hasSel) {
      info = `Auswahl: ${ids(S.selO, "O") || "–"}  ↔  ${ids(S.selS, "S") || "–"}`;
    } else {
      info = "Sätze links und rechts anklicken, dann „Verbinden“. Eine Linie anklicken, um sie zu ändern oder zu löschen.";
    }
    bar.append(el("div", "ae-info", info));
    }

    const legend = el("div", "ae-legend");
    for (const t of data.types) {
      const item = el("span");
      const sv = document.createElementNS(NS, "svg");
      sv.setAttribute("width", "30"); sv.setAttribute("height", "10");
      const ln = document.createElementNS(NS, "line");
      for (const [k, v] of Object.entries({ x1: 0, y1: 5, x2: 30, y2: 5, stroke: "#666", "stroke-width": 2.5 }))
        ln.setAttribute(k, v);
      if (t.dash) ln.setAttribute("stroke-dasharray", t.dash);
      sv.append(ln);
      item.append(sv, document.createTextNode(t.label));
      legend.append(item);
    }
    bar.append(legend);
    root.append(bar);

    // ---------- Sätze ----------
    const wrap = el("div", "ae-wrap");
    const boxes = {};
    function column(side, title, sentences, prefix, sel) {
      const col = el("div", "ae-col");
      col.append(el("h4", null, title));
      for (const s of sentences) {
        const box = el("div", "ae-sent" + (sel.has(s.id) ? " sel" : "") + (s.nomatch ? " nomatch" : ""));
        const c = data.readonly ? s.color + "80" : s.color;  // 50 % Deckkraft
        box.style.borderLeftColor = c;
        box.style.borderRightColor = c;
        box.append(el("span", "ae-id", prefix + s.id), document.createTextNode(" " + s.text));
        if (!data.readonly) box.onclick = () => {
          S.edge = null;
          if (sel.has(s.id)) sel.delete(s.id); else sel.add(s.id);
          render();
        };
        boxes[side + s.id] = box;
        col.append(box);
      }
      return col;
    }
    const svg = document.createElementNS(NS, "svg");
    svg.classList.add("ae-svg");
    wrap.append(
      column("o", "Original", data.orig, "O", S.selO),
      el("div"),
      column("s", "Vereinfacht", data.simple, "S", S.selS),
      svg,
    );
    root.append(wrap);

    // ---------- Linien ----------
    function draw() {
      svg.replaceChildren();
      const w = wrap.getBoundingClientRect();
      for (const [o, s, color, type] of data.edges) {
        const a = boxes["o" + o].getBoundingClientRect();
        const b = boxes["s" + s].getBoundingClientRect();
        const x1 = a.right - w.left, y1 = a.top + a.height / 2 - w.top;
        const x2 = b.left - w.left, y2 = b.top + b.height / 2 - w.top;
        const mx = (x1 + x2) / 2;
        const d = `M${x1},${y1} C${mx},${y1} ${mx},${y2} ${x2},${y2}`;
        const isSel = S.edge && S.edge[0] === o && S.edge[1] === s;
        const line = document.createElementNS(NS, "path");
        line.setAttribute("d", d);
        line.setAttribute("stroke", color);
        line.setAttribute("class", "line" + (isSel ? " sel" : ""));
        if (typeOf[type] && typeOf[type].dash) line.setAttribute("stroke-dasharray", typeOf[type].dash);
        const hit = document.createElementNS(NS, "path");
        hit.setAttribute("d", d);
        hit.setAttribute("class", "hit");
        hit.addEventListener("click", () => {
          S.selO.clear(); S.selS.clear();
          S.edge = isSel ? null : [o, s];
          render();
        });
        if (data.readonly) svg.append(line); else svg.append(line, hit);
      }
    }
    resizeObs = new ResizeObserver(draw);
    resizeObs.observe(wrap);
    draw();
  }

  render();
  return () => { if (resizeObs) resizeObs.disconnect(); };
}
"""


@st.cache_resource
def graph_editor_component(css: str, js: str) -> Any:
    """Bidirektionale Komponente einmal registrieren (Satztexte setzt das JS per textContent).

    CSS und JS sind Argumente, damit Änderungen daran den Cache ungültig machen.
    """
    return st.components.v2.component("alignment_editor", css=css, js=js)


def _valid_ids(values: Any, n: int) -> list[int]:
    if not isinstance(values, list):
        return []
    return sorted({v for v in values if is_int(v) and 0 <= v < n})


def apply_graph_action(prefix: str, component_key: str) -> None:
    """Callback: Aktion aus dem grafischen Editor auf die Formular-Widgets übertragen."""
    value = st.session_state.get(component_key)
    action = value.get("action") if isinstance(value, dict) else getattr(value, "action", None)
    data = st.session_state.get(f"{prefix}|data")
    if not isinstance(action, dict) or data is None or is_readonly(data):
        return

    n_o, n_s = len(data["orig_sentences"]), len(data["simple_sentences"])
    edges = {(o, s): t for o, s, t in data["alignment"]}
    no_match = {"orig": set(data["no_match"]["orig"]), "simple": set(data["no_match"]["simple"])}
    kind = action.get("type")
    link_type = action.get("link_type")
    if link_type not in LINK_TYPES:
        link_type = DEFAULT_LINK_TYPE

    edge = action.get("edge")
    edge_key = (
        tuple(edge) if isinstance(edge, list) and len(edge) == 2 and all(map(is_int, edge)) else None
    )

    if kind == "connect":
        orig_ids, simple_ids = _valid_ids(action.get("orig"), n_o), _valid_ids(action.get("simple"), n_s)
        for o in orig_ids:
            for s in simple_ids:
                edges[(o, s)] = link_type
        no_match["orig"] -= set(orig_ids)
        no_match["simple"] -= set(simple_ids)
    elif kind == "delete" and edge_key in edges:
        del edges[edge_key]
    elif kind == "set_type" and edge_key in edges:
        edges[edge_key] = link_type
    elif kind == "no_match":
        linked_o = {o for o, _ in edges}
        linked_s = {s for _, s in edges}
        orig_ids = [i for i in _valid_ids(action.get("orig"), n_o) if i not in linked_o]
        simple_ids = [j for j in _valid_ids(action.get("simple"), n_s) if j not in linked_s]
        already = all(i in no_match["orig"] for i in orig_ids) and all(
            j in no_match["simple"] for j in simple_ids
        )
        for side, chosen in (("orig", orig_ids), ("simple", simple_ids)):
            if already:
                no_match[side] -= set(chosen)
            else:
                no_match[side] |= set(chosen)
    else:
        return

    alignment = [[o, s, t] for (o, s), t in sorted(edges.items())]
    set_widget_state(
        prefix, data, alignment, {k: sorted(v) for k, v in no_match.items()}
    )


def render_graph_tab(prefix: str, data: dict[str, Any]) -> None:
    groups = compute_groups(data)
    color_of, _ = group_styles(groups)
    no_match_o = set(data["no_match"]["orig"])
    no_match_s = set(data["no_match"]["simple"])

    payload = {
        "doc": prefix,
        "orig": [
            {"id": s["id"], "text": s["text"], "color": color_of[("o", s["id"])],
             "nomatch": s["id"] in no_match_o}
            for s in data["orig_sentences"]
        ],
        "simple": [
            {"id": s["id"], "text": s["text"], "color": color_of[("s", s["id"])],
             "nomatch": s["id"] in no_match_s}
            for s in data["simple_sentences"]
        ],
        "edges": [[o, s, color_of[("o", o)], t] for o, s, t in data["alignment"]],
        "types": [{"key": k, "label": v["label"], "dash": v["dash"]} for k, v in LINK_TYPES.items()],
        "default_type": DEFAULT_LINK_TYPE,
        "readonly": is_readonly(data),
    }
    # Komponenten-Schlüssel dürfen kein "__" enthalten (kommt in Dokumentnamen vor)
    component_key = "graph-" + hashlib.sha1(prefix.encode()).hexdigest()[:16]
    graph_editor_component(GRAPH_CSS, GRAPH_JS)(
        key=component_key,
        data=payload,
        on_action_change=lambda: apply_graph_action(prefix, component_key),
    )


# ---------------------------------------------------------------------------
# Modus: Auswertung
# ---------------------------------------------------------------------------

def group_styles(
        groups: list[dict[str, Any]],
) -> tuple[dict[tuple[str, int], str], dict[tuple[str, int], int]]:
    """Farbe und Gruppennummer für jeden Satz, Schlüssel ("o"|"s", id)."""
    color_of: dict[tuple[str, int], str] = {}
    group_of: dict[tuple[str, int], int] = {}
    k = 0
    for g_idx, g in enumerate(groups):
        if g["orig"] and g["simple"]:
            color = GROUP_COLORS[k % len(GROUP_COLORS)]
            k += 1
        elif g["type"] in ("gestrichen", "hinzugefügt"):
            color = "#9aa0a6"
        else:
            color = "#d0d4d9"
        for i in g["orig"]:
            color_of[("o", i)] = color
            group_of[("o", i)] = g_idx
        for j in g["simple"]:
            color_of[("s", j)] = color
            group_of[("s", j)] = g_idx
    return color_of, group_of


def render_alignment_svg(data: dict[str, Any], groups: list[dict[str, Any]]) -> None:
    color_of, group_of = group_styles(groups)

    def boxes(side: str, sentences: list[dict[str, Any]], label: str) -> str:
        nm = set(data["no_match"]["orig" if side == "o" else "simple"])
        out = []
        for s in sentences:
            key = (side, s["id"])
            extra = " nomatch" if s["id"] in nm else ""
            out.append(
                f'<div class="sent{extra}" id="{side}{s["id"]}" data-g="{group_of[key]}" '
                f'style="border-left-color:{color_of[key]}; border-right-color:{color_of[key]}">'
                f'<span class="id">{label}{s["id"]}</span> {html.escape(s["text"])}</div>'
            )
        return "\n".join(out)

    edges = [
        [o, s, color_of[("o", o)], LINK_TYPES[t]["dash"] or ""]
        for o, s, t in data["alignment"]
    ]
    # Für die Einbettung in <script>: <, > und & maskieren, damit nie ein "</script>"
    # oder "<!--" entstehen kann, egal was in den Daten steht.
    edges_js = (
        json.dumps(edges)
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .replace("&", "\\u0026")
    )

    legend = "".join(
        f'<span><svg><line x1="0" y1="5" x2="36" y2="5" stroke="#666" stroke-width="2.5" '
        f'stroke-dasharray="{t["dash"] or ""}"/></svg>{html.escape(t["label"])}</span>'
        for t in LINK_TYPES.values()
    )

    page = f"""
<style>
  body {{ margin: 0; font-family: system-ui, -apple-system, sans-serif; font-size: 14px; }}
  #wrap {{ position: relative; display: grid; grid-template-columns: 1fr 120px 1fr; }}
  .col h4 {{ margin: 4px 0 10px; font-size: 15px; color: #444; }}
  .sent {{ background: #fff; color: #222; border: 1px solid #e3e5e8;
           border-left: 6px solid; border-right: 6px solid;
           border-radius: 6px; padding: 6px 10px; margin-bottom: 8px; line-height: 1.4;
           transition: opacity .15s, box-shadow .15s; }}
  .sent.nomatch {{ border-style: dashed; border-left-style: solid; border-right-style: solid; color: #666; }}
  .id {{ font-weight: 700; color: #555; margin-right: 4px; }}
  #svg {{ position: absolute; inset: 0; width: 100%; height: 100%; pointer-events: none; overflow: visible; }}
  path {{ fill: none; stroke-width: 2.5; opacity: .75; transition: opacity .15s; }}
  #wrap.hl .sent:not(.on) {{ opacity: .3; }}
  #wrap.hl path:not(.on) {{ opacity: .08; }}
  #wrap.hl .sent.on {{ box-shadow: 0 0 0 2px #0002; }}
  .legend {{ display: flex; gap: 20px; margin: 0 0 10px; color: #555; font-size: 13px; }}
  .legend span {{ display: inline-flex; align-items: center; gap: 6px; }}
  .legend svg {{ position: static; width: 36px; height: 10px; }}
</style>
<div class="legend">{legend}</div>
<div id="wrap">
  <div class="col" id="L"><h4>Original</h4>{boxes("o", data["orig_sentences"], "O")}</div>
  <div></div>
  <div class="col" id="R"><h4>Vereinfacht</h4>{boxes("s", data["simple_sentences"], "S")}</div>
  <svg id="svg"></svg>
</div>
<script>
const edges = {edges_js};
const wrap = document.getElementById("wrap");
const svg = document.getElementById("svg");
function draw() {{
  const w = wrap.getBoundingClientRect();
  svg.innerHTML = "";
  for (const [o, s, color, dash] of edges) {{
    const a = document.getElementById("o" + o).getBoundingClientRect();
    const b = document.getElementById("s" + s).getBoundingClientRect();
    const x1 = a.right - w.left, y1 = a.top + a.height / 2 - w.top;
    const x2 = b.left - w.left, y2 = b.top + b.height / 2 - w.top;
    const mx = (x1 + x2) / 2;
    const p = document.createElementNS("http://www.w3.org/2000/svg", "path");
    p.setAttribute("d", `M${{x1}},${{y1}} C${{mx}},${{y1}} ${{mx}},${{y2}} ${{x2}},${{y2}}`);
    p.setAttribute("stroke", color);
    if (dash) p.setAttribute("stroke-dasharray", dash);
    p.dataset.o = o; p.dataset.s = s;
    svg.appendChild(p);
  }}
}}
document.querySelectorAll(".sent").forEach(el => {{
  el.addEventListener("mouseenter", () => {{
    const g = el.dataset.g;
    wrap.classList.add("hl");
    document.querySelectorAll(`.sent[data-g="${{g}}"]`).forEach(x => x.classList.add("on"));
    svg.querySelectorAll("path").forEach(p => {{
      if (document.getElementById("o" + p.dataset.o).dataset.g === g) p.classList.add("on");
    }});
  }});
  el.addEventListener("mouseleave", () => {{
    wrap.classList.remove("hl");
    document.querySelectorAll(".on").forEach(x => x.classList.remove("on"));
  }});
}});
window.addEventListener("resize", draw);
new ResizeObserver(draw).observe(wrap);
draw();
</script>
"""
    # Satztexte sind per html.escape maskiert; das HTML stammt nur aus diesem Modul.
    st.iframe(page, height="content")


def render_groups_table(data: dict[str, Any], groups: list[dict[str, Any]]) -> None:
    o_text = {s["id"]: s["text"] for s in data["orig_sentences"]}
    s_text = {s["id"]: s["text"] for s in data["simple_sentences"]}
    rows = [
        {
            "Typ": g["type"],
            "Original": ", ".join(f"O{i}" for i in g["orig"]),
            "Vereinfacht": ", ".join(f"S{j}" for j in g["simple"]),
            "Erläuterungen": ", ".join(
                f"O{o}→S{s}" for o, s, t in g["links"] if t == ELABORATION
            ),
            "Originaltext": " ".join(o_text[i] for i in g["orig"]),
            "Vereinfachter Text": " ".join(s_text[j] for j in g["simple"]),
        }
        for g in groups
    ]
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")


def render_corpus_stats(annotator: str, corpus_name: str) -> None:
    folder = ANNOTATION_DIR / annotator / corpus_name
    files = sorted(folder.glob("*.json")) if folder.is_dir() else []
    only_done = st.checkbox("Nur fertige Dokumente", value=True, key="stats_only_done")

    counts: dict[str, int] = {}
    link_counts: dict[str, int] = {}
    n_docs = 0
    invalid: list[str] = []
    for f in files:
        try:
            data = read_annotation(f)
        except InvalidAnnotation:
            invalid.append(f.name)
            continue
        if not data or (only_done and data.get("status") != "done"):
            continue
        n_docs += 1
        for g in compute_groups(data):
            counts[g["type"]] = counts.get(g["type"], 0) + 1
        for _, _, t in data["alignment"]:
            link_counts[t] = link_counts.get(t, 0) + 1

    if invalid:
        st.warning(f"{len(invalid)} ungültige Datei(en) übersprungen: " + ", ".join(invalid))
    if not n_docs:
        st.info("Noch keine passenden Annotationen in diesem Korpus.")
        return

    order = ["1:1", "1:n", "n:1", "n:m", "gestrichen", "hinzugefügt", "offen"]
    df = pd.DataFrame(
        {"Typ": order, "Anzahl": [counts.get(t, 0) for t in order]}
    ).set_index("Typ")
    st.caption(f"{n_docs} Dokument(e) von `{annotator}` in {corpus_name}")
    c1, c2 = st.columns([1, 2])
    c1.dataframe(df, width="stretch")
    c2.bar_chart(df, horizontal=True)

    st.markdown("**Verbindungen nach Art**")
    st.dataframe(
        pd.DataFrame(
            {
                "Art": [t["label"] for t in LINK_TYPES.values()],
                "Anzahl": [link_counts.get(k, 0) for k in LINK_TYPES],
            }
        ),
        hide_index=True,
    )


def render_document_evaluation(sel: "Selection", viz_annotator: str) -> None:
    viz_path = annotation_path(viz_annotator, sel.corpus, sel.doc)
    try:
        data = read_annotation(viz_path)
    except InvalidAnnotation as e:
        st.error(f"Ungültige Annotationsdatei `{viz_path.name}`: {e}")
        return
    if data is None:
        st.info(f"`{viz_annotator}` hat dieses Dokument noch nicht annotiert.")
        return

    orig_sentences = cached_sentences(str(sel.orig_path.resolve()))
    simple_sentences = cached_sentences(str(sel.simple_path.resolve()))
    if not attach_texts(data, orig_sentences, simple_sentences):
        try:
            validate_annotation(data)
        except InvalidAnnotation as e:
            st.error(f"Die Annotation passt nicht zu den Sätzen in der CAS: {e}")
            return
        st.warning("Die Satzgrenzen dieser Annotation passen nicht mehr zur CAS.")

    groups = compute_groups(data)
    st.caption(
        f"Status: {STATUS_ICONS.get(data['status'], '')} {data['status']} · "
        f"zuletzt geändert: {data.get('updated') or '–'} · "
        "Mit der Maus über einen Satz fahren hebt seine Gruppe hervor."
    )
    render_alignment_svg(data, groups)

    st.subheader("Gruppen")
    render_groups_table(data, groups)

    st.download_button(
        "Dieses Dokument herunterladen (JSON)",
        json.dumps(strip_texts(data), ensure_ascii=False, indent=2),
        file_name=f"{viz_annotator}_{sel.doc}.json",
        mime="application/json",
    )


def render_corpus_evaluation(sel: "Selection", viz_annotator: str) -> None:
    """Zusammenfassung über alle Dokumente. Zeigt keine Satztexte."""
    render_corpus_stats(viz_annotator, sel.corpus)

    st.subheader("Export")
    folder = ANNOTATION_DIR / viz_annotator / sel.corpus
    valid_docs = []
    for f in sorted(folder.glob("*.json")):
        try:
            valid_docs.append(read_annotation(f))
        except InvalidAnnotation:
            continue  # wird in der Statistik oben schon gemeldet
    st.download_button(
        f"Ganzes Korpus {sel.corpus} (JSONL, {len(valid_docs)} {'Dokument' if len(valid_docs) == 1 else 'Dokumente'})",
        "\n".join(json.dumps(d, ensure_ascii=False) for d in valid_docs),
        file_name=f"{viz_annotator}_{sel.corpus}_alignments.jsonl",
        mime="application/jsonl",
        disabled=not valid_docs,
    )


# ---------------------------------------------------------------------------
# Auswertung: NLI-Abgleich (liest nur gespeicherte Ergebnisse, lädt kein Modell)
# ---------------------------------------------------------------------------

# Kategorie -> (Beschriftung, Farbe, Strichmuster). Farbe und Strich unterscheiden sich,
# damit die Kategorien auch ohne Farbsehen erkennbar bleiben.
NLI_EDGE_STYLES: dict[str, tuple[str, str, str]] = {
    "tp": ("Annotation und Modell", "#19a979", ""),
    "fn": ("nur Annotation (Modell übersehen)", "#e8743b", "8 5"),
    "fp": ("nur Modell", "#8e6cc9", "2 4"),
}


def _fmt_metric(x: float | None) -> str:
    return "–" if x is None else f"{x:.2f}"


def render_nli_svg(cmp: nli_eval.DocComparison) -> None:
    """Original links, vereinfachte Fassung rechts, Kanten nach TP/FN/FP eingefärbt."""
    pairs = cmp.pairs
    orig = {p.i: p.orig_text for p in pairs}
    simple = {p.j: p.simple_text for p in pairs} | cmp.excluded_simple

    def boxes(side: str, texts: dict[int, str], no_match: set[int],
              excluded: dict[int, str] | None = None) -> str:
        excluded = excluded or {}

        def box(k: int) -> str:
            cls = " nomatch" if k in no_match else " excluded" if k in excluded else ""
            note = ('<span class="note">Erläuterung, nicht bewertet</span>'
                    if k in excluded else "")
            return (f'<div class="sent{cls}" id="{side}{k}">'
                    f'<span class="id">{side.upper()}{k}</span> {html.escape(texts[k])}'
                    f'{note}</div>')
        return "\n".join(box(k) for k in sorted(texts))

    edges = []
    for kind, items in (("fn", cmp.false_negatives), ("fp", cmp.false_positives),
                        ("tp", cmp.true_positives)):
        _, color, dash = NLI_EDGE_STYLES[kind]
        for p in items:
            typ = LINK_TYPES.get(p.gold_type, {}).get("label", "") if p.gold_type else ""
            tip = f"O{p.i} → S{p.j}: P(Entailment) = {p.score:.3f}" + (f" · {typ}" if typ else "")
            edges.append([p.i, p.j, color, dash, tip])
    edges_js = (json.dumps(edges, ensure_ascii=False)
                .replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026"))
    legend = "".join(
        f'<span><svg><line x1="0" y1="5" x2="36" y2="5" stroke="{color}" stroke-width="3" '
        f'stroke-dasharray="{dash}"/></svg>{html.escape(label)}</span>'
        for label, color, dash in NLI_EDGE_STYLES.values()
    )

    page = f"""
<style>
  body {{ margin: 0; font-family: system-ui, -apple-system, sans-serif; font-size: 14px; }}
  #wrap {{ position: relative; display: grid; grid-template-columns: 1fr 120px 1fr; }}
  .col h4 {{ margin: 4px 0 10px; font-size: 15px; color: #444; }}
  .sent {{ background: #fff; color: #222; border: 1px solid #d0d4d9; border-radius: 6px;
           padding: 6px 10px; margin-bottom: 8px; line-height: 1.4; transition: opacity .15s; }}
  .sent.nomatch {{ border-style: dashed; color: #666; }}
  .sent.excluded {{ background: #f1f2f4; color: #999; border-style: dotted; }}
  .note {{ display: block; font-size: 12px; font-style: italic; color: #888; }}
  .id {{ font-weight: 700; color: #555; margin-right: 4px; }}
  #svg {{ position: absolute; inset: 0; width: 100%; height: 100%; pointer-events: none; overflow: visible; }}
  path {{ fill: none; stroke-width: 3; opacity: .8; pointer-events: visibleStroke; transition: opacity .15s; }}
  #wrap.hl .sent:not(.on) {{ opacity: .3; }}
  #wrap.hl path:not(.on) {{ opacity: .06; }}
  .legend {{ display: flex; flex-wrap: wrap; gap: 20px; margin: 0 0 10px; color: #555; font-size: 13px; }}
  .legend span {{ display: inline-flex; align-items: center; gap: 6px; }}
  .legend svg {{ position: static; width: 36px; height: 10px; }}
</style>
<div class="legend">{legend}</div>
<div id="wrap">
  <div class="col"><h4>Original</h4>{boxes("o", orig, cmp.no_match_orig)}</div>
  <div></div>
  <div class="col"><h4>Vereinfacht</h4>{boxes("s", simple, cmp.no_match_simple, cmp.excluded_simple)}</div>
  <svg id="svg"></svg>
</div>
<script>
const edges = {edges_js};
const wrap = document.getElementById("wrap");
const svg = document.getElementById("svg");
function draw() {{
  const w = wrap.getBoundingClientRect();
  svg.innerHTML = "";
  for (const [o, s, color, dash, tip] of edges) {{
    const a = document.getElementById("o" + o).getBoundingClientRect();
    const b = document.getElementById("s" + s).getBoundingClientRect();
    const x1 = a.right - w.left, y1 = a.top + a.height / 2 - w.top;
    const x2 = b.left - w.left, y2 = b.top + b.height / 2 - w.top;
    const mx = (x1 + x2) / 2;
    const p = document.createElementNS("http://www.w3.org/2000/svg", "path");
    p.setAttribute("d", `M${{x1}},${{y1}} C${{mx}},${{y1}} ${{mx}},${{y2}} ${{x2}},${{y2}}`);
    p.setAttribute("stroke", color);
    if (dash) p.setAttribute("stroke-dasharray", dash);
    const t = document.createElementNS("http://www.w3.org/2000/svg", "title");
    t.textContent = tip;
    p.appendChild(t);
    p.dataset.o = o; p.dataset.s = s;
    svg.appendChild(p);
  }}
}}
document.querySelectorAll(".sent").forEach(el => {{
  el.addEventListener("mouseenter", () => {{
    const side = el.id[0], k = el.id.slice(1);
    wrap.classList.add("hl");
    el.classList.add("on");
    svg.querySelectorAll("path").forEach(p => {{
      if (p.dataset[side] === k) {{
        p.classList.add("on");
        document.getElementById("o" + p.dataset.o).classList.add("on");
        document.getElementById("s" + p.dataset.s).classList.add("on");
      }}
    }});
  }});
  el.addEventListener("mouseleave", () => {{
    wrap.classList.remove("hl");
    document.querySelectorAll(".on").forEach(x => x.classList.remove("on"));
  }});
}});
window.addEventListener("resize", draw);
new ResizeObserver(draw).observe(wrap);
draw();
</script>
"""
    # Satztexte sind per html.escape maskiert; das HTML stammt nur aus diesem Modul.
    st.iframe(page, height="content")


def nli_pairs_table(pairs: list[nli_eval.ScoredPair], with_doc: bool) -> pd.DataFrame:
    rows = []
    for p in pairs:
        row = {"Dokument": p.doc} if with_doc else {}
        row.update({
            "Kante": f"O{p.i} → S{p.j}",
            "P(Entailment)": round(p.score, 3),
            "Art (Annotation)": LINK_TYPES.get(p.gold_type, {}).get("label", p.gold_type)
            if p.gold_type else "–",
            "Original": p.orig_text,
            "Vereinfacht": p.simple_text,
        })
        rows.append(row)
    return pd.DataFrame(rows)


def render_nli_counts(counts: nli_eval.Counts) -> None:
    cols = st.columns(6)
    cols[0].metric("Precision", _fmt_metric(counts.precision))
    cols[1].metric("Recall", _fmt_metric(counts.recall))
    cols[2].metric("F1", _fmt_metric(counts.f1))
    cols[3].metric("Beide", counts.tp, help="Annotation und Modell verbinden die Sätze")
    cols[4].metric("Nur Annotation", counts.fn, help="vom Modell übersehen")
    cols[5].metric("Nur Modell", counts.fp, help="vom Modell fälschlich verbunden")


def render_nli_errors(cmp_fn: list[nli_eval.ScoredPair], cmp_fp: list[nli_eval.ScoredPair],
                      with_doc: bool) -> None:
    fn = sorted(cmp_fn, key=lambda p: p.score)
    fp = sorted(cmp_fp, key=lambda p: -p.score)
    for title, items, note in (
        (f"Nur Annotation ({len(fn)})", fn, "niedrigster Wert zuerst"),
        (f"Nur Modell ({len(fp)})", fp, "höchster Wert zuerst"),
    ):
        st.markdown(f"**{title}** · {note}")
        if items:
            st.dataframe(nli_pairs_table(items, with_doc), hide_index=True, width="stretch")
        else:
            st.caption("keine")


def render_nli_document(sel: "Selection", viz_annotator: str, threshold: float,
                        direction: str, context: bool, without_explanations: bool,
                        model: str, variant: str = nli_models.TEXT_RAW) -> None:
    loaded, reason = nli_eval.load_document(viz_annotator, sel.corpus, sel.doc, only_done=False,
                                            model=model, variant=variant)
    if loaded is None:
        st.info(f"Kein Abgleich für dieses Dokument möglich: {reason}.")
        return
    if loaded.annotation.get("status") != "done":
        # Wer noch annotiert, soll die Vorschläge des Modells nicht vorher sehen.
        st.info(f"Die Annotation von `{viz_annotator}` ist noch nicht fertig. Der Abgleich zeigt, "
                "welche Verbindungen das Modell vorschlägt, und kann das Annotieren beeinflussen.")
        if not st.checkbox("Trotzdem anzeigen", key="nli_show_unfinished"):
            return
    try:
        cmp = nli_eval.compare_document(loaded, threshold, direction, context,
                                        without_explanations)
    except ValueError as e:
        st.error(str(e))
        return

    if without_explanations:
        n = len(cmp.excluded_simple)
        st.caption(f"Ohne Erläuterungen: {n} {'Satz' if n == 1 else 'Sätze'} der vereinfachten "
                   "Fassung nicht bewertet (grau)." if n else
                   "Ohne Erläuterungen: Dieses Dokument hat keine Erläuterungssätze.")
    render_nli_counts(cmp.counts)
    st.caption("Mit der Maus über einen Satz fahren hebt seine Verbindungen hervor; "
               "über einer Linie steht der Wert des Modells.")
    render_nli_svg(cmp)
    render_nli_errors(cmp.false_negatives, cmp.false_positives, with_doc=False)


def nli_curve_chart(curve: list[dict[str, Any]], threshold: float) -> Any:
    import altair as alt

    names = {"precision": "Precision", "recall": "Recall", "f1": "F1"}
    long = pd.DataFrame([
        {"Schwellenwert": r["threshold"], "Kennzahl": label, "Wert": r[key]}
        for r in curve for key, label in names.items() if r[key] is not None
    ])
    lines = alt.Chart(long).mark_line().encode(
        x=alt.X("Schwellenwert:Q", scale=alt.Scale(domain=[0, 1])),
        y=alt.Y("Wert:Q", scale=alt.Scale(domain=[0, 1])),
        color=alt.Color("Kennzahl:N", sort=list(names.values()),
                        scale=alt.Scale(range=["#2a78d6", "#e8743b", "#19a979"])),
        strokeDash=alt.StrokeDash("Kennzahl:N", sort=list(names.values()),
                                  scale=alt.Scale(range=[[1, 0], [6, 3], [2, 2]])),
        tooltip=["Schwellenwert:Q", "Kennzahl:N", alt.Tooltip("Wert:Q", format=".2f")],
    )
    rule = alt.Chart(pd.DataFrame({"Schwellenwert": [threshold]})).mark_rule(
        color="#888", strokeDash=[4, 4]).encode(x="Schwellenwert:Q")
    return (lines + rule).properties(height=300)


def set_nli_threshold(value: float) -> None:
    st.session_state["nli_threshold"] = value


def render_nli_corpus(sel: "Selection", viz_annotator: str, threshold: float,
                      direction: str, context: bool, without_explanations: bool,
                      model: str, variant: str = nli_models.TEXT_RAW) -> None:
    only_done = st.checkbox("Nur fertige Dokumente", value=True, key="nli_only_done")
    loaded = nli_eval.load_corpus(viz_annotator, sel.corpus, only_done=only_done, model=model,
                                  variant=variant)
    if loaded.skipped:
        with st.expander(f"{len(loaded.skipped)} Dokument(e) nicht ausgewertet"):
            st.dataframe(pd.DataFrame(
                {"Dokument": list(loaded.skipped), "Grund": list(loaded.skipped.values())}),
                hide_index=True, width="stretch")
    if not loaded.docs:
        st.info("Keine Dokumente, die sich auswerten lassen. NLI-Ergebnisse erzeugt "
                "`poetry run python data_preparation/features/run_nli_alignment.py "
                f"--corpus {sel.corpus} --model {model}`.")
        return
    try:
        cmp = nli_eval.compare_corpus(loaded, threshold, direction, context,
                                      without_explanations)
    except ValueError as e:
        st.error(str(e))
        return

    st.caption(f"{len(cmp.docs)} Dokument(e) von `{viz_annotator}` · "
               f"{nli_models.model_label(model)} · "
               f"{nli_eval.DIRECTIONS[direction]} · Kontext {'an' if context else 'aus'} · "
               + (f"ohne Erläuterungen ({cmp.n_excluded_simple} Sätze ausgeblendet) · "
                  if without_explanations else "")
               + f"Schwellenwert {threshold:.2f}")
    render_nli_counts(cmp.counts)

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Recall nach Art der Verbindung**")
        st.dataframe(pd.DataFrame([
            {"Art": LINK_TYPES.get(t, {}).get("label", t), "gefunden": found,
             "in der Annotation": total,
             "Recall": _fmt_metric(found / total if total else None)}
            for t, (found, total) in cmp.recall_by_type().items()
        ]), hide_index=True, width="stretch")
    with c2:
        st.markdown("**Kein Gegenstück** (Sätze ohne Verbindung)")
        rows = []
        for side, label in (("orig", "Original"), ("simple", "Vereinfacht")):
            n = cmp.no_match_counts(side)
            rows.append({"Seite": label, "beide": n.tp, "nur Annotation": n.fn,
                         "nur Modell": n.fp})
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        st.caption("„nur Annotation“: als *kein Gegenstück* markiert, Modell verbindet trotzdem. "
                   "„nur Modell“: Modell findet nichts, Annotation hat eine Verbindung.")

    st.markdown("**Precision, Recall und F1 je Schwellenwert**")
    curve = nli_eval.threshold_curve(cmp.pairs)
    best = nli_eval.best_threshold(curve)
    st.altair_chart(nli_curve_chart(curve, threshold), width="stretch")
    if best:
        b1, b2 = st.columns([3, 1])
        b1.caption(f"Bester F1 {best['f1']:.2f} bei Schwellenwert {best['threshold']:.2f} "
                   f"(Precision {_fmt_metric(best['precision'])}, "
                   f"Recall {_fmt_metric(best['recall'])}). Bei wenigen Dokumenten nur ein "
                   "Anhaltspunkt: Der Wert passt vor allem zu genau diesen Texten.")
        b2.button("Übernehmen", key="nli_use_best", on_click=set_nli_threshold,
                  args=(best["threshold"],), disabled=best["threshold"] == threshold)

    st.markdown("**Dokumente** · niedrigster F1 zuerst")
    doc_rows = []
    for d in cmp.docs:
        c = d.counts
        doc_rows.append({"Dokument": d.doc, "F1": c.f1, "Precision": c.precision,
                         "Recall": c.recall, "beide": c.tp, "nur Annotation": c.fn,
                         "nur Modell": c.fp})
    docs_df = pd.DataFrame(doc_rows).sort_values("F1", na_position="first")
    st.dataframe(docs_df, hide_index=True, width="stretch",
                 column_config={k: st.column_config.NumberColumn(format="%.2f")
                                for k in ("F1", "Precision", "Recall")})

    with st.expander("Alle Abweichungen im Korpus"):
        render_nli_errors(cmp.false_negatives, cmp.false_positives, with_doc=True)


def render_nli_model_comparison(sel: "Selection", viz_annotator: str, threshold: float,
                                direction: str, context: bool,
                                without_explanations: bool,
                                variant: str = nli_models.TEXT_RAW) -> None:
    import altair as alt

    rows, common = nli_eval.compare_models(viz_annotator, sel.corpus, threshold=threshold,
                                           direction=direction, context=context,
                                           without_explanations=without_explanations,
                                           variant=variant)
    if len(rows) < 2:
        st.info("Für einen Vergleich braucht es Ergebnisse von mindestens zwei Modellen: "
                "`poetry run python data_preparation/features/run_nli_alignment.py "
                f"--corpus {sel.corpus} --model all`.")
        return
    settings = [nli_eval.DIRECTIONS[direction], f"Kontext {'an' if context else 'aus'}"]
    if without_explanations:
        settings.append("ohne Erläuterungen")
    st.caption(f"{len(common)} Dokument(e) von `{viz_annotator}`, die für alle Modelle "
               f"ausgewertet werden können · {' · '.join(settings)} · "
               f"Schwellenwert {threshold:.2f}")
    errors = [r for r in rows if "error" in r]
    ok = [r for r in rows if "error" not in r]
    st.dataframe(pd.DataFrame([{
        "Modell": r["label"],
        "Hinweis": nli_models.MODELS[r["model"]].note if r["model"] in nli_models.MODELS else "",
        "Precision": r["precision"], "Recall": r["recall"], "F1": r["f1"],
        "bester F1": r["best_f1"], "bei Schwellenwert": r["best_threshold"],
        "AP": r["average_precision"], "Ø Wert Gold": r["mean_gold"],
        "Ø Wert Rest": r["mean_other"],
    } for r in ok]), hide_index=True, width="stretch",
        column_config={k: st.column_config.NumberColumn(format="%.2f")
                       for k in ("Precision", "Recall", "F1", "bester F1",
                                 "bei Schwellenwert", "AP", "Ø Wert Gold", "Ø Wert Rest")})
    st.caption("Precision/Recall/F1 beim eingestellten Schwellenwert. **Bester F1**: beim "
               "jeweils besten Schwellenwert des Modells. **AP** (Average Precision): Wie gut "
               "trennt das Modell Gold-Kanten vom Rest, unabhängig vom Schwellenwert "
               "(1 = perfekt). **Ø Wert**: mittleres P(Entailment) der annotierten Paare "
               "und aller übrigen Paare.")
    for r in errors:
        st.warning(f"{r['label']}: {r['error']}")

    long = pd.DataFrame([
        {"Modell": r["label"], "Schwellenwert": t, "F1": f1}
        for r in ok for t, f1 in r["curve"] if f1 is not None
    ])
    lines = alt.Chart(long).mark_line().encode(
        x=alt.X("Schwellenwert:Q", scale=alt.Scale(domain=[0, 1])),
        y=alt.Y("F1:Q", scale=alt.Scale(domain=[0, 1])),
        color=alt.Color("Modell:N", sort=[r["label"] for r in ok]),
        tooltip=["Modell:N", "Schwellenwert:Q", alt.Tooltip("F1:Q", format=".2f")],
    )
    rule = alt.Chart(pd.DataFrame({"Schwellenwert": [threshold]})).mark_rule(
        color="#888", strokeDash=[4, 4]).encode(x="Schwellenwert:Q")
    st.markdown("**F1 je Schwellenwert**")
    st.altair_chart((lines + rule).properties(height=320), width="stretch")


ERR_ALL = "alle"
ERR_NO_CATEGORY = "–"  # Anzeige für "keine Kategorie" im Editor (leere Zellen zeigen sonst "None")
ERR_UNCATEGORIZED = "noch nicht eingeordnet"
ERR_SORTS = {
    "Fehler bei den meisten Modellen zuerst": lambda p: (-p.n_wrong, p.doc, p.i, p.j),
    "Dokument und Satznummer": lambda p: (p.doc, p.i, p.j),
}
ERR_VIEWS = ["Überblick", "Fehler je Modell", "Alle Fehlerpaare"]
ERR_TABLE_CSS = """
<style>
.err-table { border-collapse: collapse; width: 100%; font-size: 0.9rem; }
.err-table th { text-align: left; font-weight: 600; padding: 6px 8px; position: sticky; top: 0;
  border-bottom: 2px solid rgba(128,128,128,0.4); background: inherit; }
.err-table td { vertical-align: top; padding: 6px 8px; border-bottom: 1px solid rgba(128,128,128,0.2); }
.err-table td.s { min-width: 220px; line-height: 1.35; }
.err-table td.n { text-align: right; white-space: nowrap; font-variant-numeric: tabular-nums; }
.err-table td.k { white-space: nowrap; color: rgba(128,128,128,1); }
.err-table td.c { font-size: 0.85rem; }
.err-table td.m { white-space: nowrap; font-variant-numeric: tabular-nums; }
</style>
"""


def _err_cell(p: nli_eval.PairErrors, m: str) -> str:
    return f"{'✗' if p.wrong[m] else '✓'} {p.scores[m]:.2f}"


def _gold_label(p: nli_eval.PairErrors) -> str:
    return LINK_TYPES.get(p.gold_type, {}).get("label", p.gold_type) if p.gold_type else "–"


def _err_rows(pairs: list[nli_eval.PairErrors], models: list[str],
              entries: dict[str, dict[str, Any]]) -> pd.DataFrame:
    rows = []
    for p in pairs:
        entry = entries.get(p.key, {})
        row = {
            "key": p.key, "Dokument": p.doc, "Kante": f"O{p.i} → S{p.j}",
            "Fehlerart": nli_eval.ERROR_KINDS[p.kind], "Annotation": _gold_label(p),
            "Fehler bei": f"{sum(p.wrong[m] for m in models)}/{len(models)}",
            "Original": p.orig_text, "Vereinfacht": p.simple_text,
        }
        row.update({nli_models.model_label(m): _err_cell(p, m) for m in models})
        row.update({"Kategorie": entry.get("category") or ERR_NO_CATEGORY,
                    "Notiz": entry.get("note", "")})
        rows.append(row)
    return pd.DataFrame(rows, columns=None if rows else [
        "key", "Dokument", "Kante", "Fehlerart", "Annotation", "Fehler bei", "Original",
        "Vereinfacht", *[nli_models.model_label(m) for m in models], "Kategorie", "Notiz"])


def _model_err_rows(pairs: list[nli_eval.PairErrors], model: str, models: list[str],
                    entries: dict[str, dict[str, Any]]) -> pd.DataFrame:
    """Fehler eines Modells: eine Zeile je Satzpaar, Sätze vorne."""
    others = [m for m in models if m != model]
    rows = []
    for p in pairs:
        entry = entries.get(p.key, {})
        also = [nli_models.model_label(m) for m in others if p.wrong[m]]
        rows.append({
            "key": p.key, "Dokument": p.doc, "Kante": f"O{p.i} → S{p.j}",
            "Original": p.orig_text, "Vereinfacht": p.simple_text,
            "P(Entailment)": p.scores[model], "Annotation": _gold_label(p),
            "andere auch falsch": f"{len(also)}/{len(others)}",
            "Kategorie": entry.get("category") or ERR_NO_CATEGORY,
            "Notiz": entry.get("note", ""),
        })
    return pd.DataFrame(rows, columns=None if rows else [
        "key", "Dokument", "Kante", "Original", "Vereinfacht", "P(Entailment)", "Annotation",
        "andere auch falsch", "Kategorie", "Notiz"])


def _err_read_table(df: pd.DataFrame, columns: list[str],
                    nowrap: tuple[str, ...] = ()) -> None:
    """Fehlertabelle als HTML mit umgebrochenen Sätzen (im Tabellen-Widget würden sie abgeschnitten)."""
    sentence, number, small = {"Original", "Vereinfacht"}, {"P(Entailment)"}, {"Dokument", "Kante"}

    def cell(col: str, value: Any) -> str:
        if col in number:
            return f'<td class="n">{value:.2f}</td>'
        text = html.escape("" if value is None else str(value))
        if col in ("Kategorie",) and text == ERR_NO_CATEGORY:
            text = ""
        cls = ("s" if col in sentence else "k" if col in small
               else "m" if col in nowrap else "c")
        return f'<td class="{cls}">{text}</td>'
    head = "".join(f"<th>{html.escape(c)}</th>" for c in columns)
    body = "".join("<tr>" + "".join(cell(c, row[c]) for c in columns) + "</tr>"
                   for row in df.to_dict("records"))
    st.html(f'{ERR_TABLE_CSS}<div style="overflow-x:auto"><table class="err-table">'
            f"<thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>")


def _category_column() -> Any:
    return st.column_config.SelectboxColumn(
        "Kategorie", options=[ERR_NO_CATEGORY, *error_categories.CATEGORIES],
        width="medium", required=True,
        help="Eigene Einordnung des Fehlers; wird sofort gespeichert. "
             f"„{ERR_NO_CATEGORY}“ = Einordnung entfernen.")


def _err_editor(df: pd.DataFrame, pairs: list[nli_eval.PairErrors],
                analysis: nli_eval.ErrorAnalysis, ctx: dict[str, Any], key: str,
                column_order: list[str], column_config: dict[str, Any]) -> None:
    """Fehlertabelle anzeigen; Kategorie und Notiz sind editierbar und werden sofort gespeichert."""
    can_edit = ctx["can_edit"]
    version = st.session_state.setdefault("nli_err_version", 0)
    edited = st.data_editor(
        df, key=f"{key}|{version}|{ctx['settings']}", hide_index=True, width="stretch",
        column_order=column_order,
        disabled=[c for c in df.columns if c not in ("Kategorie", "Notiz")] if can_edit
        else list(df.columns),
        column_config={
            "Kategorie": _category_column(),
            "Notiz": st.column_config.TextColumn("Notiz", width="medium"),
            "Original": st.column_config.TextColumn(width="large"),
            "Vereinfacht": st.column_config.TextColumn(width="large"),
            "Dokument": st.column_config.TextColumn(width="small"),
            "Kante": st.column_config.TextColumn(width="small"),
            **column_config,
        },
    )
    if not can_edit or not len(edited):
        return
    entries, entries_all = ctx["entries"], ctx["entries_all"]
    by_key = {p.key: p for p in pairs}
    changes = {}
    for row in edited.to_dict("records"):
        old = entries.get(row["key"], {})
        cat = row["Kategorie"]
        cat = cat if isinstance(cat, str) and cat not in ("", ERR_NO_CATEGORY) else None
        note = row["Notiz"] if isinstance(row["Notiz"], str) else ""
        if cat != old.get("category") or note.strip() != old.get("note", ""):
            p = by_key[row["key"]]
            changes[row["key"]] = (cat, note, *analysis.spans(p.doc, p.i, p.j))
    if changes:
        error_categories.save_entries(
            ctx["annotator"], ctx["corpus"], error_categories.apply_changes(entries_all, changes))
        st.session_state["nli_err_version"] = version + 1
        st.rerun()


def _err_detail_picker(pairs: list[nli_eval.PairErrors], analysis: nli_eval.ErrorAnalysis,
                       models: list[str], key: str) -> None:
    if not pairs:
        return
    by_key = {p.key: p for p in pairs}

    def describe(k: str) -> str:
        p = by_key[k]
        return (f"{p.doc} · O{p.i} → S{p.j} · {nli_eval.ERROR_KINDS[p.kind]} · "
                f"{p.simple_text[:60]}")
    with st.expander("Paar im Detail (Kontext und alle Modellwerte)"):
        pick = st.selectbox("Paar", list(by_key), key=key, format_func=describe)
        render_nli_error_detail(analysis, by_key[pick], models)


def _err_csv_button(df: pd.DataFrame, file_name: str, key: str) -> None:
    if len(df):
        st.download_button("Als CSV herunterladen",
                           df.drop(columns=["key"]).to_csv(index=False).encode("utf-8"),
                           file_name=file_name, mime="text/csv", key=key)


def render_nli_error_detail(analysis: nli_eval.ErrorAnalysis, p: nli_eval.PairErrors,
                            models: list[str]) -> None:
    nli = analysis.nli_of(p.doc)
    orig, simple = nli["orig_sentences"], nli["simple_sentences"]
    ann = analysis.annotation_of(p.doc)
    kind = nli_eval.ERROR_KINDS[p.kind]
    st.markdown(f"**{p.doc} · O{p.i} → S{p.j}** · {kind}")
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Original**")
        st.markdown(f"O{p.i}: {html.escape(orig[p.i])}")
        linked = [f"S{j}" for i, j, _ in ann["alignment"] if i == p.i]
        st.caption(f"In der Annotation verbunden mit: {', '.join(linked) or 'nichts'}"
                   + (" (als kein Gegenstück markiert)" if p.i in ann["no_match"]["orig"] else ""))
    with c2:
        st.markdown("**Leichte Sprache** (mit Satz davor und danach)")
        for k in (p.j - 1, p.j, p.j + 1):
            if 0 <= k < len(simple):
                text = html.escape(simple[k])
                st.markdown(f"**S{k}: {text}**" if k == p.j else f":gray[S{k}: {text}]")
        linked = [f"O{i}" for i, j, _ in ann["alignment"] if j == p.j]
        st.caption(f"S{p.j} ist in der Annotation verbunden mit: {', '.join(linked) or 'nichts'}")
    probs = analysis.probabilities(p.doc, p.i, p.j)
    rows = []
    for m in models:
        row = {"Modell": nli_models.model_label(m),
               "Ergebnis": "✗ falsch" if p.wrong[m] else "✓ richtig",
               "gewerteter Wert": p.scores[m], "Schwellenwert": analysis.thresholds[m]}
        for check, v in probs[m].items():
            row[check] = f"{v[0]:.2f} / {v[1]:.2f} / {v[2]:.2f}"
        rows.append(row)
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch",
                 column_config={k: st.column_config.NumberColumn(format="%.2f")
                                for k in ("gewerteter Wert", "Schwellenwert")})
    st.caption("**Gewerteter Wert**: P(Entailment), so wie er mit den Einstellungen oben "
               "(Richtung, Kontext) zählt. Die Spalten rechts zeigen jede Prüfung einzeln als "
               "Entailment / Neutral / Widerspruch. Bei bge-m3 (nur 2 Klassen) steht "
               "„kein Entailment“ unter Neutral.")


def _err_category_counts(pairs: list[nli_eval.PairErrors],
                         entries: dict[str, dict[str, Any]]) -> pd.DataFrame:
    counts: dict[tuple[str, str], int] = {}
    for p in pairs:
        cat = (entries.get(p.key) or {}).get("category") or ERR_UNCATEGORIZED
        counts[(cat, p.kind)] = counts.get((cat, p.kind), 0) + 1
    cats = [c for c in [*error_categories.CATEGORIES, ERR_UNCATEGORIZED]
            if any(k[0] == c for k in counts)]
    cats += sorted({k[0] for k in counts} - set(cats))  # unbekannte Kategorien
    return pd.DataFrame([{
        "Kategorie": c,
        "übersehen": counts.get((c, nli_eval.MISSED), 0),
        "fälschlich verbunden": counts.get((c, nli_eval.FALSE_LINK), 0),
        "gesamt": counts.get((c, nli_eval.MISSED), 0) + counts.get((c, nli_eval.FALSE_LINK), 0),
    } for c in cats])


def _render_err_overview(analysis: nli_eval.ErrorAnalysis, ctx: dict[str, Any]) -> None:
    st.markdown("**Fehler je Modell**")
    st.dataframe(pd.DataFrame([{
        "Modell": r["label"], "Schwellenwert": r["threshold"],
        "übersehen": r[nli_eval.MISSED], "fälschlich verbunden": r[nli_eval.FALSE_LINK],
        "Fehler gesamt": r[nli_eval.MISSED] + r[nli_eval.FALSE_LINK],
        "nur bei diesem Modell": r["only_this"],
    } for r in analysis.summary()]), hide_index=True, width="stretch",
        column_config={"Schwellenwert": st.column_config.NumberColumn(format="%.2f")})
    in_all = analysis.wrong_in_all()
    n_missed = sum(p.kind == nli_eval.MISSED for p in in_all)
    st.caption(f"{len(analysis.docs)} Dokument(e), {len(analysis.pairs)} Satzpaare mit "
               f"mindestens einem Fehler. Bei **allen {len(analysis.models)} Modellen** falsch: "
               f"{len(in_all)} Paare ({n_missed} übersehen, {len(in_all) - n_missed} "
               "fälschlich verbunden).")
    st.markdown("**Eigene Einordnung** (alle Satzpaare mit mindestens einem Fehler)")
    st.dataframe(_err_category_counts(analysis.pairs, ctx["entries"]), hide_index=True,
                 width="stretch")
    with st.expander("Was bedeuten die Kategorien?"):
        st.dataframe(pd.DataFrame([{"Kategorie": k, "Beschreibung": v}
                                   for k, v in error_categories.CATEGORIES.items()]),
                     hide_index=True, width="stretch")


def _render_err_by_model(analysis: nli_eval.ErrorAnalysis, ctx: dict[str, Any],
                         corpus: str) -> None:
    labels = {m: nli_models.model_label(m) for m in analysis.models}
    if st.session_state.get("nli_err_one_model") not in analysis.models:
        st.session_state["nli_err_one_model"] = analysis.models[0]
    model = st.selectbox("Modell", analysis.models, format_func=labels.get,
                         key="nli_err_one_model")
    mine = [p for p in analysis.pairs if p.wrong[model]]

    c1, c2 = st.columns([2, 3])
    doc_filter = c1.selectbox("Dokument", [ERR_ALL, *analysis.docs], key="nli_err_one_doc")
    only_this = c2.toggle("Nur Fehler, die kein anderes Modell macht", key="nli_err_one_only",
                          disabled=len(analysis.models) < 2)
    editing = c2.toggle("Einordnen (Kategorie und Notiz bearbeiten)", key="nli_err_one_edit",
                        disabled=not ctx["can_edit"],
                        help="Zeigt die Fehler als bearbeitbare Tabelle. Dort werden lange "
                             "Sätze abgeschnitten; der ganze Satz erscheint beim Draufklicken.")
    if doc_filter != ERR_ALL:
        mine = [p for p in mine if p.doc == doc_filter]
    if only_this:
        mine = [p for p in mine if p.n_wrong == 1]
    mine.sort(key=lambda p: (p.doc, p.i, p.j))
    missed = [p for p in mine if p.kind == nli_eval.MISSED]
    false_links = [p for p in mine if p.kind == nli_eval.FALSE_LINK]

    st.caption(f"Schwellenwert für {labels[model]}: {analysis.thresholds[model]:.2f}. "
               "Übersehen = in der Annotation verbunden, P(Entailment) liegt darunter. "
               "Fälschlich verbunden = nicht verbunden, P(Entailment) erreicht ihn.")
    tab_missed, tab_false = st.tabs([f"Übersehen ({len(missed)})",
                                     f"Fälschlich verbunden ({len(false_links)})"])
    number = {"P(Entailment)": st.column_config.NumberColumn(format="%.2f", width="small")}
    for tab, pairs, kind in ((tab_missed, missed, nli_eval.MISSED),
                             (tab_false, false_links, nli_eval.FALSE_LINK)):
        with tab:
            if not pairs:
                st.info("Keine Fehler dieser Art.")
                continue
            df = _model_err_rows(pairs, model, analysis.models, ctx["entries"])
            order = ["Dokument", "Kante", "Original", "Vereinfacht", "P(Entailment)",
                     *(["Annotation"] if kind == nli_eval.MISSED else []),
                     "andere auch falsch", "Kategorie", "Notiz"]
            if editing:  # Kategorie und Notiz nach vorne, sonst liegen sie außerhalb des Bildes
                edit_order = ["Dokument", "Kante", "Kategorie", "Notiz",
                              *[c for c in order if c not in ("Dokument", "Kante", "Kategorie",
                                                               "Notiz")]]
                _err_editor(df, pairs, analysis, ctx,
                            key=f"nli_err_one|{model}|{kind}|{doc_filter}|{only_this}",
                            column_order=edit_order, column_config=number)
            else:
                _err_read_table(df, order, nowrap=("andere auch falsch",))
            _err_csv_button(df, f"nli_fehler_{corpus}_{model}_{kind}.csv",
                            key=f"nli_err_one_csv|{kind}")
            _err_detail_picker(pairs, analysis, analysis.models, key=f"nli_err_one_detail|{kind}")


def _render_err_all_pairs(analysis: nli_eval.ErrorAnalysis, ctx: dict[str, Any],
                          corpus: str) -> None:
    labels = {m: nli_models.model_label(m) for m in analysis.models}
    f1, f2, f3 = st.columns(3)
    kind = f1.selectbox("Fehlerart", [ERR_ALL, *nli_eval.ERROR_KINDS.values()],
                        key="nli_err_kind")
    doc_filter = f2.selectbox("Dokument", [ERR_ALL, *analysis.docs], key="nli_err_doc")
    cat_filter = f3.selectbox("Kategorie", [ERR_ALL, ERR_UNCATEGORIZED,
                                            *error_categories.CATEGORIES], key="nli_err_cat")
    with st.expander("Weitere Filter"):
        models = st.multiselect("Modelle", analysis.models, default=analysis.models,
                                format_func=labels.get, key="nli_err_models")
        g1, g2 = st.columns(2)
        min_wrong = (g1.slider("Falsch bei mindestens … Modellen", 1, len(models), 1,
                               key=f"nli_err_min_{len(models)}")
                     if len(models) > 1 else 1)
        sort = g2.selectbox("Sortierung", list(ERR_SORTS), key="nli_err_sort")
    if not models:
        st.info("Mindestens ein Modell auswählen.")
        return

    entries = ctx["entries"]
    shown = [p for p in analysis.pairs if sum(p.wrong[m] for m in models) >= min_wrong]
    if kind != ERR_ALL:
        shown = [p for p in shown if nli_eval.ERROR_KINDS[p.kind] == kind]
    if doc_filter != ERR_ALL:
        shown = [p for p in shown if p.doc == doc_filter]
    if cat_filter == ERR_UNCATEGORIZED:
        shown = [p for p in shown if not (entries.get(p.key) or {}).get("category")]
    elif cat_filter != ERR_ALL:
        shown = [p for p in shown if (entries.get(p.key) or {}).get("category") == cat_filter]
    shown = sorted(shown, key=ERR_SORTS[sort])

    h1, h2 = st.columns([3, 2])
    h1.markdown(f"**{len(shown)} {'Paar' if len(shown) == 1 else 'Paare'}** · ✗ = Modell "
                "liegt falsch, ✓ = richtig, Zahl = P(Entailment)")
    editing = h2.toggle("Einordnen (Kategorie und Notiz bearbeiten)", key="nli_err_all_edit",
                        disabled=not ctx["can_edit"],
                        help="Zeigt die Fehler als bearbeitbare Tabelle. Dort werden lange "
                             "Sätze abgeschnitten; der ganze Satz erscheint beim Draufklicken.")
    df = _err_rows(shown, models, entries)
    model_cols = [labels[m] for m in models]
    if editing:
        _err_editor(df, shown, analysis, ctx,
                    key=(f"nli_err_editor|{','.join(models)}|{kind}|{min_wrong}|{doc_filter}|"
                         f"{cat_filter}|{sort}"),
                    column_order=["Dokument", "Kante", "Kategorie", "Notiz", "Fehlerart",
                                  "Fehler bei", "Original", "Vereinfacht", "Annotation",
                                  *model_cols],
                    column_config={})
    elif len(df):
        _err_read_table(df, ["Dokument", "Kante", "Fehlerart", "Annotation", "Fehler bei",
                             "Original", "Vereinfacht", *model_cols, "Kategorie", "Notiz"],
                        nowrap=("Fehlerart", "Fehler bei", *model_cols))
    _err_csv_button(df, f"nli_fehler_{corpus}.csv", key="nli_err_csv")
    _err_detail_picker(shown, analysis, models, key="nli_err_detail")


def render_nli_error_analysis(sel: "Selection", viz_annotator: str, threshold: float,
                              direction: str, context: bool,
                              without_explanations: bool,
                              variant: str = nli_models.TEXT_RAW) -> None:
    c1, c2 = st.columns([3, 2])
    view = c1.segmented_control("Ansicht", ERR_VIEWS, default=ERR_VIEWS[0],
                                key="nli_err_view") or ERR_VIEWS[0]
    mode = c2.radio("Schwellenwert je Modell", ["einheitlich", "jeweils bester"],
                    horizontal=True, key="nli_err_threshold_mode",
                    help="einheitlich: der Schieberegler oben gilt für alle Modelle. "
                         "jeweils bester: jedes Modell bekommt den Schwellenwert mit dem "
                         "höchsten F1 auf genau diesen Texten (fairer für Modelle wie XLM-R, "
                         "die fast nur 0 oder 1 ausgeben, aber an diese Texte angepasst).")
    analysis = nli_eval.analyze_errors(
        viz_annotator, sel.corpus, threshold=threshold, per_model_best=mode == "jeweils bester",
        direction=direction, context=context, without_explanations=without_explanations,
        variant=variant)
    for m, reason in analysis.failed.items():
        st.warning(f"{nli_models.model_label(m)}: {reason}")
    if not analysis.models:
        st.info("Keine Modelle mit Ergebnissen für diesen Korpus.")
        return

    entries_all = error_categories.load_entries(viz_annotator, sel.corpus)
    entries = {}  # nur aktuelle Einträge (Satzgrenzen unverändert) zu angezeigten Paaren
    for p in analysis.pairs:
        e = entries_all.get(p.key)
        if e and error_categories.is_current(e, *analysis.spans(p.doc, p.i, p.j)):
            entries[p.key] = e
    can_edit = sel.annotator == viz_annotator
    ctx = {"entries": entries, "entries_all": entries_all, "can_edit": can_edit,
           "annotator": viz_annotator, "corpus": sel.corpus,
           "settings": (f"{mode}|{threshold}|{direction}|{context}|{without_explanations}|"
                        f"{variant}")}
    if view != ERR_VIEWS[0] and not can_edit:
        st.caption(f"Einordnen kann nur `{viz_annotator}` selbst (angemeldet ist "
                   f"`{sel.annotator}`).")

    if view == ERR_VIEWS[0]:
        _render_err_overview(analysis, ctx)
    elif view == ERR_VIEWS[1]:
        _render_err_by_model(analysis, ctx, sel.corpus)
    else:
        _render_err_all_pairs(analysis, ctx, sel.corpus)


def render_nli_evaluation(sel: "Selection", viz_annotator: str) -> None:
    st.caption("Vergleicht die Satzverbindungen der Annotation mit den Entailment-Werten des "
               "NLI-Modells. Ein Satzpaar gilt als vom Modell verbunden, wenn P(Entailment) "
               "mindestens den Schwellenwert erreicht.")
    models = nli_eval.available_models(sel.corpus) or [nli_models.DEFAULT_MODEL]
    if st.session_state.get("nli_model") not in models:
        st.session_state["nli_model"] = (nli_models.DEFAULT_MODEL
                                         if nli_models.DEFAULT_MODEL in models else models[0])
    model = st.selectbox(
        "Modell", models, format_func=lambda k: (
            f"{nli_models.model_label(k)} · {nli_models.MODELS[k].note}"
            if k in nli_models.MODELS else k),
        key="nli_model",
        help="Nur Modelle, für die schon Ergebnisse berechnet sind "
             "(run_nli_alignment.py --model …).",
    )
    c1, c2, c3 = st.columns([2, 1.6, 3])
    direction = c1.selectbox(
        "Richtung der Prüfung", list(nli_eval.DIRECTIONS),
        format_func=nli_eval.DIRECTIONS.get, key="nli_direction",
        help="Original → Leichte Sprache: Folgt der vereinfachte Satz aus dem Originalsatz?",
    )
    if "nli_threshold" not in st.session_state:
        st.session_state["nli_threshold"] = nli_eval.DEFAULT_THRESHOLD
    context = c2.toggle(
        "Kontext", value=False, key="nli_context",
        disabled=direction == "simple_to_orig",
        help="Gibt dem Modell zusätzlich den vorherigen Satz der Leichten Sprache mit "
             "(Prämisse = Vorsatz + Originalsatz), damit Sätze wie „Sie dauern bis zum "
             "Herbst.“ verständlich werden. Der höhere Wert von ohne/mit Kontext zählt. "
             "Deckt der Vorsatz die Hypothese schon allein ab, wird der Kontext nicht "
             "verwendet. Wirkt nur in Richtung Original → Leichte Sprache.",
    ) and direction != "simple_to_orig"
    without_explanations = c2.toggle(
        "Ohne Erläuterungen", value=False, key="nli_without_explanations",
        help="Sätze der vereinfachten Fassung, die in der Annotation eine Erläuterung sind, "
             "werden mit allen ihren Satzpaaren nicht bewertet. Erläuterungen erklären meist "
             "einen Begriff mit Allgemeinwissen, das nicht aus dem Original folgt.",
    )
    has_normalized = bool(nli_eval.available_models(sel.corpus, nli_models.TEXT_LS_NORMALIZED))
    ls_normalized = c2.toggle(
        "LS normalisiert", value=False, key="nli_ls_normalized", disabled=not has_normalized,
        help="Ergebnisse, bei denen das Modell die Leichte Sprache ohne Mediopunkte und "
             "Bindestriche bekommen hat (Fahr·rad → Fahrrad). Der Originaltext bleibt gleich."
             + ("" if has_normalized else " Noch nicht berechnet: run_nli_alignment.py "
                "--model all --normalize-simple"),
    ) and has_normalized
    variant = nli_models.TEXT_LS_NORMALIZED if ls_normalized else nli_models.TEXT_RAW
    threshold = c3.slider("Schwellenwert", 0.0, 1.0, step=0.01, key="nli_threshold")

    doc_section, corpus_section, models_section, errors_section = st.tabs(
        [f"Dokument {sel.doc}", f"Ganzes Korpus {sel.corpus}", "Modellvergleich",
         "Fehleranalyse"])
    with doc_section:
        render_nli_document(sel, viz_annotator, threshold, direction, context,
                            without_explanations, model, variant)
    with corpus_section:
        render_nli_corpus(sel, viz_annotator, threshold, direction, context,
                          without_explanations, model, variant)
    with models_section:
        render_nli_model_comparison(sel, viz_annotator, threshold, direction, context,
                                    without_explanations, variant)
    with errors_section:
        render_nli_error_analysis(sel, viz_annotator, threshold, direction, context,
                                  without_explanations, variant)


def render_evaluation(sel: "Selection") -> None:
    annotators = list_annotators()
    if sel.annotator not in annotators:
        annotators = sorted(annotators + [sel.annotator])
    viz_annotator = st.selectbox(
        "Annotationen von",
        annotators,
        index=annotators.index(sel.annotator),
        key="viz_annotator",
    )
    doc_tab, corpus_tab, nli_tab = st.tabs(
        ["Dieses Dokument", f"Ganzes Korpus {sel.corpus}", "NLI-Abgleich"])
    with doc_tab:
        render_document_evaluation(sel, viz_annotator)
    with corpus_tab:
        render_corpus_evaluation(sel, viz_annotator)
    with nli_tab:
        render_nli_evaluation(sel, viz_annotator)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def render_annotation_mode(sel: Selection) -> None:
    orig_sentences = cached_sentences(str(sel.orig_path.resolve()))
    simple_sentences = cached_sentences(str(sel.simple_path.resolve()))

    path = annotation_path(sel.annotator, sel.corpus, sel.doc)
    try:
        data = read_annotation(path)
    except InvalidAnnotation as e:
        st.error(
            f"Die Annotationsdatei ist ungültig und wird nicht angezeigt oder überschrieben:\n\n"
            f"`{path}`\n\n{e}"
        )
        st.stop()
    if data is None:
        data = new_annotation(
            sel.annotator, sel.corpus, sel.doc, sel.orig_path, sel.simple_path,
            orig_sentences, simple_sentences,
        )
    elif not attach_texts(data, orig_sentences, simple_sentences):
        try:
            validate_annotation(data)
        except InvalidAnnotation as e:
            st.error(
                "Die gespeicherte Annotation verweist auf Sätze, die es in der CAS nicht mehr gibt. "
                f"Die Datei wird nicht überschrieben.\n\n`{path}`\n\n{e}"
            )
            st.stop()
        st.warning(
            "Die Satzgrenzen in der CAS unterscheiden sich von denen in der gespeicherten Annotation "
            "(wurden die XMI-Dateien neu erzeugt?). Die Satz-IDs passen eventuell nicht mehr."
        )

    prefix = f"{sel.annotator}|{sel.corpus}|{sel.doc}"
    init_session_state(prefix, data)
    data = st.session_state[f"{prefix}|data"]

    status_slot = st.container()
    # Grafisch ist der erste (sichtbare) Reiter. Die Liste wird trotzdem zuerst ausgeführt,
    # weil sie die Änderungen speichert und die Statusleiste füllt.
    graph_tab, annotate_tab = st.tabs(["Annotieren (grafisch)", "Annotieren (Liste)"])
    with annotate_tab:
        render_annotation_tab(prefix, path, data, status_slot)
    with graph_tab:
        render_graph_tab(prefix, data)


def main() -> None:
    st.set_page_config(page_title="Satz-Alignierung", layout="wide")

    sel = render_sidebar()
    if sel is None:
        st.title("Satz-Alignierung")
        st.info("Links Kürzel, Korpus und Dokument wählen.")
        return

    if sel.mode == "auswertung":
        # Die Annotations-Widgets werden hier nicht gezeichnet und verlieren ihre Werte.
        # Beim Zurückwechseln wird das Dokument deshalb neu aus der Datei geladen.
        st.session_state["active_prefix"] = None
        st.title("Auswertung")
        st.caption(f"**{sel.corpus}** · `{sel.doc}`")
        render_evaluation(sel)
        return

    st.title("Satz-Alignierung")
    st.caption(f"**{sel.corpus}** · `{sel.doc}`")
    render_annotation_mode(sel)


if __name__ == "__main__":
    main()
