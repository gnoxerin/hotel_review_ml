"""
src/data/generator.py
=====================
Generazione di recensioni sintetiche campionando da un lessico strutturato (LEXICON).
"""
from __future__ import annotations

import random
import re
from typing import Literal

from src.data.lexicon import (
    ARTICOLI,
    AVVERBI,
    CLOSING_EMOTIVE_TAGS,
    FILLER_PHRASES,
    INTRO_NOISE,
    LEXICON,
    MIXED_SENTIMENT,
    TYPO_VARIANTS,
)

# ---------------------------------------------------------------------------
# Costanti
# ---------------------------------------------------------------------------

Sentiment = Literal["positive", "negative"]

_ALL_CATEGORIES: list[str] = list(LEXICON.keys())

# Connettori per coordinazione — separati per sentiment
_CONNECTORS_POS: list[str] = [
    "e", "e anche", "inoltre", "per di più", "e poi",
    "tra l'altro", "in più", "non solo, ma", "e soprattutto",
]
_CONNECTORS_NEG: list[str] = [
    "ma", "tuttavia", "però", "invece", "d'altra parte",
    "purtroppo", "eppure", "per di più", "come se non bastasse",
    "a peggiorare le cose", "e non è tutto",
]
_CONNECTORS_MIXED: list[str] = [
    "nonostante questo,", "detto ciò,", "ciononostante,",
    "eppure,", "al netto di tutto,", "però devo dire che",
    "ma — e qui casca l'asino —",
]

# Riferimenti temporali da inserire come modificatori
_TIME_REFS: list[str] = [
    "al mattino", "di sera", "durante la notte", "nel weekend",
    "nel primo pomeriggio", "a colazione", "all'arrivo",
    "durante il check-in", "al momento del check-out",
    "per tutta la durata del soggiorno", "già dal primo giorno",
    "sin dall'inizio", "verso mezzanotte", "nelle prime ore",
    "in ogni momento della giornata", "solo nel fine settimana",
]

# Incisi parentetici mid-sentence
_INCISI: list[str] = [
    "a mio avviso", "a dir poco", "francamente", "sinceramente",
    "obiettivamente", "lo dico senza polemica", "per essere onesti",
    "e non è un complimento", "e non è poco", "e si vede",
    "bisogna riconoscerlo", "va detto", "mi spiace dirlo",
    "e questo è gravissimo", "e non è accettabile",
]


class ReviewGenerator:
    """Genera recensioni alberghiere sintetiche campionando dal LEXICON."""

    def __init__(self, random_state: int = 42, p_typo: float = 0.04) -> None:
        self._rng = random.Random(random_state)
        self.p_typo = p_typo

        # --- Probabilità di attivazione per ogni layer di variazione ---
        self.p_article          = 0.30   # articolo indeterminativo prima dell'attributo
        self.p_second_clause    = 0.38   # review a due clausole
        self.p_third_clause     = 0.14   # review a tre clausole
        self.p_mixed_review     = 0.14   # review con sentiment misto (+/-)
        self.p_mix_aspects      = 0.32   # mischia due categorie diverse in multi-clausola
        self.p_alt_structure    = 0.28   # usa struttura sintattica alternativa
        self.p_filler           = 0.22   # inserisce filler colloquiale mid-sentence
        self.p_time_ref         = 0.16   # aggiunge riferimento temporale
        self.p_closing_tag      = 0.30   # appende CLOSING_EMOTIVE_TAG finale
        self.p_exclamation      = 0.18   # termina con "!" (positivo)
        self.p_ellipsis         = 0.10   # termina con "…" (negativo)
        self.p_question         = 0.08   # inserisce domanda retorica (negativo)
        self.p_caps_word        = 0.12   # una parola in MAIUSCOLO per enfasi

        # Somma di controllo: p_third + p_second + p_mixed non deve superare 1
        assert (self.p_third_clause + self.p_second_clause + self.p_mixed_review) <= 1.0

    # ------------------------------------------------------------------
    # API pubblica
    # ------------------------------------------------------------------

    def generate(self, category: str, sentiment: Sentiment) -> str:
        """Costruisce una recensione sintetica per la *category* e il *sentiment* dati."""
        r = self._rng.random()

        if r < self.p_third_clause:
            text = self._build_multiclause(category, sentiment, n_clauses=3)
        elif r < self.p_third_clause + self.p_second_clause:
            text = self._build_multiclause(category, sentiment, n_clauses=2)
        elif r < self.p_third_clause + self.p_second_clause + self.p_mixed_review:
            text = self._build_mixed_review(category)
        else:
            text = self._build_singleclause(category, sentiment)

        # Layer trasversali applicati sul testo finale
        if self._rng.random() < self.p_closing_tag:
            tag = self._rng.choice(CLOSING_EMOTIVE_TAGS)
            if tag:
                text = text.rstrip(".!?") + ". " + tag

        if self._rng.random() < self.p_typo:
            text = self._apply_typos(text)

        return self._normalise(text)

    def generate_batch(
        self,
        category: str,
        sentiment: Sentiment,
        n: int,
    ) -> list[str]:
        """Genera *n* recensioni per la stessa coppia category/sentiment."""
        return [self.generate(category, sentiment) for _ in range(n)]

    # ------------------------------------------------------------------
    # Costruttori di review
    # ------------------------------------------------------------------

    def _build_singleclause(self, category: str, sentiment: Sentiment) -> str:
        """Review semplice: clausola principale + conclusione opzionale."""
        slots = LEXICON[category][sentiment]
        main = self._build_main_clause(slots, sentiment, include_punct=True)
        conclusion = self._rng.choice(slots["conclusioni_incisive"])
        return self._assemble_intro_main_conclusion(main, conclusion)

    def _build_multiclause(
        self, category: str, sentiment: Sentiment, n_clauses: int
    ) -> str:
        """
        Review con 2 o 3 clausole.
        Le clausole possono provenire dalla stessa categoria o, con una certa
        probabilità, da categorie diverse (multi-aspetto).
        """
        clauses: list[str] = []
        used_cats: list[str] = [category]

        for i in range(n_clauses):
            if i > 0 and self._rng.random() < self.p_mix_aspects:
                other_cats = [c for c in _ALL_CATEGORIES if c != used_cats[-1]]
                cat = self._rng.choice(other_cats) if other_cats else category
                used_cats.append(cat)
            else:
                cat = category

            slots = LEXICON[cat][sentiment]

            # Alterna fra clausola completa e clausola abbreviata
            if self._rng.random() < 0.55:
                clause = self._build_main_clause(slots, sentiment, include_punct=False)
            else:
                subject = self._rng.choice(slots["soggetti"])
                verb    = self._rng.choice(slots["verbi"])
                attr    = self._choose_attribute_with_article(slots["attributi_complementi"])
                clause  = f"{subject} {verb} {attr}"

            clauses.append(clause)

        if n_clauses == 2:
            return self._combine_two_clauses(clauses, sentiment)
        return self._combine_three_clauses(clauses, sentiment)

    def _build_mixed_review(self, category: str) -> str:
        """
        Costruisce una recensione con sentiment misto (positivo + negativo),
        tipica delle recensioni a 3–4 stelle.

        Struttura: [intro] [parte positiva] [connettore di pivot] [parte negativa]
        o viceversa con probabilità 0.5.
        """
        slots_pos = LEXICON[category]["positive"]
        slots_neg = LEXICON[category]["negative"]

        # Clausola positiva
        subj_pos  = self._rng.choice(slots_pos["soggetti"])
        verb_pos  = self._rng.choice(slots_pos["verbi"])
        attr_pos  = self._choose_attribute_with_article(slots_pos["attributi_complementi"])

        # Clausola negativa
        subj_neg  = self._rng.choice(slots_neg["soggetti"])
        verb_neg  = self._rng.choice(slots_neg["verbi"])
        attr_neg  = self._choose_attribute_with_article(slots_neg["attributi_complementi"])

        # Connettori di "concessione"
        conc_pos  = self._rng.choice(MIXED_SENTIMENT["concessione_positiva"])
        conc_neg  = self._rng.choice(MIXED_SENTIMENT["concessione_negativa"])
        pivot     = self._rng.choice(MIXED_SENTIMENT["pivot"])

        intro = self._rng.choice(INTRO_NOISE)

        template_id = self._rng.randint(1, 5)

        if template_id == 1:
            # positivo, poi negativo con pivot
            text = (
                f"{intro}{subj_pos} {verb_pos} {attr_pos}. "
                f"{pivot}{conc_neg}{subj_neg.lower()} {verb_neg} {attr_neg}."
            )
        elif template_id == 2:
            # negativo, poi ammissione positiva
            text = (
                f"{intro}{subj_neg} {verb_neg} {attr_neg}. "
                f"{conc_pos}{subj_pos.lower()} {verb_pos} {attr_pos}."
            )
        elif template_id == 3:
            # "tutto bene tranne X"
            text = (
                f"{intro}nel complesso {subj_pos.lower()} {verb_pos}: {attr_pos}. "
                f"{conc_neg}{subj_neg.lower()} {verb_neg}."
            )
        elif template_id == 4:
            # "peccato che"
            text = (
                f"{intro}{subj_pos} {verb_pos} — {attr_pos}. "
                f"Peccato però che {subj_neg.lower()} {verb_neg} {attr_neg}."
            )
        else:
            # inversione con conc_pos in apertura
            text = (
                f"{intro}{conc_pos}{subj_pos.lower()} {verb_pos} {attr_pos}. "
                f"{conc_neg}{subj_neg.lower()} {verb_neg} {attr_neg}."
            )

        return text

    # ------------------------------------------------------------------
    # Costruzione della singola clausola
    # ------------------------------------------------------------------

    def _build_main_clause(
        self, slots: dict, sentiment: Sentiment, include_punct: bool
    ) -> str:
        """Clausola principale con variazione strutturale."""
        subject   = self._rng.choice(slots["soggetti"])
        verb      = self._rng.choice(slots["verbi"])
        attribute = self._choose_attribute_with_article(slots["attributi_complementi"])

        # Struttura alternativa (frasi nominali, retoriche, anacoluto, ecc.)
        if self._rng.random() < self.p_alt_structure:
            return self._apply_alt_structure(
                subject, verb, attribute, sentiment, include_punct
            )

        return self._format_clause(subject, verb, attribute, sentiment, include_punct)

    def _format_clause(
        self,
        subject: str,
        verb: str,
        attribute: str,
        sentiment: Sentiment,
        include_punct: bool,
    ) -> str:
        """Applica variazioni sintattiche standard a una clausola."""
        structure = self._rng.randint(1, 8)

        if structure == 1:
            # Base: soggetto + verbo + attributo
            base = f"{subject} {verb} {attribute}"

        elif structure == 2:
            # Avverbio intensificatore prima dell'attributo
            adv = self._rng.choice(AVVERBI)
            base = f"{subject} {verb} {adv} {attribute}"

        elif structure == 3:
            # Domanda retorica (negativo) o esclamazione (positivo)
            if sentiment == "negative" and self._rng.random() < self.p_question:
                return f"Ma come è possibile che {subject.lower()} {verb} {attribute}?"
            base = f"{subject} {verb} {attribute}"

        elif structure == 4:
            # Inciso parentetico
            inciso = self._rng.choice(_INCISI)
            base = f"{subject}, {inciso}, {verb} {attribute}"

        elif structure == 5:
            # Avverbio in apertura
            adv = self._rng.choice(AVVERBI)
            base = f"{adv.capitalize()}, {subject.lower()} {verb} {attribute}"

        elif structure == 6:
            # Riferimento temporale
            if self._rng.random() < self.p_time_ref:
                time_ref = self._rng.choice(_TIME_REFS)
                base = f"{subject} {verb} {attribute} {time_ref}"
            else:
                base = f"{subject} {verb} {attribute}"

        elif structure == 7:
            # Filler colloquiale mid-sentence
            if self._rng.random() < self.p_filler:
                filler = self._rng.choice(FILLER_PHRASES)
                base = f"{subject}{filler} {verb} {attribute}"
            else:
                base = f"{subject} {verb} {attribute}"

        else:  # structure == 8
            # Una parola in MAIUSCOLO per enfasi
            if self._rng.random() < self.p_caps_word:
                verb_caps = self._caps_one_word(verb)
                base = f"{subject} {verb_caps} {attribute}"
            else:
                base = f"{subject} {verb} {attribute}"

        if include_punct:
            base = self._choose_punctuation(base, sentiment)
        return base

    def _apply_alt_structure(
        self,
        subject: str,
        verb: str,
        attribute: str,
        sentiment: Sentiment,
        include_punct: bool,
    ) -> str:
        """
        Strutture sintattiche non-standard per aumentare la varietà:
        frasi nominali, costruzioni topicalizzate, stream-of-consciousness, ecc.
        """
        alt_id = self._rng.randint(1, 8)
        subj_l = subject.lower()
        attr_l = attribute.lower()

        if alt_id == 1:
            # Frase nominale (senza verbo)
            base = f"{subject}: {attribute}. Punto."
        elif alt_id == 2:
            # Domanda retorica + risposta secca
            base = f"E {subj_l}? {attribute.capitalize()}, ovviamente."
        elif alt_id == 3:
            # Stream of consciousness con pausa
            base = f"{subject}… ok, {verb}, ma {attribute}."
        elif alt_id == 4:
            # Costruzione topicalizzata / anacoluto
            base = f"{subject}, {verb} — e questo la dice lunga."
        elif alt_id == 5:
            # Passiva colloquiale / "ti ritrovi che"
            base = f"Ti ritrovi con {subj_l} che {verb}: {attribute}."
        elif alt_id == 6:
            # Esclamazione enfatica
            adv = self._rng.choice(AVVERBI)
            base = f"{subject} {adv.upper()} {verb}!"
        elif alt_id == 7:
            # Costruzione "quello che X è Y"
            base = f"Quello che {subj_l} fa è: {verb} {attribute}."
        else:
            # Con inciso e trattino em-dash
            inciso = self._rng.choice(_INCISI)
            base = f"{subject} — {inciso} — {verb} {attribute}"

        if include_punct and base[-1] not in {".", "!", "?"}:
            base = self._choose_punctuation(base, sentiment)
        return base

    # ------------------------------------------------------------------
    # Combinazione di clausole multiple
    # ------------------------------------------------------------------

    def _combine_two_clauses(self, clauses: list[str], sentiment: Sentiment) -> str:
        """Unisce due clausole con un connettore appropriato."""
        conn  = self._rng.choice(
            _CONNECTORS_POS if sentiment == "positive" else _CONNECTORS_NEG
        )
        order = self._rng.randint(1, 4)

        if order == 1:
            combined = f"{clauses[0]} {conn} {clauses[1]}"
        elif order == 2:
            combined = f"{conn.capitalize()} {clauses[0].lower()}, {clauses[1]}"
        elif order == 3:
            combined = f"{clauses[0]}; {clauses[1]}"
        else:
            # Con trattino em-dash
            combined = f"{clauses[0]} — {clauses[1]}"

        intro = self._rng.choice(INTRO_NOISE)
        return self._normalise(intro + combined)

    def _combine_three_clauses(self, clauses: list[str], sentiment: Sentiment) -> str:
        """Unisce tre clausole: prime due con connettore, terza con connettore diverso."""
        pool  = _CONNECTORS_POS if sentiment == "positive" else _CONNECTORS_NEG
        conn1 = self._rng.choice(pool)
        conn2 = self._rng.choice([c for c in pool if c != conn1] or pool)

        order = self._rng.randint(1, 4)
        if order == 1:
            combined = f"{clauses[0]} {conn1} {clauses[1]} {conn2} {clauses[2]}"
        elif order == 2:
            combined = f"{conn1.capitalize()} {clauses[0].lower()}, {clauses[1]} {conn2} {clauses[2]}"
        elif order == 3:
            combined = f"{clauses[0]}; {clauses[1]}; {conn2} {clauses[2]}"
        else:
            # Lista quasi-enumerativa
            combined = f"{clauses[0]}, {clauses[1]}, e per finire {clauses[2]}"

        intro = self._rng.choice(INTRO_NOISE)
        return self._normalise(intro + combined)

    # ------------------------------------------------------------------
    # Assemblaggio finale (single-clause)
    # ------------------------------------------------------------------

    def _assemble_intro_main_conclusion(self, main: str, conclusion: str) -> str:
        """Combina intro, clausola principale e conclusione con ordine variabile."""
        intro = self._rng.choice(INTRO_NOISE)
        r     = self._rng.random()

        if r < 0.30:
            # Conclusione prima
            full = f"{intro}{conclusion} {main}"
        elif r < 0.62:
            # Standard: main → conclusione
            full = f"{intro}{main} {conclusion}"
        elif r < 0.80:
            # Conclusione come inciso parentetico
            full = f"{intro}{main} ({conclusion})"
        else:
            # Conclusione separata da em-dash
            full = f"{intro}{main} — {conclusion}"

        return self._normalise(full)

    # ------------------------------------------------------------------
    # Helpers lessicali
    # ------------------------------------------------------------------

    def _choose_attribute_with_article(self, attribute_list: list[str]) -> str:
        """Prepende opzionalmente un articolo indeterminativo all'attributo."""
        attribute = self._rng.choice(attribute_list)
        _no_article_starts = (
            "un", "una", "di", "che", "con", "al", "dal",
            "in", "per", "da", "né", "non", "mai", "zero",
            "top", "senza", "al di",
        )
        if self._rng.random() < self.p_article and not any(
            attribute.lower().startswith(a) for a in _no_article_starts
        ):
            article   = self._rng.choice(ARTICOLI)
            attribute = f"{article} {attribute}"
        return attribute

    def _choose_punctuation(self, text: str, sentiment: Sentiment) -> str:
        """Aggiunge la punteggiatura finale in modo coerente con il sentiment."""
        if text[-1] in {".", "!", "?", "…"}:
            return text

        r = self._rng.random()
        if sentiment == "positive":
            if r < self.p_exclamation:
                return text + "!"
            return text + "."
        else:  # negative
            if r < self.p_ellipsis:
                return text + "…"
            if r < self.p_ellipsis + self.p_question:
                return f"Ma com'è possibile? {text}."
            return text + "."

    @staticmethod
    def _caps_one_word(verb: str) -> str:
        """Mette in maiuscolo una parola casuale del verbo per effetto enfatico."""
        words = verb.split()
        if not words:
            return verb
        idx         = random.randint(0, len(words) - 1)
        words[idx]  = words[idx].upper()
        return " ".join(words)

    def _apply_typos(self, text: str) -> str:
        """
        Sostituisce alcune parole comuni con varianti typo tipici da mobile.
        Applicato con probabilità p_typo (già verificata dal chiamante).
        """
        for correct, typo in TYPO_VARIANTS.items():
            # Sostituisce al massimo una occorrenza per parola per naturalezza
            pattern = re.compile(rf"\b{re.escape(correct)}\b", re.IGNORECASE)
            if pattern.search(text) and self._rng.random() < 0.5:
                text = pattern.sub(typo, text, count=1)
        return text

    # ------------------------------------------------------------------
    # Normalizzazione finale
    # ------------------------------------------------------------------

    @staticmethod
    def _normalise(text: str) -> str:
        """
        Pulisce gli spazi, capitalizza la prima lettera e assicura che
        la stringa termini con punteggiatura.
        """
        # Spazi multipli → singolo
        text = re.sub(r"\s+", " ", text).strip()

        # Prima lettera maiuscola
        if text and text[0].islower():
            text = text[0].upper() + text[1:]

        # Rimuove punteggiatura doppia accidentale
        text = re.sub(r"([.!?…])\s*([.!?…])", r"\1", text)

        # Spazio prima di punteggiatura alta → rimosso
        text = re.sub(r"\s+([.!?,;:])", r"\1", text)

        # Assicura chiusura con punteggiatura
        if text and text[-1] not in {".", "!", "?", "…"}:
            text += "."

        return text