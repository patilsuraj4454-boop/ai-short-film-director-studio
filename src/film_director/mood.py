"""TF-IDF mood classifier trained on bundled example loglines.

This is a small, honest machine-learning model implemented with the
standard library only:

1. Tokenise every bundled example (English + Roman-script Marathi).
2. Build an inverse-document-frequency table over the corpus.
3. Represent each mood as the average TF-IDF vector (centroid) of its
   examples.
4. Classify a new story by cosine similarity against every centroid.

It is deliberately not a large language model: it only decides the
emotional register (joyful / romantic / melancholic / suspense /
heroic / nostalgic), which then drives lighting, music and camera
choices in the planner.  Swap this module for an embedding model
later and the rest of the pipeline does not change.
"""
from __future__ import annotations

import math
import re
from collections import Counter, defaultdict

# Bundled training examples: short loglines a filmmaker might write.
# Marathi examples are Roman-script, matching how many creators type.
TRAINING_EXAMPLES: dict[str, list[str]] = {
    "joyful": [
        "children laugh and dance in the monsoon rain festival",
        "a small shopkeeper celebrates his first big sale with sweets and music",
        "friends reunite for a wedding full of colour dancing and laughter",
        "mule pausat khelat hasat ahet ani gaav anandane bharla ahe",
        "a grandmother wins the village cooking contest and everyone cheers",
        "sunshine cricket match victory celebration with friends smiling",
    ],
    "romantic": [
        "two strangers meet at a railway station and fall in love over chai",
        "he writes letters to her every day waiting for her reply",
        "a couple watches the sunset holding hands by the lake",
        "ti tyachyakade baghun hasli ani tyach man tichyat adakla",
        "old lovers meet again after years and remember their first kiss",
        "she leaves a flower on his bicycle every morning secretly",
    ],
    "melancholic": [
        "an old man sits alone in an empty house missing his late wife",
        "a mother waits at the door for a son who never returns",
        "rain falls on a deserted street as she cries silently",
        "aaji ekteech basli ahe ani junya athavani madhe radte ahe",
        "the last train leaves and he is left behind with his memories",
        "a broken toy lies in the dust of a closed childhood home",
    ],
    "suspense": [
        "a detective follows a shadow through dark foggy alleys at midnight",
        "someone is knocking from inside the locked room nobody opened",
        "she finds a mysterious key and hears footsteps behind her",
        "ratri andharat kon tari dar vajavtay ani sagle ghabarle ahet",
        "a phone call warns him not to open the door tonight",
        "the village well hides a secret and people disappear at night",
    ],
    "heroic": [
        "a young farmer fights drought and saves the village harvest",
        "she rescues children from the flood despite the raging river",
        "a soldier returns home and protects his town from danger",
        "to ekta ubha rahila ani gavala vachavla dhairyane ladhat",
        "an athlete trains through pain and wins the championship race",
        "a teacher builds a school for poor children against all odds",
    ],
    "nostalgic": [
        "returning to his childhood village he remembers school days and mango trees",
        "old photographs bring back summers at grandmother house",
        "the smell of rain reminds her of monsoon holidays long ago",
        "jun ghar baghun lahanpanachya athavani parat aalya manat",
        "a retired postman walks his old route one final time remembering",
        "grandfather tells stories of the old cinema hall and bicycle rides",
    ],
}

STOPWORDS = {
    "a", "an", "the", "and", "or", "of", "to", "in", "on", "at", "is",
    "he", "she", "his", "her", "they", "with", "for", "one", "ani",
    "ahe", "te", "ti", "to", "cha", "chi", "che", "madhe", "var",
}

MARATHI_MARKERS = {
    "ani", "ahe", "ahet", "mhanje", "gav", "gaav", "aaji", "paus",
    "pausat", "ratri", "man", "hasli", "radte", "athavani", "lahanpan",
    "nahi", "kasa", "kashi", "mala", "tula", "tyala", "tila", "khup",
    "junya", "ghar", "dar", "ekta", "ektee", "sagle", "paryant",
}


def tokenise(text: str) -> list[str]:
    """Lowercase word tokens, stopwords removed, Unicode letters kept."""
    words = re.findall(r"[^\W\d_]+", text.lower(), flags=re.UNICODE)
    return [w for w in words if w not in STOPWORDS and len(w) > 1]


def detect_language(text: str) -> str:
    """Rough Marathi / English / mixed detection for dialogue flavour."""
    if re.search(r"[\u0900-\u097F]", text):  # Devanagari script
        return "marathi"
    tokens = set(re.findall(r"[a-z]+", text.lower()))
    marathi_hits = len(tokens & MARATHI_MARKERS)
    if marathi_hits >= 3:
        return "marathi"
    if marathi_hits >= 1:
        return "mixed"
    return "english"


class MoodClassifier:
    """Centroid TF-IDF classifier; trains itself from bundled data."""

    def __init__(self, examples: dict[str, list[str]] | None = None) -> None:
        self.examples = examples or TRAINING_EXAMPLES
        documents = [
            tokenise(doc)
            for docs in self.examples.values()
            for doc in docs
        ]
        total = len(documents)
        doc_frequency: Counter[str] = Counter()
        for doc in documents:
            doc_frequency.update(set(doc))
        # Smoothed IDF so unseen-but-shared words still get a sane weight.
        self.idf = {
            term: math.log((1 + total) / (1 + count)) + 1.0
            for term, count in doc_frequency.items()
        }
        self.centroids: dict[str, dict[str, float]] = {}
        for mood, docs in self.examples.items():
            accumulator: defaultdict[str, float] = defaultdict(float)
            for doc in docs:
                for term, weight in self._vectorise(tokenise(doc)).items():
                    accumulator[term] += weight / len(docs)
            self.centroids[mood] = dict(accumulator)

    def _vectorise(self, tokens: list[str]) -> dict[str, float]:
        if not tokens:
            return {}
        counts = Counter(tokens)
        vector = {
            term: (count / len(tokens)) * self.idf.get(term, 1.5)
            for term, count in counts.items()
        }
        norm = math.sqrt(sum(v * v for v in vector.values())) or 1.0
        return {term: value / norm for term, value in vector.items()}

    @staticmethod
    def _cosine(left: dict[str, float], right: dict[str, float]) -> float:
        if not left or not right:
            return 0.0
        shared = set(left) & set(right)
        dot = sum(left[t] * right[t] for t in shared)
        norm = (
            math.sqrt(sum(v * v for v in left.values()))
            * math.sqrt(sum(v * v for v in right.values()))
        ) or 1.0
        return dot / norm

    def classify(self, text: str) -> tuple[str, float, dict[str, float]]:
        """Return (best mood, confidence 0-1, score per mood)."""
        vector = self._vectorise(tokenise(text))
        scores = {
            mood: round(max(0.0, self._cosine(vector, centroid)), 4)
            for mood, centroid in self.centroids.items()
        }
        best = max(scores, key=scores.get) if scores else "nostalgic"
        # Confidence: share of the best score among all positive scores,
        # so a story matching one mood clearly reads near 1.0 and a
        # story matching nothing reads low instead of pretending.
        total = sum(scores.values())
        confidence = round(scores[best] / total, 4) if total > 0 else 0.0
        if total == 0:
            best = "nostalgic"  # gentle default for a blank-ish prompt
        return best, confidence, scores


# Music direction per mood.  The dashboard turns this into a WebAudio
# synth patch; a production version would send the same brief to a
# music-generation API.
MUSIC_BRIEFS: dict[str, dict] = {
    "joyful": {"tempo_bpm": 112, "key": "C major", "scale": [261.63, 329.63, 392.0, 523.25],
               "instrument": "bright plucked strings + hand percussion",
               "brief": "Upbeat folk-pop, dholki-like pulse, major-key melody."},
    "romantic": {"tempo_bpm": 72, "key": "F major", "scale": [349.23, 440.0, 523.25, 698.46],
                 "instrument": "soft piano + warm strings pad",
                 "brief": "Slow piano arpeggio, tender strings, lots of air."},
    "melancholic": {"tempo_bpm": 60, "key": "A minor", "scale": [220.0, 261.63, 329.63, 440.0],
                    "instrument": "solo bansuri-style flute + sparse piano",
                    "brief": "Minor-key flute line over single piano notes, rain-like noise bed."},
    "suspense": {"tempo_bpm": 84, "key": "D minor", "scale": [146.83, 174.61, 220.0, 293.66],
                 "instrument": "low drone + ticking pulse + dissonant stabs",
                 "brief": "Low drone, heartbeat pulse, occasional dissonant sting."},
    "heroic": {"tempo_bpm": 100, "key": "G major", "scale": [196.0, 246.94, 293.66, 392.0],
               "instrument": "brass-like synth + marching drums",
               "brief": "Rising brass motif, marching drums, triumphant final chord."},
    "nostalgic": {"tempo_bpm": 68, "key": "C major", "scale": [261.63, 293.66, 329.63, 392.0],
                  "instrument": "harmonium-style pad + soft guitar",
                  "brief": "Warm harmonium pad, gentle guitar picking, vinyl-like warmth."},
}
