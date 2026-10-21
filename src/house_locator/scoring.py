"""Phase 5: score candidates against the photo attributes.

Each comparable field yields a similarity in [0, 1]. The total is the confidence-weighted
mean over fields known on both sides, so missing data is neutral rather than penalised.
`coverage` says how much of the available evidence was actually used.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .attributes import HouseAttributes
from .candidate_attrs import CandidateAttributes

DEFAULT_WEIGHTS: dict[str, float] = {
    "storeys": 3.0,
    "building_type": 2.5,
    "footprint_shape": 2.0,
    "roof_material": 1.5,
    "frontage_m": 1.5,
    "pool": 2.0,
    "outbuildings": 1.0,
    "terrain": 0.5,
    "roof_colour": 1.5,
    "garden": 1.0,
    "trees": 1.0,
}

# Seen from above in BD ORTHO, terracotta tiles read as brown or beige rather than red.
COLOUR_GROUPS = [{"red", "orange", "brown", "beige"}, {"grey", "black"}, {"white", "beige"}]
TREE_ORDER = {"none": 0, "few": 1, "many": 2}

TILE_GROUP = {"tile_canal", "tile_flat", "tile_other"}
ANGULAR = {"L", "T", "U"}


@dataclass
class FieldScore:
    field: str
    photo: object
    candidate: object
    similarity: float
    weight: float


@dataclass
class Score:
    total: float
    coverage: float
    fields: list[FieldScore] = field(default_factory=list)


@dataclass(frozen=True)
class Landmark:
    """A point the house is believed to be near (e.g. a church tower seen in a photo)."""

    lat: float
    lon: float
    radius_m: float = 800.0
    weight: float = 2.0

    def similarity(self, distance_m: float) -> float:
        """1 inside the radius, fading to 0 at twice the radius."""
        if distance_m <= self.radius_m:
            return 1.0
        return max(0.0, 1.0 - (distance_m - self.radius_m) / self.radius_m)


def add_landmark(sc: Score, lm: Landmark, distance_m: float, total_weight: float) -> Score:
    """Fold a landmark distance into an existing score as one more weighted field."""
    sim = lm.similarity(distance_m)
    num = sum(f.similarity * f.weight for f in sc.fields) + sim * lm.weight
    den = sum(f.weight for f in sc.fields) + lm.weight
    fields = [
        *sc.fields,
        FieldScore("landmark", f"<{lm.radius_m:.0f} m", f"{distance_m:.0f} m", sim, lm.weight),
    ]
    return Score(
        total=round(num / den, 4),
        coverage=round(den / (total_weight + lm.weight), 3),
        fields=fields,
    )


def score(
    photo: HouseAttributes,
    cand: CandidateAttributes,
    weights: dict[str, float] | None = None,
) -> Score:
    w = weights or DEFAULT_WEIGHTS
    fields: list[FieldScore] = []
    num = den = 0.0
    for name, weight in w.items():
        p = getattr(photo, name, None)
        c = getattr(cand, name, None)
        if _unknown(p) or _unknown(c):
            continue
        sim = COMPARATORS[name](p, c)
        conf = photo.confidence.get(name, 1.0)
        eff = weight * max(conf, 0.05)
        fields.append(FieldScore(name, p, c, sim, eff))
        num += eff * sim
        den += eff
    total = num / den if den else 0.0
    return Score(total=round(total, 4), coverage=round(den / sum(w.values()), 3), fields=fields)


def _unknown(v) -> bool:
    return v is None or v == "unknown"


def sim_storeys(p: int, c: int) -> float:
    d = abs(p - c)
    return 1.0 if d == 0 else 0.4 if d == 1 else 0.0


def sim_building_type(p: str, c: str) -> float:
    if p == c:
        return 1.0
    if {p, c} <= {"semi_detached", "terraced"}:
        return 0.6
    if {p, c} <= {"detached", "semi_detached"}:
        return 0.4
    return 0.0


def sim_shape(p: str, c: str) -> float:
    if p == c:
        return 1.0
    if {p, c} <= {"rectangular", "square"}:
        return 0.7
    if p in ANGULAR and c in ANGULAR:
        return 0.6
    if "complex" in (p, c) and (p in ANGULAR or c in ANGULAR):
        return 0.5
    return 0.1


def sim_roof(p: str, c: str) -> float:
    if p == c:
        return 1.0
    if p in TILE_GROUP and c in TILE_GROUP:
        return 0.8
    if "other" in (p, c):
        return 0.3
    return 0.0


def sim_frontage(p: float, c: float) -> float:
    rel = abs(p - c) / max(p, c, 1.0)
    return max(0.0, 1.0 - rel / 0.5)  # zero at 50% error


def sim_bool(p: bool, c: bool) -> float:
    return 1.0 if p == c else 0.0


def sim_count(p: int, c: int) -> float:
    d = abs(p - c)
    return 1.0 if d == 0 else 0.5 if d == 1 else 0.0


def sim_exact(p: str, c: str) -> float:
    return 1.0 if p == c else 0.0


def sim_colour(p: str, c: str) -> float:
    if p == c:
        return 1.0
    if any({p, c} <= g for g in COLOUR_GROUPS):
        return 0.6
    return 0.0


def sim_garden(p: str, c: str) -> float:
    if p == c:
        return 1.0
    if "mixed" in (p, c):
        return 0.5
    if {p, c} <= {"gravel", "paved"}:
        return 0.6  # both read as bare, bright ground from above
    return 0.0


def sim_trees(p: str, c: str) -> float:
    d = abs(TREE_ORDER[p] - TREE_ORDER[c])
    return 1.0 if d == 0 else 0.5 if d == 1 else 0.0


COMPARATORS = {
    "storeys": sim_storeys,
    "building_type": sim_building_type,
    "footprint_shape": sim_shape,
    "roof_material": sim_roof,
    "frontage_m": sim_frontage,
    "pool": sim_bool,
    "outbuildings": sim_count,
    "terrain": sim_exact,
    "roof_colour": sim_colour,
    "garden": sim_garden,
    "trees": sim_trees,
}
