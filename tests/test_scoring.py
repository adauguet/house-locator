import pytest
from shapely.geometry import Polygon, box

from house_locator.attributes import HouseAttributes
from house_locator.candidate_attrs import CandidateAttributes, decode_roof, footprint_shape
from house_locator.scoring import score


def test_decode_roof_first_digit_rule():
    assert decode_roof("10") == "tile_other"
    assert decode_roof("13") == "tile_other"
    assert decode_roof("40") == "concrete"
    assert decode_roof("20") == "slate"
    assert decode_roof("01") == "tile_other"
    assert decode_roof("00") is None
    assert decode_roof(None) is None
    assert decode_roof("") is None


def test_footprint_shapes():
    assert footprint_shape(box(0, 0, 12, 8)) == "rectangular"
    assert footprint_shape(box(0, 0, 10, 10)) == "square"
    L = Polygon([(0, 0), (12, 0), (12, 5), (6, 5), (6, 10), (0, 10)])
    assert footprint_shape(L) == "L"
    U = Polygon([(0, 0), (15, 0), (15, 10), (11, 10), (11, 4), (4, 4), (4, 10), (0, 10)])
    assert footprint_shape(U) == "U"
    # Rotated rectangle is still rectangular.
    rot = Polygon([(0, 0), (10, 5), (6, 13), (-4, 8)])
    assert footprint_shape(rot) == "rectangular"


def test_score_skips_unknowns_and_weights_by_confidence():
    photo = HouseAttributes(storeys=2, building_type="detached", confidence={"storeys": 1.0})
    cand = CandidateAttributes(storeys=2, building_type=None, roof_material="slate")
    s = score(photo, cand)
    assert [f.field for f in s.fields] == ["storeys"]  # building_type unknown on candidate side
    assert s.total == 1.0
    assert 0 < s.coverage < 1


def test_score_partial_similarities():
    photo = HouseAttributes(
        storeys=2, footprint_shape="rectangular", roof_material="tile_canal", frontage_m=10
    )
    cand = CandidateAttributes(
        storeys=3, footprint_shape="square", roof_material="tile_flat", frontage_m=12
    )
    s = score(photo, cand)
    by = {f.field: f.similarity for f in s.fields}
    assert by["storeys"] == 0.4
    assert by["footprint_shape"] == 0.7
    assert by["roof_material"] == 0.8
    assert by["frontage_m"] == pytest.approx(1 - (2 / 12) / 0.5)
    assert 0 < s.total < 1


def test_score_with_nothing_comparable_is_zero_coverage():
    s = score(HouseAttributes(), CandidateAttributes())
    assert s.total == 0.0 and s.coverage == 0.0
