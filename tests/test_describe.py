import base64
import io
import json

import pytest
from PIL import Image

from house_locator.attributes import HouseAttributes
from house_locator.describe import PROMPT, describe_photos
from house_locator.vlm import encode_image, get_vlm


class FakeVLM:
    name = "fake"

    def __init__(self, payload: dict):
        self.payload = payload
        self.calls: list[tuple[list, str]] = []

    def extract(self, images, prompt, schema):
        self.calls.append((images, prompt))
        return schema.model_validate(self.payload)


def test_describe_uses_prompt_and_merges_facts(tmp_path):
    vlm = FakeVLM({"storeys": 2, "pool": False, "roof_colour": "red", "confidence": {"pool": 0.4}})
    attrs = describe_photos([tmp_path / "a.jpg"], vlm, facts={"pool": True})
    assert vlm.calls[0][1] == PROMPT
    assert attrs.storeys == 2
    assert attrs.pool is True  # fact overrides model
    assert attrs.confidence["pool"] == 1.0
    assert attrs.roof_form == "unknown"  # defaults fill unspecified fields


def test_merge_facts_rejects_unknown_key():
    with pytest.raises(KeyError):
        HouseAttributes().merge_facts({"colour_of_cat": "black"})


def test_schema_is_strict_on_enums():
    with pytest.raises(ValueError):
        HouseAttributes.model_validate({"roof_form": "pyramid"})


def test_encode_image_downscales_and_jpegs(tmp_path):
    p = tmp_path / "big.png"
    Image.new("RGB", (4000, 2000), "white").save(p)
    data = base64.b64decode(encode_image(p, max_side=800))
    im = Image.open(io.BytesIO(data))
    assert im.format == "JPEG"
    assert max(im.size) == 800


def test_get_vlm_default_and_errors(monkeypatch):
    monkeypatch.delenv("HOUSE_LOCATOR_VLM", raising=False)
    assert get_vlm().name == "ollama:qwen3-vl:8b"
    assert get_vlm("ollama:gemma3:12b").name == "ollama:gemma3:12b"
    with pytest.raises(ValueError):
        get_vlm("claude:opus")


def test_schema_json_has_no_unknown_fields_for_ollama_format():
    schema = HouseAttributes.model_json_schema()
    assert "properties" in schema and "roof_form" in schema["properties"]
    json.dumps(schema)  # must be serialisable for the request body
