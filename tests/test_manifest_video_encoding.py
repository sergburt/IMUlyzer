"""Replacement encodings have observed metadata, not the original MOV constants."""
from copy import deepcopy
import json
from pathlib import Path

import jsonschema
import pytest

CONFIG = Path(__file__).resolve().parents[1] / "config"


@pytest.mark.parametrize("rotation,variable", [(180, True), (0, False)])
def test_original_and_upright_fixed_rate_sources_are_valid(rotation, variable):
    manifest = json.loads((CONFIG / "trials.json").read_text())
    schema = json.loads((CONFIG / "trials.schema.json").read_text())
    for row in manifest["videos"]:
        row["observed_video"].update(rotation_metadata_deg=rotation,
                                     presentation_timestamps_variable=variable)
    jsonschema.validate(manifest, schema)


@pytest.mark.parametrize("field,value", [("rotation_metadata_deg", 45),
                                        ("presentation_timestamps_variable", "false")])
def test_invalid_encoding_metadata_is_rejected(field, value):
    manifest = deepcopy(json.loads((CONFIG / "trials.json").read_text()))
    schema = json.loads((CONFIG / "trials.schema.json").read_text())
    manifest["videos"][0]["observed_video"][field] = value
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.validate(manifest, schema)


def test_replacement_still_requires_exact_digest():
    manifest = json.loads((CONFIG / "trials.json").read_text())
    schema = json.loads((CONFIG / "trials.schema.json").read_text())
    manifest["videos"][0]["source"]["sha256"] = "accept-any-video"
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.validate(manifest, schema)
