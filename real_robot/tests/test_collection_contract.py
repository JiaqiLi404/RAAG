import json

import pytest

from real_robot.collection.session import (
    CONTRACT_FILENAME,
    build_collection_contract,
    build_recorded_collection_contract,
    collection_contract_errors,
    write_or_validate_contract,
)


def test_archived_device_inventory_is_used_only_for_reading(tmp_path):
    plan = tmp_path / "collection.yaml"
    config = {"dataset": {"dataset_id": "sample", "repo_id": "local/sample",
                          "calibration_profile": str(tmp_path / "calibration")}}
    recorded_config = {**config, "detected_devices": {"camera": "example"}}
    archived = build_collection_contract(recorded_config, plan, {})
    (tmp_path / CONTRACT_FILENAME).write_text(json.dumps(archived), encoding="utf-8")

    expected = build_recorded_collection_contract(tmp_path, config, plan, {})
    assert expected == archived
    assert not collection_contract_errors(tmp_path, expected)

    changed = build_recorded_collection_contract(tmp_path, {**config, "fps": 15}, plan, {})
    assert collection_contract_errors(tmp_path, changed)
    with pytest.raises(RuntimeError, match="contract changed"):
        write_or_validate_contract(tmp_path, build_collection_contract(config, plan, {}))
