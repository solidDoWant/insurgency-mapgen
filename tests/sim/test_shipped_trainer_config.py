"""The shipped `trainer/config.yaml` is the level-0 run that level 1 can pin."""

from pathlib import Path

from ruamel.yaml import YAML

from mapgen.sim import fingerprint, level0env, level1pin
from mapgen.sim.curriculum import LEVEL0_AIM, LEVEL0_MOVEMENT, LEVEL0_POSITIONAL
from mapgen.sim.trainer import TACTIC_CONFIG_KEYS, TrainConfig, read_config, stage_reward_weights

SHIPPED = Path(__file__).resolve().parents[2] / "trainer" / "config.yaml"


def test_shipped_config_has_orders_and_sets_no_tactic_reward() -> None:
    raw = YAML(typ="safe", pure=True).load(SHIPPED.read_text(encoding="utf-8"))
    config = read_config(SHIPPED)
    assert config.orders is True
    assert [key for key in TACTIC_CONFIG_KEYS if key in raw] == []


def test_shipped_config_builds_a_level0_environment_for_every_stage() -> None:
    config = read_config(SHIPPED)
    for stage in (LEVEL0_MOVEMENT, LEVEL0_AIM, LEVEL0_POSITIONAL):
        weights = stage_reward_weights(config, stage.name)
        env = level0env.Level0Config(orders=config.orders, reward_weights=weights)
        assert env.orders


def test_level0_from_shipped_config_passes_the_level1_pin_check(tmp_path: Path) -> None:
    config = read_config(SHIPPED)
    stored = fingerprint.level0_fingerprint(config)
    checkpoint = tmp_path / "step-1.msgpack"
    fingerprint.write_sidecar(checkpoint, stored)
    assert fingerprint.order_interface_refusal(checkpoint, TrainConfig(orders=True)) is None
    assert level1pin._unsupported_inputs(stored) is None
