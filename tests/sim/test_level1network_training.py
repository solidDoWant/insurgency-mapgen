"""A short training run of level 1 with the contract switch saves a network that reads the order rows.

In a file of its own, so in a process of its own: loading the compiled training program from the cache takes about
0.8 GB more beside the programs of the other tests of the network's input (3.0 GB in all, against the stage's 3 GiB)
than alone (2.2 GB)."""

from __future__ import annotations

import dataclasses
from pathlib import Path

import numpy as np

from mapgen.sim import fingerprint
from mapgen.sim.level1areanet import WIDTH
from mapgen.sim.level1env import Level1Env
from mapgen.sim.level1learned import network_input
from mapgen.sim.level1trainer import load_params, train
from tests.sim.test_level1trainer import CONFIG, LEVEL1, _sim, _tables


def test_a_short_training_run_with_the_switch_on_saves_a_network_that_reads_the_order_rows(tmp_path: Path) -> None:
    level1 = dataclasses.replace(LEVEL1, contract=True)
    config = dataclasses.replace(CONFIG, iterations=1)
    train([_sim()], level1, config, tmp_path, tables_for=lambda _m: _tables())
    checkpoint = sorted((tmp_path / "checkpoints").glob("level1-*.msgpack"))[-1]
    params = load_params(checkpoint)
    obs = Level1Env(_sim(), level1, 0, explosive_tables=_tables()).observation()
    stored = fingerprint.read_sidecar(checkpoint)
    assert stored is not None
    assert stored["layout"]["input_widths"]["pooled_and_flat"] == WIDTH + int(np.asarray(network_input(obs)).shape[-1])
    assert fingerprint.level1_input_widths(params) == stored["layout"]["input_widths"]
