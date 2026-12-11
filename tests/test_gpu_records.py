# SPDX-FileCopyrightText: 2025-2026 ITER Organization
# SPDX-License-Identifier: LGPL-3.0-only
#
# This file is part of BeamOnTarget. See LICENSE (GNU LGPL v3) and GPLv3.txt.
"""Impact records and pass-through (diagnostic) objects in the GPU EM engine.

The sampler and CSV tests need neither Warp nor a GPU. The kernel tests run
on Warp's CPU device (BEAMONTARGET_WARP_DEVICE=cpu, set in conftest.py) and
are skipped without warp-lang.
"""
import os

import numpy as np
import pandas as pd
import pytest
import trimesh

os.environ.setdefault("BEAMONTARGET_WARP_DEVICE", "cpu")

from beamontarget.engine import em_gpu                          # noqa: E402
from beamontarget.engine.em_gpu import MODE_PASS, MODE_RECORD, RecordSampler, record_modes  # noqa: E402
from beamontarget.io import output                              # noqa: E402
from beamontarget.particles.particles import GaussianTwissBeam  # noqa: E402

E0 = 1.0e5
MASS = 1.6726e-27


# ---------------------------------------------------------------------------
# Host-side sampler (no Warp needed)
# ---------------------------------------------------------------------------

def _fake_records(rng, n, faces, first_pid=0):
    ri = np.zeros((n, 4), dtype=np.int64)
    ri[:, 0] = 0
    ri[:, 1] = rng.choice(faces, n)
    ri[:, 2] = rng.integers(-1, 2, n)
    ri[:, 3] = np.arange(first_pid, first_pid + n)
    rf = rng.random((n, 8))
    return ri, rf


def test_record_modes():
    m = record_modes(4, [True, False, True, False], [False, False, True, True])
    assert m.tolist() == [MODE_RECORD, 0, MODE_PASS, MODE_PASS]
    assert not record_modes(3).any()
    assert not record_modes(2, [False, False], [False, False]).any()


def test_sampler_keeps_the_cap_smallest_keys_over_launches():
    rng = np.random.default_rng(0)
    face_obj = np.array([0, 0, 1, 1, 2], dtype=np.int32)
    s = RecordSampler([MODE_RECORD, MODE_PASS, 0], [50, None, 0])
    all_i, all_f = [], []
    pid = 0
    for n in (10, 300, 7, 1000, 0, 120):
        ri, rf = _fake_records(rng, n, [0, 1, 2, 3], pid)
        pid += n
        # the GPU writes only records with key <= tau of their object
        ok = rf[:, 0] <= s.tau[face_obj[ri[:, 1]]]
        all_i.append(ri); all_f.append(rf)
        s.add(ri[ok], rf[ok], face_obj)
    ri = np.concatenate(all_i); rf = np.concatenate(all_f)
    obj = face_obj[ri[:, 1]]
    # object 0: exactly the 50 smallest keys of all its records
    keys0 = np.sort(rf[obj == 0, 0])[:50]
    np.testing.assert_array_equal(np.sort(s.flts[0][:, 0]), keys0)
    assert s.tau[0] == keys0[-1]
    # object 1 (no cap): everything
    assert len(s.ints[1]) == int((obj == 1).sum())
    assert s.tau[1] == 1.0


def test_sampler_cap_zero_keeps_nothing():
    s = RecordSampler([MODE_RECORD], [0])
    assert s.tau[0] < 0.0
    ri, rf = _fake_records(np.random.default_rng(1), 5, [0])
    s.add(ri, rf, np.zeros(1, dtype=np.int32))
    assert len(s.ints[0]) == 0


def test_sampler_is_uniform():
    """Bottom-k on uniform keys: kept particle ids are a uniform sample."""
    rng = np.random.default_rng(2)
    s = RecordSampler([MODE_RECORD], [2000])
    face_obj = np.zeros(1, dtype=np.int32)
    n_total = 200_000
    for start in range(0, n_total, 10_000):
        ri, rf = _fake_records(rng, 10_000, [0], start)
        ok = rf[:, 0] <= s.tau[0]
        s.add(ri[ok], rf[ok], face_obj)
    pid = s.ints[0][:, 3]
    assert len(pid) == 2000
    # mean of a uniform sample of 0..n-1: n/2 +- 5 sigma
    sigma = n_total / np.sqrt(12 * 2000)
    assert abs(pid.mean() - n_total / 2) < 5 * sigma


def test_sampler_impact_data_layout():
    src = [GaussianTwissBeam(10, (0, 0, 0), (1, 0, 0), 0.0, 1.0, 1.0, 0.0, 1.0, 1.0,
                             energy_range=(E0, E0), total_current=2.0, charge_state=0,
                             mass=MASS, source_index=42)]
    s = RecordSampler([MODE_RECORD, MODE_PASS, 0], [None, None, 0])
    ri = np.array([[0, 0, 1, 9], [0, 1, 0, 3], [0, 1, 0, 2]], dtype=np.int64)
    rf = np.array([[0.5, 1, 2, 3, 1, 0, 0, E0]] * 3)
    s.add(ri, rf, np.array([0, 1], dtype=np.int32))
    d = s.impact_data([7, 11, 0], src, [0.2])
    assert d[0]["total_hits"] == 7 and d[0]["stored_hits"] == 1
    assert d[0]["records"][0] == (42, MASS, 1, 1.0, 2.0, 3.0, 1.0, 0.0, 0.0, E0, 0.2, 9)
    assert d[1]["total_hits"] == 0 and d[1]["records"] == []
    assert d[1]["crossings"]["total"] == 11 and d[1]["crossings"]["stored"] == 2
    assert [r[-1] for r in d[1]["crossings"]["records"]] == [2, 3]      # sorted by particle id
    assert "crossings" not in d[2] and d[2]["records"] == []


# ---------------------------------------------------------------------------
# CSV files
# ---------------------------------------------------------------------------

def test_impact_csv_format_unchanged_for_standard_records(tmp_path):
    rec = (3, MASS, -1, 1.0, 2.0, 3.0, 0.0, 0.0, 1.0, E0, 0.5)
    data = [{"total_hits": 4, "stored_hits": 1, "records": [rec]}]
    output.save_impact_data_csv(data, ["plate.stl"], [True], str(tmp_path))
    text = (tmp_path / "impact_data_plate.csv").read_text().splitlines()
    assert text[:4] == ["# Impact data for: plate.stl", "# Total particle impacts: 4",
                        "# Stored impact records:  1", "# Fraction stored: 0.2500"]
    assert text[4] == ",".join(output.IMPACT_COLUMNS)
    df = pd.read_csv(tmp_path / "impact_data_plate.csv", comment="#")
    assert list(df.columns) == output.IMPACT_COLUMNS and df["charge_state"][0] == -1


def test_impact_csv_with_particle_id(tmp_path):
    rec = (3, MASS, 0, 1.0, 2.0, 3.0, 0.0, 0.0, 1.0, E0, 0.5, 123456789012)
    data = [{"total_hits": 1, "stored_hits": 1, "records": [rec]}]
    output.save_impact_data_csv(data, ["cal.stl"], [True], str(tmp_path))
    df = pd.read_csv(tmp_path / "impact_data_cal.csv", comment="#")
    assert list(df.columns) == output.IMPACT_COLUMNS + ["particle_id"]
    assert df["particle_id"][0] == 123456789012


def test_crossing_csv(tmp_path):
    rec = (3, MASS, 0, 1.0, 2.0, 3.0, 0.0, 0.0, 1.0, E0, 0.5, 8)
    data = [{"total_hits": 0, "stored_hits": 0, "records": [],
             "crossings": {"total": 10, "stored": 1, "records": [rec]}},
            {"total_hits": 0, "stored_hits": 0, "records": []}]
    output.save_crossing_data_csv(data, ["rid_exit.stl", "wall.stl"], [True, False], str(tmp_path))
    assert not (tmp_path / "crossing_data_wall.csv").exists()
    df = pd.read_csv(tmp_path / "crossing_data_rid_exit.csv", comment="#")
    assert list(df.columns) == ["object_name"] + output.IMPACT_COLUMNS + ["particle_id"]
    assert df["object_name"][0] == "rid_exit.stl" and df["pos_z"][0] == 3.0


# ---------------------------------------------------------------------------
# Kernel (Warp CPU device)
# ---------------------------------------------------------------------------

def _plane(x):
    v = np.array([[x, -1, -1], [x, 1, -1], [x, 1, 1], [x, -1, 1]], float)
    return trimesh.Trimesh(v, [[0, 1, 2], [0, 2, 3]], process=False)


def _scene(with_planes=True):
    """Two planes and a closed box across a straight beam, then a far plate."""
    box = trimesh.creation.box(extents=(0.5, 1.0, 1.0)); box.apply_translation((2.0, 0.0, 0.0))
    far = trimesh.creation.box(extents=(0.1, 2.0, 2.0)); far.apply_translation((4.0, 0.0, 0.0))
    meshes = [_plane(0.5), box, _plane(3.0), far] if with_planes else [far]
    counts = [len(m.faces) for m in meshes]
    offsets = np.concatenate([[0], np.cumsum(counts)[:-1]]).astype(np.int64)
    return trimesh.util.concatenate(meshes), offsets, counts


def _beam(n):
    return [GaussianTwissBeam(n, (0.0, 0.0, 0.0), (1.0, 0.0, 0.0), 0.0, 10.0, 5.0, 0.0, 10.0, 5.0,
                              energy_range=(E0, E0), total_current=1.0, charge_state=0,
                              mass=MASS, source_index=7)]


ARGS = dict(em_step_length_m=0.0499, em_max_steps=2000)


@pytest.fixture(scope="module")
def warp_ok():
    pytest.importorskip("warp")
    from beamontarget.engine import engine_gpu
    ok, desc = engine_gpu.gpu_status()
    if not ok:
        pytest.skip(desc)


def _run(scene, n=4000, seed=1, **kw):
    sc, off, cnt = scene
    np.random.seed(seed)
    return em_gpu.run_simulation_em_gpu(sc, off, cnt, _beam(n), lambda e: np.ones_like(e),
                                        20_000, 1, **ARGS, **kw)


def test_impact_records_do_not_change_power(warp_ok, capsys):
    scene = _scene()
    p0, imp0, s0 = _run(scene)
    p1, imp1, s1 = _run(scene, save_impact_flags=[True, False, False, True],
                        max_impact_records=[100, None, None, 250])
    assert "WARNING" not in capsys.readouterr().out          # no fallback any more
    for a, b in zip(p0, p1):
        np.testing.assert_allclose(a, b, rtol=1e-6)
    # without pass-through, the first plane stops every particle
    assert imp1[0]["total_hits"] == 4000 and imp1[0]["stored_hits"] == 100
    assert imp1[3]["total_hits"] == 0 and imp1[3]["records"] == []
    r = np.array(imp1[0]["records"])
    assert r.shape == (100, 12)
    np.testing.assert_allclose(r[:, 3], 0.5, atol=1e-5)                    # on the plane
    np.testing.assert_allclose(np.linalg.norm(r[:, 6:9], axis=1), 1.0)      # unit direction
    np.testing.assert_allclose(r[:, 9], E0, rtol=1e-6)                      # kinetic energy
    assert np.all(r[:, 0] == 7) and np.all(r[:, 1] == MASS) and np.all(r[:, 2] == 0)
    np.testing.assert_allclose(r[:, 10], 1.0 / 4000)                       # current per particle
    assert len(set(r[:, 11])) == 100


def test_pass_through_objects(warp_ok):
    n = 4000
    diag = [True, True, True, False]
    p, imp, sp = _run(_scene(), n=n, save_impact_flags=[False, False, False, True],
                      max_impact_records=[100, None, 1000, None], diagnostic_flags=diag)
    p_ref, _, _ = _run(_scene(with_planes=False), n=n)
    # no power on pass-through objects, the far plate gets what it gets without them
    assert all(float(p[i].sum()) == 0.0 for i in range(3))
    np.testing.assert_allclose(float(p[3].sum(dtype=np.float64)), float(p_ref[0].sum(dtype=np.float64)),
                               rtol=1e-9)
    np.testing.assert_allclose(float(sum(a.sum(dtype=np.float64) for a in sp[0])), n * E0 / n * 1.0,
                               rtol=1e-6)
    c0, c1, c2 = (imp[i]["crossings"] for i in range(3))
    assert c0["total"] == n and c0["stored"] == 100
    assert c1["total"] == 2 * n and c1["stored"] == 2 * n          # closed box: in and out
    assert c2["total"] == n and c2["stored"] == 1000
    assert imp[3]["total_hits"] == n and imp[3]["stored_hits"] == n
    x = np.array(c2["records"])[:, 3]
    np.testing.assert_allclose(x, 3.0, atol=1e-5)
    # the same particles are sampled on every object
    ids2 = {r[-1] for r in c2["records"]}
    ids0 = {r[-1] for r in c0["records"]}
    assert ids0 <= ids2 <= {r[-1] for r in imp[3]["records"]}


def test_many_planes_no_double_counting(warp_ok):
    """Crossings at step ends, on shared triangle edges: each counted once."""
    xs = np.linspace(0.3, 3.7, 15)
    far = trimesh.creation.box(extents=(0.1, 2, 2)); far.apply_translation((4.0, 0.0, 0.0))
    meshes = [_plane(x) for x in xs] + [far]
    cnt = [len(m.faces) for m in meshes]
    off = np.concatenate([[0], np.cumsum(cnt)[:-1]])
    src = [GaussianTwissBeam(10_000, (0.0, 0.0, 0.0), (1.0, 0.0, 0.0), 0.0, 1.0, 5.0, 0.0, 1.0, 5.0,
                             energy_range=(E0, E0), total_current=1.0, charge_state=0, mass=MASS,
                             source_index=0)]
    np.random.seed(4)
    _, imp, _ = em_gpu.run_simulation_em_gpu(
        trimesh.util.concatenate(meshes), off, cnt, src, lambda e: np.ones_like(e), 20_000, 1,
        em_step_length_m=0.01, em_max_steps=2000, max_impact_records=[10] * 16,
        diagnostic_flags=[True] * 15 + [False])
    assert [d["crossings"]["total"] for d in imp[:15]] == [10_000] * 15


def test_buffer_overflow_replay_gives_the_same_records(warp_ok, monkeypatch):
    kw = dict(save_impact_flags=[False, False, False, True], max_impact_records=[300, 300, 300, 300],
              diagnostic_flags=[True, True, True, False])
    p_a, imp_a, _ = _run(_scene(), n=3000, **kw)
    monkeypatch.setattr(em_gpu, "RECORD_BUFFER_MIN", 64)
    monkeypatch.setattr(em_gpu, "RECORD_BUFFER_MAX", 64)
    p_b, imp_b, _ = _run(_scene(), n=3000, **kw)
    for a, b in zip(p_a, p_b):
        np.testing.assert_allclose(a, b, rtol=1e-9)
    for da, db in zip(imp_a[:3], imp_b[:3]):
        assert da["crossings"]["total"] == db["crossings"]["total"]
        assert da["crossings"]["records"] == db["crossings"]["records"]
    assert imp_a[3]["records"] == imp_b[3]["records"]


def test_flags_all_off_is_the_original_kernel(warp_ok):
    scene = _scene()
    p0, imp0, _ = _run(scene)
    p1, imp1, _ = _run(scene, save_impact_flags=[False] * 4, max_impact_records=[None] * 4,
                       diagnostic_flags=[False] * 4)
    for a, b in zip(p0, p1):
        np.testing.assert_array_equal(a, b)
    assert imp0 == imp1 == [{"total_hits": 0, "stored_hits": 0, "records": []}] * 4


def test_fallback_warns_that_diagnostics_absorb(warp_ok, capsys):
    sc, off, cnt = _scene()
    p, _, _ = em_gpu.run_simulation_em_gpu(sc, off, cnt, [], lambda e: np.ones_like(e), 1000, 1,
                                           **ARGS, diagnostic_flags=[True, False, False, False])
    out = capsys.readouterr().out
    assert "absorb" in out


# ---------------------------------------------------------------------------
# Full paths of hits, by replay
# ---------------------------------------------------------------------------

def test_record_caps_cover_impacts_and_paths():
    modes = record_modes(4, [True, False, True, False], [False, False, False, True],
                         [False, True, True, True])
    assert modes.tolist() == [MODE_RECORD, MODE_RECORD, MODE_RECORD, MODE_PASS]
    caps = em_gpu.record_caps(modes, [True, False, True, False], [100, None, 10, 7],
                              [False, True, True, True], [None, 50, 20, 5])
    assert caps == [100, 50, 20, 7]
    caps = em_gpu.record_caps(modes, [True, False, True, False], [None] * 4,
                              [False, True, True, True], None)
    assert caps == [em_gpu.DEFAULT_GPU_RECORD_CAP, em_gpu.DEFAULT_PATH_RECORDS,
                    em_gpu.DEFAULT_GPU_RECORD_CAP, em_gpu.DEFAULT_GPU_RECORD_CAP]


def test_replayed_paths_end_at_the_recorded_impact(warp_ok):
    """Fields and reactions on: each replayed path ends where the run's particle hit."""
    from test_em_engines import FIELD, REACTIONS, _scene as em_scene, _sources
    sc, off, cnt = em_scene()
    np.random.seed(21)
    p, imp, _ = em_gpu.run_simulation_em_gpu(
        sc, off, cnt, _sources(n=5000), lambda e: np.ones_like(e), 20_000, 1,
        em_step_length_m=0.02, em_max_steps=2000, external_field_cfg=FIELD, reaction_model_cfg=REACTIONS,
        bounding_box_min_corner_m=[-0.5, -1.0, -1.0], bounding_box_max_corner_m=[5.0, 1.0, 1.0],
        save_impact_flags=[True, False, False], max_impact_records=[None, None, None],
        path_flags=[True, True, False], max_path_records=[40, None])
    for o in (0, 1):
        pth = imp[o]["paths"]
        n_want = 40 if o == 0 else min(em_gpu.DEFAULT_PATH_RECORDS, imp[o]["total_hits"])
        assert len(pth["particle_id"]) == n_want > 0
        assert pth["max_end_deviation_m"] < 1e-9
        for pts, cs, en in zip(pth["points"], pth["charge_state"], pth["kinetic_energy_eV"]):
            assert len(pts) >= 2 and len(cs) == len(en) == len(pts)
            np.testing.assert_allclose(pts[0, 0], 0.0, atol=1e-12)        # starts on the source plane
            assert cs[0] == -1 and set(np.unique(cs)) <= {-1, 0, 1}
            np.testing.assert_allclose(en[0], 1.0e5, rtol=1e-6)
    # replayed particles are among the recorded impacts of object 0
    rec_ids = {r[-1] for r in imp[0]["records"]}
    assert set(imp[0]["paths"]["particle_id"]) <= rec_ids
    # path-only object: its impact records stay internal (no impact file), power unchanged
    assert "paths" not in imp[2]


def test_replay_through_pass_through_planes(warp_ok):
    p, imp, _ = _run(_scene(), n=2000, diagnostic_flags=[True, True, True, False],
                     path_flags=[False, False, False, True], max_path_records=[None, None, None, 25])
    pth = imp[3]["paths"]
    assert len(pth["particle_id"]) == 25 and pth["max_end_deviation_m"] < 1e-9
    for pts in pth["points"]:
        np.testing.assert_allclose(pts[-1, 0], 3.95, atol=1e-5)          # through the planes, onto the plate


def test_path_files(tmp_path):
    pts = np.array([[0.0, 0, 0], [1.0, 0, 0], [2.0, 0.1, 0]])
    paths = {"particle_id": [5, 6], "source_index": [3, 4], "points": [pts, pts[:1]],
             "charge_state": [np.array([-1, 0, 0]), np.array([0])],
             "kinetic_energy_eV": [np.full(3, E0), np.full(1, E0)], "max_end_deviation_m": 0.0}
    data = [{"total_hits": 2, "stored_hits": 0, "records": [], "paths": paths}]
    output.save_path_data(data, ["cal.stl"], [True], str(tmp_path / "TRAJ"))
    df = pd.read_csv(tmp_path / "TRAJ" / "paths_index_cal.csv")
    assert df["particle_id"].tolist() == [5, 6] and df["end_charge_state"].tolist() == [0, 0]
    assert df["end_x"][0] == 2.0 and df["n_points"].tolist() == [3, 1]
    import pyvista as pv
    poly = pv.read(str(tmp_path / "TRAJ" / "paths_cal.vtp"))
    assert poly.n_points == 3 and poly.n_lines == 1
    assert poly.point_data["ChargeState"].tolist() == [-1, 0, 0]
