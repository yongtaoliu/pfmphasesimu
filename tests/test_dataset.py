import json

import numpy as np

from pfmphase import dataset as ds

SMALL = dict(seed=1, grid=3, upsample=8, scan_size_nm=240.0, window=8, nz=2, n_quarter=2,
             n_on=4, n_off=4, n_relax=4, batch_size=5, verbose=False)


def test_dataset_contents_and_resume(tmp_path):
    path = str(tmp_path / "d.npz")
    ds.generate_dataset(path, **SMALL)
    with np.load(path) as f:
        d = {k: f[k] for k in f.files}
    n = len(d["bias"])
    assert n == 10 and d["bias"][-1] == 26.0 and d["bias"].min() == -26.0
    assert int(d["cycle_start"]) == 1
    for k in ("amplitude", "phase_deg", "P3_map", "labels", "labels_true"):
        assert d[k].shape == (24, 24)
    for k in ("amplitude_grid", "phase_deg_grid", "P3", "P3_true", "vc_pos", "imprint"):
        assert d[k].shape == (3, 3)
    assert d["points_px"].shape == (3, 3, 2)
    assert tuple(d["points_px"][0, 1]) == (11.5, 3.5)          # (x, y) of loop [y=0, x=1]
    assert d["loops_off"].shape == d["loops_on"].shape == (3, 3, n)
    assert d["done"].all() and np.isfinite(d["loops_off"]).all()
    assert json.loads(str(d["meta"]))["settings"]["grid"] == 3
    # reconstructed map agrees with the structure the images were made from
    assert (np.sign(d["P3_map"]) == np.where(d["labels_true"] == 1, 1, -1)).mean() > 0.9

    # an interrupted file is completed, and finished loops are not recomputed
    data = {k: v.copy() for k, v in d.items()}
    data["done"][1:] = False
    data["loops_off"][1:] = np.nan
    data["loops_off"][0, 0] = 123.0            # marker: must survive the resume
    np.savez_compressed(path, **data)
    ds.generate_dataset(path, **SMALL)
    d2 = np.load(path)
    assert d2["done"].all() and (d2["loops_off"][0, 0] == 123.0).all()
    assert np.allclose(d2["loops_off"][1:], d["loops_off"][1:])
    assert ds.plot_dataset(path).endswith(".png")


def test_loops_from_images(tmp_path):
    from pfmphase.synthetic import make
    amp, pha, _ = make(n=48, a_width=0, domain_size=0.15)
    amp, pha = amp[:36], pha[:36]                      # a rectangular scan: 36 x 48 pixels
    path = str(tmp_path / "m.npz")
    kw = dict(scan_size_nm=750.0, grid=4, nz=2, window=8, n_quarter=2, n_on=4, n_off=4,
              batch_size=7, verbose=False)
    ds.loops_from_images(path, amp, pha, **kw)
    with np.load(path) as f:
        d = {k: f[k] for k in f.files}
    assert d["loops_off"].shape == (3, 4, 10) and d["done"].all()       # 3 rows for the 3:4 image
    assert d["P3_map"].shape == (36, 48) and d["P3"].shape == (3, 4)
    assert np.allclose(d["points_px"][0, 0], (5.5, 5.5)) and np.allclose(d["points_px"][2, 3], (41.5, 29.5))
    assert np.isfinite(d["loops_off"]).all() and "labels_true" not in d
    meta = json.loads(str(d["meta"]))
    assert meta["settings"]["image_shape"] == [36, 48] and abs(meta["dx_nm"] - 750 / 48) < 1e-9
    # sampled maps agree with the full maps in sign
    assert (np.sign(d["P3"]) == np.sign(d["P3_map"][np.round(d["points_px"][..., 1]).astype(int),
                                                   np.round(d["points_px"][..., 0]).astype(int)])).mean() > 0.8
    # same images and settings: nothing is recomputed; different images: start again
    before = d["loops_off"].copy()
    ds.loops_from_images(path, amp, pha, **kw)
    with np.load(path) as f:
        assert np.array_equal(f["loops_off"], before)
    ds.loops_from_images(path, amp * 1.5, pha, **{**kw, "grid": 2})
    with np.load(path) as f:
        assert f["loops_off"].shape[1] == 2
    assert ds.plot_dataset(path).endswith(".png")
