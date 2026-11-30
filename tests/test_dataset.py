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
