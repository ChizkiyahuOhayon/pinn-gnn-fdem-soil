"""Wall-to-wall maps: fit PINN-GNN on all 59 cores and predict every survey sounding.

    PYTHONPATH=. .venv/bin/python scripts/run_fullfield.py

For each field writes experiments/cea_v1/fullfield_<field>.npz with the sounding
coordinates, the ensemble mean and spread of all five properties at 10 cm and
50 cm, the measured ECa of the six coils and the ECa that the physics model
(learned basement and gains of the first ensemble member) predicts from the
mapped soil state. Also writes experiments/cea_v1/physics_params.json.
"""

import json
from pathlib import Path

import numpy as np
import torch

from pinngnn.config import CFG, TARGET_COLS
from pinngnn.data import load_dataset, survey_features
from pinngnn.physics import PhysicsLoss, bulk_ec
from pinngnn.train import SITES, fit_ensemble, predict

OUT = Path("experiments/cea_v1")


def main():
    torch.set_num_threads(8)
    OUT.mkdir(parents=True, exist_ok=True)
    ds = load_dataset(CFG.data_dir)
    model = fit_ensemble(ds, CFG, use_gnn=True)

    phys = PhysicsLoss()
    params = {}
    for k, s in enumerate(SITES):
        X10, xy, eca = survey_features(ds, s, 10.0, CFG.data_dir)
        X50, _, _ = survey_features(ds, s, 50.0, CFG.data_dir)
        top = predict(model, X10, xy, np.full(len(xy), f"{s}10"))
        sub = predict(model, X50, xy, np.full(len(xy), f"{s}50"))
        arrays = {"x": xy[:, 0], "y": xy[:, 1], "eca_obs": eca}
        for i, t in enumerate(TARGET_COLS):
            arrays[f"top_{t}"], arrays[f"top_{t}_std"] = top[:, :, i].mean(0), top[:, :, i].std(0)
            arrays[f"sub_{t}"], arrays[f"sub_{t}_std"] = sub[:, :, i].mean(0), sub[:, :, i].std(0)
        # physics view of the map: forward-model the mapped (ensemble-mean) state
        phys.load_state_dict(model["members"][0][1])
        with torch.no_grad():
            t_, s_ = torch.tensor(top.mean(0)), torch.tensor(sub.mean(0))
            deep = phys.log_deep[k].exp().expand(len(xy))
            sigma = torch.stack([bulk_ec(t_), bulk_ec(s_), deep], 1).double()
            pred = phys.forwards[k](sigma).float() * phys.log_gain[k].exp()
        arrays["eca_pred"] = pred.numpy()
        np.savez_compressed(OUT / f"fullfield_{s}.npz", **arrays)
        deeps = [float(np.exp(m[1]["log_deep"][k])) for m in model["members"]]
        gains = np.array([np.exp(m[1]["log_gain"][k].numpy()) for m in model["members"]])
        params[s] = {"basement_mS_per_m": 1e3 * float(np.mean(deeps)), "gain": gains.mean(0).round(3).tolist()}
        print(f"{s}: {len(xy)} soundings, basement {params[s]['basement_mS_per_m']:.1f} mS/m, "
              f"gains {params[s]['gain']}", flush=True)
    (OUT / "physics_params.json").write_text(json.dumps(params, indent=2))


if __name__ == "__main__":
    main()
