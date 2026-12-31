"""Pre-registered protocol. Any edit changes the hash, and results with different hashes are never pooled."""
import hashlib
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]

PROTOCOL = {
    "nfe": 1,
    "suites": {  # max_steps: standard LIBERO horizons
        "libero_spatial": {"base": "smol_spatial_base.pt", "max_steps": 220},
        "libero_goal": {"base": "smol_goal_base.pt", "max_steps": 300},
        "libero_object": {"base": "smol_obj_base.pt", "max_steps": 280},
    },
    "n_tasks": 10,
    "n_init": 50,  # every LIBERO init state exactly once => 500 episodes per arm and suite
    "train_seeds": [0, 1, 2],
    # Every arm runs through sample_actions_eb2. head=None means rho=0.
    # The readout control has EB2's parameters, data, noise, clipping and sampler: only its target differs.
    "arms": {
        "euler": {"head": None, "guide": False},
        "seqguide": {"head": None, "guide": True},
        "readout": {"head": "readout", "guide": False},
        "readout_guide": {"head": "readout", "guide": True},
        "eb2": {"head": "eb2", "guide": False},
        "eb2_guide": {"head": "eb2", "guide": True},
    },
    "guide": {"horizon": 16, "smooth_alpha": 0.5, "anchor_beta": 2.0, "anchor_len": 4,
              "first_order_dims": [6], "blend": 0.5},
    "rho": 0.15,
    "exec_steps": 8,
    "settle_steps": 10,
    "train": {"steps": 300, "batch_size": 16, "lr": 1e-4, "lr_min": 1e-5, "weight_decay": 1e-2,
              "grad_clip": 1.0, "dt_choices": [0.25, 0.5, 1.0], "t_min": 0.15, "target_clip": 2.0},
    # Success = eb2_guide beats BOTH comparators (intersection-union, so no alpha correction).
    "analysis": {"treatment": "eb2_guide", "co_primary": ["seqguide", "readout_guide"],
                 "alpha": 0.05, "bootstrap": 10000, "bootstrap_seed": 2027},
}


def protocol_hash() -> str:
    h = hashlib.sha256(json.dumps(PROTOCOL, sort_keys=True).encode())
    for name in ("decisive/run.py", "eb2_fm.py", "chunk_guide.py"):
        h.update((REPO / name).read_bytes().replace(b"\r\n", b"\n"))
    return h.hexdigest()[:16]


def head_seed_for(task: int, init: int) -> int:
    """Rotate training seeds over init states so each seed covers every task almost equally."""
    seeds = PROTOCOL["train_seeds"]
    return seeds[(task + init) % len(seeds)]


def stable_seed(*parts) -> int:
    return int.from_bytes(hashlib.sha256("|".join(map(str, parts)).encode()).digest()[:8], "little") % (2**63)
