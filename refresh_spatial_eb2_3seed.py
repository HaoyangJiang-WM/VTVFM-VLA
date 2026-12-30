#!/usr/bin/env python3
"""
Refreshes `checkpoints/smol_spatial_eb2.pt` using the exact Zero-Drift Frozen-Backbone
protocol (freeze converged `smol_spatial_base.pt`, train ONLY zero-initialized
`eb2_accel_head` for 300 steps via teacher-free midpoint self-consistency), and updates
the 3-seed `libero_spatial` entry in `results/multiseed_icml_stats.json`.
"""
import json
import os
import time
import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from lerobot.configs.types import FeatureType, PolicyFeature
from lerobot.datasets.lerobot_dataset import LeRobotDataset, LeRobotDatasetMetadata
from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

from chunk_guide import ChunkProximalGuide
from eb2_fm import attach_eb2_to_smolvla, eb2_smolvla_loss
from eval_universal_vla import prepare_libero_batch
from eval_multiseed_icml import build_policy, eval_libero_seeded, summarize_seeds


def main():
    device = torch.device("cuda")
    torch.manual_seed(42)
    suite = "libero_spatial"
    chunk_size = 16

    from libero.libero import benchmark
    meta = LeRobotDatasetMetadata("HuggingFaceVLA/libero")
    tasks_list = list(meta.tasks.index)
    ts = benchmark.get_benchmark_dict()[suite]()
    langs = set(ts.get_task(i).language for i in range(ts.n_tasks))

    dataset = LeRobotDataset("HuggingFaceVLA/libero", delta_timestamps={"action": [i / meta.fps for i in range(chunk_size)]})
    ep_ranges = [
        range(int(df), int(dt))
        for df, dt, tlist in zip(
            meta.episodes["dataset_from_index"],
            meta.episodes["dataset_to_index"],
            meta.episodes["tasks"],
        )
        if any(t in langs for t in tlist)
    ]
    indices = [idx for r in ep_ranges for idx in r]
    print(f"[{suite}] Filtered {len(indices)} frames across {len(ep_ranges)} episodes.", flush=True)
    train_loader = DataLoader(Subset(dataset, indices), batch_size=16, shuffle=True, drop_last=True, num_workers=0)

    in_feats = {
        "observation.images.image": PolicyFeature(type=FeatureType.VISUAL, shape=(3, 256, 256)),
        "observation.images.image2": PolicyFeature(type=FeatureType.VISUAL, shape=(3, 256, 256)),
        "observation.state": PolicyFeature(type=FeatureType.STATE, shape=(8,)),
    }
    out_feats = {"action": PolicyFeature(type=FeatureType.ACTION, shape=(7,))}
    cfg = SmolVLAConfig(
        load_vlm_weights=True,
        train_expert_only=True,
        chunk_size=chunk_size,
        n_action_steps=chunk_size,
        max_state_dim=8,
        max_action_dim=7,
        use_vtv_fm=False,
        input_features=in_feats,
        output_features=out_feats,
    )
    policy = SmolVLAPolicy(cfg).to(device)
    base_sd = torch.load("checkpoints/smol_spatial_base.pt", map_location=device, weights_only=True)
    policy.load_state_dict(base_sd, strict=False)
    attach_eb2_to_smolvla(policy.model)

    for p in policy.parameters():
        p.requires_grad_(False)
    for p in policy.model.eb2_accel_head.parameters():
        p.requires_grad_(True)

    trainable = list(policy.model.eb2_accel_head.parameters())
    opt = torch.optim.AdamW(trainable, lr=1e-4, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=300, eta_min=1e-5)
    tokenizer = policy.model.vlm_with_expert.processor.tokenizer

    policy.eval()
    data_iter = iter(train_loader)
    t0 = time.time()
    losses = []
    for step in range(1, 301):
        try:
            raw = next(data_iter)
        except StopIteration:
            data_iter = iter(train_loader)
            raw = next(data_iter)
        b = prepare_libero_batch(raw, tasks_list, tokenizer, meta.stats, device)
        opt.zero_grad(set_to_none=True)
        images, img_masks = policy.prepare_images(b)
        state = policy.prepare_state(b)
        loss, info = eb2_smolvla_loss(
            policy.model,
            images,
            img_masks,
            b["observation.language.tokens"],
            b["observation.language.attention_mask"],
            state,
            b["action"],
            action_is_pad=b.get("action_is_pad"),
            first_order_dims=(6,),
            enable_curvature=True,
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        opt.step()
        sched.step()
        losses.append(info["loss_a"])
        if step % 50 == 0 or step == 1:
            wnorm = float(policy.model.eb2_accel_head.proj.weight.norm().item())
            print(f"[Spatial Frozen-Backbone EB2] step {step}/300 ({time.time()-t0:.1f}s) | loss_a={np.mean(losses[-20:]):.5f} | head_norm={wnorm:.4f}", flush=True)

    torch.save(policy.state_dict(), "checkpoints/smol_spatial_eb2.pt")
    print("Saved refreshed frozen-backbone checkpoints/smol_spatial_eb2.pt", flush=True)

    # Evaluate 3-seed LIBERO-Spatial N=1 (and N=2) on identical seed protocol
    p_base = build_policy(False, "baseline", "checkpoints/smol_spatial_base.pt", device)
    guide_lib = ChunkProximalGuide(horizon=16, smooth_alpha=0.5, anchor_beta=2.0, anchor_len=4, first_order_dims=(6,), blend=0.5)

    ms_path = "results/multiseed_icml_stats.json"
    with open(ms_path, "r") as f:
        ms = json.load(f)

    if "libero_spatial" not in ms["suites"]:
        ms["suites"]["libero_spatial"] = {}

    for n_s in [1, 2]:
        n_key = f"N={n_s}"
        if n_key not in ms["suites"]["libero_spatial"]:
            ms["suites"]["libero_spatial"][n_key] = {}
        for m_label, pol, m_arg, g_arg in [
            ("baseline", p_base, "baseline", None),
            ("chunk_guide", p_base, "chunk_guide", guide_lib),
            ("eb2", policy, "eb2", guide_lib),
        ]:
            if m_label in ms["suites"]["libero_spatial"][n_key] and m_label != "eb2":
                continue
            rows = [eval_libero_seeded(pol, suite, meta.stats, device, m_arg, n_s, g_arg, s) for s in [0, 1, 2]]
            summ = summarize_seeds(rows)
            ms["suites"]["libero_spatial"][n_key][m_label] = summ
            print(f"[libero_spatial {n_key} {m_label}] SR={summ['sr_mean']*100:.1f}+/-{summ['sr_std']*100:.1f}% | d2={summ['arm_d2_mean']:.6f}", flush=True)

    with open(ms_path, "w") as f:
        json.dump(ms, f, indent=2)
    print(f"Updated {ms_path} with frozen-backbone LIBERO-Spatial 3-seed results!", flush=True)


if __name__ == "__main__":
    main()
