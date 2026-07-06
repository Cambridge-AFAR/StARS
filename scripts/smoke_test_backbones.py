#!/usr/bin/env python3
"""Fast construction/forward-pass checks for every supported backbone."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import torch

from stars.manners import core as manners
from stars.socnav import core as socnav


MANNERS_BACKBONES = ["mlp", "dcnv2", "resmlp", "fttransformer", "grace_ae"]
SOCNAV_BACKBONES = ["gcn", "gat", "graphsage", "gin", "rgcn", "ggnn"]


def test_manners_backbones() -> None:
    torch.manual_seed(0)
    cats = torch.tensor(
        [
            [0, 1],
            [1, 2],
            [2, 3],
            [3, 0],
        ],
        dtype=torch.long,
    )
    nums = torch.randn(4, 5)
    cat_vocab_sizes = [3, 3]

    for name in MANNERS_BACKBONES:
        cf = manners.CFConfig(backbone_name=name)
        if name == "mlp":
            cf.mlp_hidden = [32, 16]
        if name == "dcnv2":
            cf.dcn_deep_hidden = [32, 16]
        if name == "resmlp":
            cf.resmlp_blocks = 2
            cf.resmlp_hidden = 32
        if name == "fttransformer":
            cf.ft_d_token = 32
            cf.ft_n_layers = 2
            cf.ft_n_heads = 4
            cf.ft_d_ff = 64
        if name == "grace_ae":
            cf.grace_ae_hidden = [32, 16]
            cf.grace_ae_latent_dim = 16

        model = manners.build_backbone(
            name,
            n_num=nums.shape[1],
            cat_vocab_sizes=cat_vocab_sizes,
            cf=cf,
            out_dim=8,
        )
        model.eval()
        with torch.no_grad():
            out = model(cats, nums)
        assert out.shape == (4, 8), (name, out.shape)
        assert torch.isfinite(out).all(), name
        print(f"[OK] Manners backbone: {name}")


def synthetic_socnav_batch():
    x = torch.randn(6, socnav.NODE_FEAT_DIM)
    t = torch.tensor(
        [
            socnav.TYPE2ID["robot"],
            socnav.TYPE2ID["human"],
            socnav.TYPE2ID["object"],
            socnav.TYPE2ID["robot"],
            socnav.TYPE2ID["human"],
            socnav.TYPE2ID["object"],
        ],
        dtype=torch.long,
    )
    edge_index = torch.tensor(
        [
            [0, 1, 1, 2, 3, 4, 4, 5],
            [1, 0, 2, 1, 4, 3, 5, 4],
        ],
        dtype=torch.long,
    )
    ptr = torch.tensor([0, 3, 6], dtype=torch.long)
    edge_type = torch.tensor([0, 1, 2, 3, 0, 1, 2, 3], dtype=torch.long)
    return x, edge_index, t, ptr, edge_type


def test_socnav_backbones() -> None:
    torch.manual_seed(0)
    x, edge_index, node_type, ptr, edge_type = synthetic_socnav_batch()
    n_rels = 4

    for name in SOCNAV_BACKBONES:
        cfg = socnav.RunConfig(backbone=name)
        cfg.hidden = 32
        cfg.layers = 2
        cfg.enc_out_dim = 8
        cfg.type_emb_dim = 4
        cfg.gat_heads = 2
        cfg.gat_heads_last = 2
        cfg.ggnn_steps = 2

        encoder = socnav.build_backbone(
            cfg,
            n_rels_global=n_rels if socnav.backbone_requires_edge_types(name) else 0,
        )
        encoder.eval()
        with torch.no_grad():
            if socnav.backbone_requires_edge_types(name):
                out = encoder(x, edge_index, node_type, ptr, edge_type)
            else:
                out = encoder(x, edge_index, node_type, ptr)
        assert out.shape == (2, 8), (name, out.shape)
        assert torch.isfinite(out).all(), name
        print(f"[OK] SocNav backbone: {name}")


def main() -> None:
    test_manners_backbones()
    test_socnav_backbones()
    print("[OK] All backbone smoke tests passed.")


if __name__ == "__main__":
    main()

