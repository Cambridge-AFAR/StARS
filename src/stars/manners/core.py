"""Core MannersDB recommender-system implementation."""

from pathlib import Path

from dataclasses import dataclass

from typing import List, Dict, Optional, Tuple, Callable

import re, glob

import numpy as np

import pandas as pd

import torch

import torch.nn as nn

import torch.nn.functional as F

from torch.utils.data import Dataset, DataLoader

from sklearn.model_selection import KFold

MAINDIR   = Path("./../MannersDBPlus_ProlificIDs")

MAIN_GLOB = str(MAINDIR / "MannersDB (Home) - * - Combined_extracted.csv")

CSV_FEAT  = MAINDIR / "log_info_normalised.csv"

CSV_EXPL  = MAINDIR / "explanations_and_ranks.csv"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

MAX_EXPLV_COLS_DEFAULT = 128

ACTIONS = [
    "Vacuum Cleaning", "Mopping the Floor", "Carry Warm Food", "Carry Cold Food",
    "Carry Drinks", "Carry Small Objects", "Carry Large Objects", "Cleaning",
    "Starting a conversation",
]

ACTION_ALIASES = {
    "Vacuum Cleaning": ["Vacuum Cleaning", "Vaccum Cleaning"],
    "Mopping the Floor": ["Mopping the Floor"],
    "Carry Warm Food": ["Carry Warm Food"],
    "Carry Cold Food": ["Carry Cold Food"],
    "Carry Drinks": ["Carry Drinks"],
    "Carry Small Objects": ["Carry Small Objects", "Carry small objects (plates, toys)"],
    "Carry Large Objects": ["Carry Large Objects", "Carry big objects (tables, chairs)"],
    "Cleaning": ["Cleaning"],
    "Starting a conversation": [
        "Starting a conversation",
        "Cleaning (Picking up stuff) / Starting conversation",
    ],
}

FORBIDDEN_FROM_EXPL = set(sum(ACTION_ALIASES.values(), []))

EXPL_EXTRA_COLS = [
    "human_state", "human_direction", "safety", "robot_direction",
    "working_area", "capability", "proximity", "crowd", "noise",
]

RESULTS_DIR = Path("./Manners-NestedEpochs-Results")

@dataclass
class CFConfig:
    # backbone registry name: "mlp" | "dcnv2" | "resmlp" | "fttransformer"
    backbone_name: str = "fttransformer"

    # Embedding dims (CF)
    k_user: int = 64
    k_item: int = 64
    cat_emb_dim: int = 16

    # ---------- MLP ----------
    mlp_hidden: List[int] = None
    mlp_dropout: float = 0.10

    # ---------- DCNv2 ----------
    dcn_cross_layers: int = 3
    dcn_cross_rank: int = 32
    dcn_deep_hidden: List[int] = None
    dcn_deep_dropout: float = 0.10
    dcn_feature_dropout: float = 0.00
    dcn_use_wide_skip: bool = True

    # ---------- ResMLP ----------
    resmlp_blocks: int = 4
    resmlp_hidden: int = 512
    resmlp_dropout: float = 0.10
    resmlp_feature_dropout: float = 0.00
    resmlp_use_wide_skip: bool = True
    resmlp_pre_norm: bool = True

    # ---------- FT-Transformer ----------
    ft_d_token: int = 128
    ft_n_layers: int = 4
    ft_n_heads: int = 8
    ft_d_ff: int = 256
    ft_attn_dropout: float = 0.10
    ft_ffn_dropout: float = 0.10
    ft_resid_dropout: float = 0.10
    ft_feature_dropout: float = 0.05
    ft_use_cls: bool = True
    ft_use_wide_skip: bool = True

    # ---------- GRACE-inspired AE ----------
    grace_ae_hidden: List[int] = None
    grace_ae_latent_dim: int = 64
    grace_ae_dropout: float = 0.10
    grace_ae_feature_dropout: float = 0.0
    grace_ae_use_wide_skip: bool = True

    # Optim
    batch_size: int = 1024
    lr: float = 1e-3
    weight_decay: float = 1e-6
    grad_clip: float = 1.0

    # Data
    use_explanations: bool = False
    max_explv_cols: Optional[int] = MAX_EXPLV_COLS_DEFAULT
    seed: int = 42

    # Loss / head
    use_uncertainty: bool = False
    enc_as_residual: bool = True

    # Two-stage
    stage1_use_uncertainty: bool = False
    stage1_use_proj: bool = True
    freeze_encoder_warmup_epochs: int = 0

CF = CFConfig(
    backbone_name="fttransformer",
    mlp_hidden=[512, 256],
    dcn_deep_hidden=[256, 128],
)

def set_seed(s=42):
    np.random.seed(s)
    torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)

def fix_action_names(df: pd.DataFrame) -> None:
    repl = {
        "Vaccum Cleaning": "Vacuum Cleaning",
        "Carry small objects (plates, toys)": "Carry Small Objects",
        "Carry big objects (tables, chairs)": "Carry Large Objects",
    }
    rename_cols = {c: repl[c] for c in df.columns if c in repl}
    if rename_cols:
        df.rename(columns=rename_cols, inplace=True)

def load_all_combined_files() -> pd.DataFrame:
    paths = sorted(glob.glob(MAIN_GLOB))
    if not paths:
        raise FileNotFoundError(f"No Combined_extracted files found with glob: {MAIN_GLOB}")
    dfs = []
    for p in paths:
        df = pd.read_csv(p)
        fix_action_names(df)
        if "PROLIFIC_PID" not in df.columns:
            raise ValueError(f"Missing PROLIFIC_PID in {p}")
        if "IMAGE_ID" not in df.columns:
            raise ValueError(f"Missing IMAGE_ID in {p}")
        df["source_file"] = Path(p).name
        dfs.append(df)
    return pd.concat(dfs, axis=0, ignore_index=True)

def normalize_image_id_to_stampkey(s: str) -> Optional[str]:
    if not isinstance(s, str) or not s.strip():
        return None
    m = re.match(r"^(.*?)(_)?(\d+)$", s.strip())
    if not m:
        parts = s.strip().split("_")
        if parts and parts[-1].isdigit():
            num = int(parts[-1])
            return "_".join(parts[:-1] + [f"{num:04d}"])
        return s.strip()
    prefix = m.group(1)
    num    = int(m.group(3))
    if not prefix.endswith("_"):
        prefix = prefix + "_"
    return f"{prefix}{num:04d}"

def resolve_expl_path(primary: Path) -> Path:
    if primary.exists(): return primary
    alt = Path("./explanations_and_ranks.csv")
    if alt.exists(): return alt
    raise FileNotFoundError(f"Could not find explanations_and_ranks.csv at {primary} or {alt}")

def pick_first_29_from_feat(df_feat: pd.DataFrame) -> List[str]:
    cols = list(df_feat.columns)
    if "Stamp" not in cols:
        raise ValueError("log_info_normalised.csv must include a 'Stamp' column.")
    start = cols.index("Stamp") + 1
    feat_cols = cols[start : start + 29]
    if len(feat_cols) < 29:
        print(f"[WARN] feature table has only {len(feat_cols)} columns after 'Stamp' (need 29).")
    return feat_cols

def select_topk_numeric_cols(expl_use: pd.DataFrame, expl_val_cols: List[str], k: Optional[int]) -> List[str]:
    if k is None or len(expl_val_cols) <= k:
        return expl_val_cols
    stats = []
    for c in expl_val_cols:
        s = expl_use[c]
        coverage = s.notna().mean()
        var = float(s.var(skipna=True)) if s.notna().any() else 0.0
        stats.append((c, coverage, var))
    dfstats = pd.DataFrame(stats, columns=["col", "coverage", "var"])
    dfstats = dfstats.sort_values(["coverage", "var"], ascending=[False, False])
    return dfstats["col"].head(k).tolist()

def build_expl_rows(csv_expl_path: Path) -> Tuple[pd.DataFrame, List[str], List[str]]:
    expl = pd.read_csv(csv_expl_path)
    if "Stamp" not in expl.columns:
        raise ValueError("explanations_and_ranks.csv must include 'Stamp' column.")
    forbidden_present = [c for c in expl.columns if c in FORBIDDEN_FROM_EXPL]
    if forbidden_present:
        expl = expl.drop(columns=forbidden_present)

    have_expl_cols = [c for c in EXPL_EXTRA_COLS if c in expl.columns]
    prefixed_cats = [f"expl_{c}" for c in have_expl_cols]

    prefixed_vals: List[str] = []
    if "Reason" in expl.columns:
        start = list(expl.columns).index("Reason") + 1
        tail_cols = list(expl.columns)[start:]
        for c in tail_cols:
            if c in FORBIDDEN_FROM_EXPL:
                continue
            s_num = pd.to_numeric(expl[c], errors="coerce")
            if s_num.notna().mean() >= 0.6:
                newc = f"explv_{c}"
                expl[newc] = s_num
                prefixed_vals.append(newc)
    else:
        print("[WARN] 'Reason' not found; no explv_* auto-detected.")

    out_cols = ["Stamp"] + have_expl_cols + prefixed_vals
    out = expl[out_cols].copy()
    out.rename(columns={"Stamp": "StampKey"}, inplace=True)
    ren = {c: f"expl_{c}" for c in have_expl_cols}
    out.rename(columns=ren, inplace=True)

    out["StampKey"] = out["StampKey"].astype(str)
    out["row_ord_expl"] = out.groupby("StampKey").cumcount()
    return out, prefixed_cats, prefixed_vals

def build_cat_vocabs(expl_df: pd.DataFrame, cat_cols: List[str]) -> Dict[str, Dict[str, int]]:
    vocabs = {}
    for c in cat_cols:
        cats = expl_df[c].astype("category")
        levels = list(cats.cat.categories)
        vocabs[c] = {val: (i + 1) for i, val in enumerate(levels)}  # 1..V ; 0 = PAD/UNK
    return vocabs

def encode_cats(row_df: pd.DataFrame, cat_cols: List[str], vocabs: Dict[str, Dict[str, int]]) -> np.ndarray:
    out = []
    for c in cat_cols:
        m = vocabs.get(c, {})
        vals = row_df[c].astype(str)
        idx = vals.map(lambda v: m.get(v, 0)).astype(np.int64).to_numpy()
        out.append(idx[:, None])
    if not out:
        return np.zeros((row_df.shape[0], 0), dtype=np.int64)
    return np.concatenate(out, axis=1)

def build_numeric_arrays(df: pd.DataFrame, num_cols: List[str], fit_stats: Optional[Tuple[np.ndarray, np.ndarray]]=None):
    if not num_cols:
        n = df.shape[0]
        X = np.zeros((n, 0), dtype=np.float32)
        if fit_stats is None:
            mean = np.array([], dtype=np.float32)
            std  = np.array([], dtype=np.float32)
        else:
            mean, std = fit_stats
        return X, (mean, std)

    X = df[num_cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float32)
    if fit_stats is None:
        with np.errstate(invalid="ignore"):
            mean = np.nanmean(X, axis=0)
            std  = np.nanstd(X, axis=0)
        std[~np.isfinite(std)] = 1.0
        std[std == 0] = 1.0
        mean[~np.isfinite(mean)] = 0.0
    else:
        mean, std = fit_stats

    inds = np.where(np.isnan(X))
    if inds[0].size > 0:
        X[inds] = np.take(mean, inds[1])
    X = (X - mean) / std
    return X, (mean, std)

BACKBONES: Dict[str, Callable[..., nn.Module]] = {}

def register_backbone(name: str):
    def deco(fn: Callable[..., nn.Module]):
        if name in BACKBONES:
            raise KeyError(f"Backbone already registered: {name}")
        BACKBONES[name] = fn
        return fn
    return deco

def build_backbone(name: str, *, n_num: int, cat_vocab_sizes: List[int], cf: CFConfig, out_dim: int) -> nn.Module:
    if name not in BACKBONES:
        raise KeyError(f"Unknown backbone '{name}'. Available: {list(BACKBONES.keys())}")
    return BACKBONES[name](n_num=n_num, cat_vocab_sizes=cat_vocab_sizes, cf=cf, out_dim=out_dim)

class RowEncoderMLP(nn.Module):
    def __init__(self, n_num: int, cat_vocab_sizes: List[int], cat_emb_dim: int,
                 hidden: Tuple[int, ...], dropout: float, out_dim: int, normalize_out: bool = True):
        super().__init__()
        self.embs = nn.ModuleList([nn.Embedding(v + 1, cat_emb_dim, padding_idx=0) for v in cat_vocab_sizes])
        d_in = int(n_num + cat_emb_dim * len(cat_vocab_sizes))

        layers = []
        last = d_in
        for h in hidden:
            layers += [nn.Linear(last, int(h)), nn.GELU(), nn.Dropout(dropout)]
            last = int(h)
        layers += [nn.Linear(last, out_dim)]
        self.mlp = nn.Sequential(*layers)
        self.normalize_out = bool(normalize_out)

    def forward(self, cats: torch.Tensor, nums: torch.Tensor) -> torch.Tensor:
        if len(self.embs) > 0:
            cat_vec = torch.cat([emb(cats[:, j]) for j, emb in enumerate(self.embs)], dim=-1)
        else:
            cat_vec = torch.zeros((nums.size(0), 0), device=nums.device, dtype=torch.float32)
        x = torch.cat([nums, cat_vec], dim=-1)
        z = self.mlp(x)
        return F.normalize(z, dim=-1) if self.normalize_out else z

@register_backbone("mlp")
def build_mlp_backbone(*, n_num: int, cat_vocab_sizes: List[int], cf: CFConfig, out_dim: int) -> nn.Module:
    hidden = tuple(int(x) for x in (cf.mlp_hidden or []) if int(x) > 0)
    if len(hidden) == 0:
        hidden = (256, 128)
    return RowEncoderMLP(
        n_num=n_num,
        cat_vocab_sizes=cat_vocab_sizes,
        cat_emb_dim=int(cf.cat_emb_dim),
        hidden=hidden,
        dropout=float(cf.mlp_dropout),
        out_dim=int(out_dim),
        normalize_out=True,
    )

class CrossLayerLowRank(nn.Module):
    def __init__(self, d: int, rank: int):
        super().__init__()
        self.V = nn.Linear(d, rank, bias=False)
        self.U = nn.Linear(rank, d, bias=False)
        self.b = nn.Parameter(torch.zeros(d))
        nn.init.normal_(self.V.weight, std=0.02)
        nn.init.normal_(self.U.weight, std=0.02)

    def forward(self, x0: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        return x + x0 * self.U(self.V(x)) + self.b

class DCNv2Backbone(nn.Module):
    def __init__(
        self,
        d_in: int,
        out_dim: int,
        cross_layers: int = 3,
        cross_rank: int = 32,
        deep_hidden: Tuple[int, ...] = (256, 256),
        deep_dropout: float = 0.10,
        feature_dropout: float = 0.0,
        use_wide_skip: bool = True,
    ):
        super().__init__()
        self.feature_dropout = float(feature_dropout)
        self.in_ln = nn.LayerNorm(d_in)
        self.cross = nn.ModuleList([CrossLayerLowRank(d_in, cross_rank) for _ in range(cross_layers)])

        deep = []
        last = d_in
        for h in deep_hidden:
            deep += [nn.LayerNorm(last), nn.Linear(last, int(h)), nn.GELU(), nn.Dropout(deep_dropout)]
            last = int(h)
        self.deep = nn.Sequential(*deep) if deep else nn.Identity()
        self.deep_out_dim = last if deep_hidden else d_in

        self.fuse_ln = nn.LayerNorm(d_in + self.deep_out_dim)
        self.fuse = nn.Linear(d_in + self.deep_out_dim, out_dim)
        self.skip = nn.Linear(d_in, out_dim, bias=False) if use_wide_skip else None

    def _apply_feature_dropout(self, x: torch.Tensor) -> torch.Tensor:
        if (not self.training) or self.feature_dropout <= 0.0:
            return x
        keep = (torch.rand_like(x) > self.feature_dropout).float()
        return x * keep

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_raw = self._apply_feature_dropout(x)
        x0 = self.in_ln(x_raw)

        xc = x0
        for layer in self.cross:
            xc = layer(x0, xc)

        xd = self.deep(x0)
        z = torch.cat([xc, xd], dim=-1)
        z = self.fuse_ln(z)
        out = self.fuse(z)
        if self.skip is not None:
            out = out + self.skip(x_raw)
        return out

class RowEncoderDCNv2(nn.Module):
    def __init__(
        self,
        n_num: int,
        cat_vocab_sizes: List[int],
        cat_emb_dim: int,
        out_dim: int,
        cross_layers: int,
        cross_rank: int,
        deep_hidden: Tuple[int, ...],
        deep_dropout: float,
        feature_dropout: float,
        use_wide_skip: bool,
        normalize_out: bool = True,
    ):
        super().__init__()
        self.embs = nn.ModuleList([nn.Embedding(v + 1, cat_emb_dim, padding_idx=0) for v in cat_vocab_sizes])
        d_in = int(n_num + cat_emb_dim * len(cat_vocab_sizes))
        self.backbone = DCNv2Backbone(
            d_in=d_in,
            out_dim=out_dim,
            cross_layers=int(cross_layers),
            cross_rank=int(cross_rank),
            deep_hidden=tuple(int(x) for x in deep_hidden),
            deep_dropout=float(deep_dropout),
            feature_dropout=float(feature_dropout),
            use_wide_skip=bool(use_wide_skip),
        )
        self.normalize_out = bool(normalize_out)

    def forward(self, cats: torch.Tensor, nums: torch.Tensor) -> torch.Tensor:
        if len(self.embs) > 0:
            cat_vec = torch.cat([emb(cats[:, j]) for j, emb in enumerate(self.embs)], dim=-1)
        else:
            cat_vec = torch.zeros((nums.size(0), 0), device=nums.device, dtype=torch.float32)
        x = torch.cat([nums, cat_vec], dim=-1)
        z = self.backbone(x)
        return F.normalize(z, dim=-1) if self.normalize_out else z

@register_backbone("dcnv2")
def build_dcnv2_backbone(*, n_num: int, cat_vocab_sizes: List[int], cf: CFConfig, out_dim: int) -> nn.Module:
    deep_hidden = tuple(int(x) for x in (cf.dcn_deep_hidden or []) if int(x) > 0)
    return RowEncoderDCNv2(
        n_num=n_num,
        cat_vocab_sizes=cat_vocab_sizes,
        cat_emb_dim=int(cf.cat_emb_dim),
        out_dim=int(out_dim),
        cross_layers=int(cf.dcn_cross_layers),
        cross_rank=int(cf.dcn_cross_rank),
        deep_hidden=deep_hidden,
        deep_dropout=float(cf.dcn_deep_dropout),
        feature_dropout=float(cf.dcn_feature_dropout),
        use_wide_skip=bool(cf.dcn_use_wide_skip),
        normalize_out=True,
    )

class ResMLPBlock(nn.Module):
    def __init__(self, d: int, hidden: int, pdrop: float = 0.10, pre_norm: bool = True):
        super().__init__()
        self.pre_norm = bool(pre_norm)
        self.ln = nn.LayerNorm(d)
        self.fc1 = nn.Linear(d, hidden)
        self.fc2 = nn.Linear(hidden, d)
        self.drop = nn.Dropout(pdrop)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.ln(x) if self.pre_norm else x
        h = self.fc1(h)
        h = F.gelu(h)
        h = self.drop(h)
        h = self.fc2(h)
        h = self.drop(h)
        y = x + h
        if not self.pre_norm:
            y = self.ln(y)
        return y

class ResMLPBackbone(nn.Module):
    def __init__(
        self,
        d_in: int,
        out_dim: int,
        blocks: int = 4,
        hidden: int = 512,
        dropout: float = 0.10,
        feature_dropout: float = 0.0,
        use_wide_skip: bool = True,
        pre_norm: bool = True,
    ):
        super().__init__()
        self.feature_dropout = float(feature_dropout)
        self.in_ln = nn.LayerNorm(d_in)
        self.blocks = nn.ModuleList([ResMLPBlock(d_in, int(hidden), pdrop=float(dropout), pre_norm=pre_norm) for _ in range(int(blocks))])
        self.out_ln = nn.LayerNorm(d_in)
        self.proj = nn.Linear(d_in, out_dim)
        self.skip = nn.Linear(d_in, out_dim, bias=False) if use_wide_skip else None

    def _apply_feature_dropout(self, x: torch.Tensor) -> torch.Tensor:
        if (not self.training) or self.feature_dropout <= 0.0:
            return x
        keep = (torch.rand_like(x) > self.feature_dropout).float()
        return x * keep

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_raw = x
        x = self._apply_feature_dropout(x)
        x = self.in_ln(x)
        for blk in self.blocks:
            x = blk(x)
        x = self.out_ln(x)
        out = self.proj(x)
        if self.skip is not None:
            out = out + self.skip(x_raw)
        return out

class RowEncoderResMLP(nn.Module):
    def __init__(
        self,
        n_num: int,
        cat_vocab_sizes: List[int],
        cat_emb_dim: int,
        out_dim: int,
        blocks: int,
        hidden: int,
        dropout: float,
        feature_dropout: float,
        use_wide_skip: bool,
        pre_norm: bool,
        normalize_out: bool = True,
    ):
        super().__init__()
        self.embs = nn.ModuleList([nn.Embedding(v + 1, cat_emb_dim, padding_idx=0) for v in cat_vocab_sizes])
        d_in = int(n_num + cat_emb_dim * len(cat_vocab_sizes))
        self.backbone = ResMLPBackbone(
            d_in=d_in,
            out_dim=out_dim,
            blocks=int(blocks),
            hidden=int(hidden),
            dropout=float(dropout),
            feature_dropout=float(feature_dropout),
            use_wide_skip=bool(use_wide_skip),
            pre_norm=bool(pre_norm),
        )
        self.normalize_out = bool(normalize_out)

    def forward(self, cats: torch.Tensor, nums: torch.Tensor) -> torch.Tensor:
        if len(self.embs) > 0:
            cat_vec = torch.cat([emb(cats[:, j]) for j, emb in enumerate(self.embs)], dim=-1)
        else:
            cat_vec = torch.zeros((nums.size(0), 0), device=nums.device, dtype=torch.float32)
        x = torch.cat([nums, cat_vec], dim=-1)
        z = self.backbone(x)
        return F.normalize(z, dim=-1) if self.normalize_out else z

@register_backbone("resmlp")
def build_resmlp_backbone(*, n_num: int, cat_vocab_sizes: List[int], cf: CFConfig, out_dim: int) -> nn.Module:
    return RowEncoderResMLP(
        n_num=n_num,
        cat_vocab_sizes=cat_vocab_sizes,
        cat_emb_dim=int(cf.cat_emb_dim),
        out_dim=int(out_dim),
        blocks=int(cf.resmlp_blocks),
        hidden=int(cf.resmlp_hidden),
        dropout=float(cf.resmlp_dropout),
        feature_dropout=float(cf.resmlp_feature_dropout),
        use_wide_skip=bool(cf.resmlp_use_wide_skip),
        pre_norm=bool(cf.resmlp_pre_norm),
        normalize_out=True,
    )

class FTTransformerBlock(nn.Module):
    def __init__(
        self,
        d_token: int,
        n_heads: int,
        d_ff: int,
        attn_dropout: float,
        ffn_dropout: float,
        resid_dropout: float,
    ):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_token)
        self.attn = nn.MultiheadAttention(
            embed_dim=d_token,
            num_heads=n_heads,
            dropout=attn_dropout,
            batch_first=True,
        )
        self.drop_resid1 = nn.Dropout(resid_dropout)

        self.ln2 = nn.LayerNorm(d_token)
        self.ffn = nn.Sequential(
            nn.Linear(d_token, d_ff),
            nn.GELU(),
            nn.Dropout(ffn_dropout),
            nn.Linear(d_ff, d_token),
        )
        self.drop_resid2 = nn.Dropout(resid_dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, T, D]
        h = self.ln1(x)
        a, _ = self.attn(h, h, h, need_weights=False)
        x = x + self.drop_resid1(a)

        h = self.ln2(x)
        f = self.ffn(h)
        x = x + self.drop_resid2(f)
        return x

class RowEncoderFTTransformer(nn.Module):
    """
    Tokenization:
      - numeric features -> one token per feature: w_i * x_i + b_i
      - categorical features -> one token per cat column (embedding -> projected)
      - optional CLS token
    Pool:
      - CLS pooling if enabled else mean pooling
    Output:
      - Linear(pool) -> out_dim
      - optional wide skip from raw concatenated vector
    """
    def __init__(
        self,
        n_num: int,
        cat_vocab_sizes: List[int],
        out_dim: int,
        d_token: int,
        n_layers: int,
        n_heads: int,
        d_ff: int,
        attn_dropout: float,
        ffn_dropout: float,
        resid_dropout: float,
        feature_dropout: float,
        use_cls: bool,
        use_wide_skip: bool,
        cat_emb_dim: int = 16,
        normalize_out: bool = True,
    ):
        super().__init__()
        self.n_num = int(n_num)
        self.n_cat = int(len(cat_vocab_sizes))
        self.d_token = int(d_token)
        self.use_cls = bool(use_cls)
        self.use_wide_skip = bool(use_wide_skip)
        self.feature_dropout = float(feature_dropout)
        self.normalize_out = bool(normalize_out)

        # numeric tokenization: (x_i * w_i) + b_i, each yields a d_token vector
        if self.n_num > 0:
            self.num_W = nn.Parameter(torch.randn(self.n_num, self.d_token) * 0.02)
            self.num_b = nn.Parameter(torch.zeros(self.n_num, self.d_token))
        else:
            self.num_W = None
            self.num_b = None

        # categorical embeddings -> project to token dim
        self.cat_embs = nn.ModuleList([nn.Embedding(v + 1, cat_emb_dim, padding_idx=0) for v in cat_vocab_sizes])
        self.cat_proj = nn.Linear(cat_emb_dim, self.d_token) if self.n_cat > 0 else None

        # CLS token
        self.cls = nn.Parameter(torch.zeros(1, 1, self.d_token)) if self.use_cls else None
        if self.cls is not None:
            nn.init.normal_(self.cls, std=0.02)

        self.blocks = nn.ModuleList([
            FTTransformerBlock(
                d_token=self.d_token,
                n_heads=int(n_heads),
                d_ff=int(d_ff),
                attn_dropout=float(attn_dropout),
                ffn_dropout=float(ffn_dropout),
                resid_dropout=float(resid_dropout),
            )
            for _ in range(int(n_layers))
        ])
        self.out_ln = nn.LayerNorm(self.d_token)

        # final projection to out_dim (k_item)
        self.head = nn.Linear(self.d_token, int(out_dim))

        # wide skip from raw concatenated vector
        d_in_raw = int(self.n_num + cat_emb_dim * self.n_cat)
        self.skip = nn.Linear(d_in_raw, int(out_dim), bias=False) if self.use_wide_skip else None
        self.cat_emb_dim = int(cat_emb_dim)

    def _apply_feature_dropout(self, x: torch.Tensor) -> torch.Tensor:
        if (not self.training) or self.feature_dropout <= 0.0:
            return x
        keep = (torch.rand_like(x) > self.feature_dropout).float()
        return x * keep

    def forward(self, cats: torch.Tensor, nums: torch.Tensor) -> torch.Tensor:
        # nums: [B, n_num], cats: [B, n_cat]
        B = nums.size(0) if nums is not None else cats.size(0)

        # build raw concatenated for skip
        if self.n_cat > 0:
            cat_vec_raw = torch.cat([emb(cats[:, j]) for j, emb in enumerate(self.cat_embs)], dim=-1)  # [B, n_cat*cat_emb_dim]
        else:
            cat_vec_raw = torch.zeros((B, 0), device=nums.device, dtype=torch.float32)
        if self.n_num > 0:
            nums_in = nums
        else:
            nums_in = torch.zeros((B, 0), device=cats.device, dtype=torch.float32)
        x_raw = torch.cat([nums_in, cat_vec_raw], dim=-1)  # [B, d_in_raw]
        x_raw = self._apply_feature_dropout(x_raw)

        # tokenization: numeric tokens
        tokens = []
        if self.n_num > 0:
            # [B, n_num, 1] * [n_num, d_token] -> [B, n_num, d_token]
            num_tok = nums_in.unsqueeze(-1) * self.num_W.unsqueeze(0) + self.num_b.unsqueeze(0)
            tokens.append(num_tok)

        # categorical tokens
        if self.n_cat > 0:
            cat_emb = torch.stack([emb(cats[:, j]) for j, emb in enumerate(self.cat_embs)], dim=1)  # [B, n_cat, cat_emb_dim]
            cat_tok = self.cat_proj(cat_emb)  # [B, n_cat, d_token]
            tokens.append(cat_tok)

        if len(tokens) == 0:
            # degenerate case: no features
            z = torch.zeros((B, self.d_token), device=cats.device, dtype=torch.float32)
        else:
            x = torch.cat(tokens, dim=1)  # [B, T, d_token]

            if self.use_cls:
                cls = self.cls.expand(B, -1, -1)  # [B,1,d_token]
                x = torch.cat([cls, x], dim=1)

            for blk in self.blocks:
                x = blk(x)

            x = self.out_ln(x)
            if self.use_cls:
                z = x[:, 0, :]  # CLS
            else:
                z = x.mean(dim=1)

        out = self.head(z)
        if self.skip is not None:
            out = out + self.skip(x_raw)
        return F.normalize(out, dim=-1) if self.normalize_out else out

@register_backbone("fttransformer")
def build_fttransformer_backbone(*, n_num: int, cat_vocab_sizes: List[int], cf: CFConfig, out_dim: int) -> nn.Module:
    return RowEncoderFTTransformer(
        n_num=int(n_num),
        cat_vocab_sizes=cat_vocab_sizes,
        out_dim=int(out_dim),
        d_token=int(cf.ft_d_token),
        n_layers=int(cf.ft_n_layers),
        n_heads=int(cf.ft_n_heads),
        d_ff=int(cf.ft_d_ff),
        attn_dropout=float(cf.ft_attn_dropout),
        ffn_dropout=float(cf.ft_ffn_dropout),
        resid_dropout=float(cf.ft_resid_dropout),
        feature_dropout=float(cf.ft_feature_dropout),
        use_cls=bool(cf.ft_use_cls),
        use_wide_skip=bool(cf.ft_use_wide_skip),
        cat_emb_dim=int(cf.cat_emb_dim),
        normalize_out=True,
    )

class MultiTaskRowCFDataset(Dataset):
    def __init__(self, u_idx, i_idx, cats, nums, y_mat):
        self.u = torch.tensor(u_idx, dtype=torch.long)
        self.i = torch.tensor(i_idx, dtype=torch.long)
        self.c = torch.tensor(cats, dtype=torch.long)
        self.x = torch.tensor(nums, dtype=torch.float32)
        self.y = torch.tensor(y_mat, dtype=torch.float32)
        self.m = ~torch.isnan(self.y)

    def __len__(self): return self.y.shape[0]
    def __getitem__(self, k):
        return self.u[k], self.i[k], self.c[k], self.x[k], self.y[k], self.m[k]

class TaskCPHead(nn.Module):
    def __init__(self, dim: int, n_tasks: int):
        super().__init__()
        self.task_E = nn.Embedding(n_tasks, dim)
        nn.init.normal_(self.task_E.weight, std=0.02)

    def forward(self, uv_vec: torch.Tensor, enc_vec: Optional[torch.Tensor] = None) -> torch.Tensor:
        base = uv_vec if enc_vec is None else (uv_vec + enc_vec)
        R = self.task_E.weight.t()
        return base @ R

class UncertaintyWeighter(nn.Module):
    def __init__(self, n_tasks: int):
        super().__init__()
        self.log_vars = nn.Parameter(torch.zeros(n_tasks))

    def loss(self, pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        err2 = (pred - target) ** 2
        w = torch.exp(-self.log_vars)[None, :]
        L = 0.5 * (w * err2) + 0.5 * self.log_vars[None, :]
        return (L * mask).sum() / torch.clamp(mask.sum(), min=1)

def masked_mse(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    return ((pred - target) ** 2 * mask).sum() / torch.clamp(mask.sum(), min=1)

class Stage1EncoderOnly(nn.Module):
    """
    Stage-1 baseline: uses encoder only (no user/item CF) to predict all tasks.
    Options:
      - stage1_use_proj: encoder_out (k_item) -> proj -> k_user (CP dim)
      - CP head uses action embeddings like stage2
    """
    def __init__(self, encoder: nn.Module, k_item: int, k_user: int, n_tasks: int, use_proj: bool = True):
        super().__init__()
        self.encoder = encoder
        self.use_proj = bool(use_proj)
        self.proj = nn.Linear(k_item, k_user, bias=False) if self.use_proj else nn.Identity()
        self.cp = TaskCPHead(dim=k_user if self.use_proj else k_item, n_tasks=n_tasks)
        self.bias = nn.Parameter(torch.zeros(1))

    def forward(self, cats: torch.Tensor, nums: torch.Tensor) -> torch.Tensor:
        z = self.encoder(cats, nums)  # [B, k_item]
        h = self.proj(z)              # [B, k_user] or [B, k_item]
        # feed "h" as uv vector directly (no CF interaction)
        return self.bias + self.cp(h, enc_vec=None)

class MultiTaskHybridCF_CP(nn.Module):
    """
    Stage-2: CF (user/item) + encoder + CP head
    """
    def __init__(
        self,
        n_users: int,
        n_items: int,
        encoder: nn.Module,
        k_user: int,
        k_item: int,
        n_tasks: int,
        enc_as_residual: bool = True,
    ):
        super().__init__()
        self.enc_as_residual = bool(enc_as_residual)

        self.user = nn.Embedding(n_users, k_user)
        self.item = nn.Embedding(n_items, k_item)
        self.bu   = nn.Embedding(n_users, 1)
        self.bi   = nn.Embedding(n_items, 1)
        nn.init.normal_(self.user.weight, 0, 0.05)
        nn.init.normal_(self.item.weight, 0, 0.05)
        nn.init.zeros_(self.bu.weight); nn.init.zeros_(self.bi.weight)

        self.enc = encoder
        self.proj = nn.Linear(k_item, k_user, bias=False)
        self.item_proj = nn.Identity() if k_item == k_user else nn.Linear(k_item, k_user, bias=False)

        self.cp = TaskCPHead(dim=k_user, n_tasks=n_tasks)
        self.global_bias = nn.Parameter(torch.zeros(1))

    def forward(self, u, i, cats, nums):
        pu = self.user(u)
        qi = self.item(i)
        enc = self.enc(cats, nums)
        h = self.proj(enc)

        qi_u = self.item_proj(qi)
        v = h + qi_u
        uv = pu * v

        bias = self.global_bias + self.bu(u) + self.bi(i)
        enc_res = h if self.enc_as_residual else None
        scores = self.cp(uv, enc_res)
        return bias + scores

def _pearsonr_torch(x: torch.Tensor, y: torch.Tensor) -> float:
    if x.numel() < 2 or y.numel() < 2:
        return float("nan")
    x = x - x.mean()
    y = y - y.mean()
    denom = x.norm() * y.norm()
    if denom.item() == 0.0:
        return float("nan")
    return float(((x @ y) / denom).item())

def _ccc_torch(x: torch.Tensor, y: torch.Tensor) -> float:
    if x.numel() < 2:
        return float("nan")
    mx, my = x.mean(), y.mean()
    vx = x.var(unbiased=False)
    vy = y.var(unbiased=False)
    cov = ((x - mx) * (y - my)).mean()
    denom = vx + vy + (mx - my) ** 2
    if denom.item() == 0.0:
        return float("nan")
    return float((2.0 * cov / denom).item())

def compute_task_stats(y: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    mu = np.nanmean(y, axis=0)
    sd = np.nanstd(y, axis=0)
    sd[~np.isfinite(sd)] = 1.0
    sd[sd < 1e-6] = 1.0
    mu[~np.isfinite(mu)] = 0.0
    return mu.astype(np.float32), sd.astype(np.float32)

def z_transform(y: np.ndarray, mu: np.ndarray, sd: np.ndarray) -> np.ndarray:
    return (y - mu[None, :]) / sd[None, :]

def inv_z_transform(yz: torch.Tensor, mu: torch.Tensor, sd: torch.Tensor) -> torch.Tensor:
    return yz * sd[None, :] + mu[None, :]

def macro_scores_from_preds(P: torch.Tensor, Y: torch.Tensor, M: torch.Tensor, action_cols: List[str]) -> Dict[str, float]:
    # P,Y: [N,T] in original scale; M: [N,T] bool
    rmses, maes, pears, cccs = [], [], [], []
    for t in range(len(action_cols)):
        mt = M[:, t]
        if mt.sum() == 0:
            continue
        ft = torch.isfinite(P[:, t]) & torch.isfinite(Y[:, t]) & mt
        if ft.sum() < 2:
            continue
        p_t = P[ft, t]
        y_t = Y[ft, t]
        e = p_t - y_t
        rmse = torch.sqrt((e**2).mean()).item()
        mae  = e.abs().mean().item()
        r    = _pearsonr_torch(p_t, y_t)
        ccc  = _ccc_torch(p_t, y_t)
        if np.isfinite(rmse): rmses.append(rmse)
        if np.isfinite(mae):  maes.append(mae)
        if np.isfinite(r):    pears.append(r)
        if np.isfinite(ccc):  cccs.append(ccc)

    return {
        "RMSE_macro": float(np.mean(rmses)) if rmses else float("inf"),
        "MAE_macro":  float(np.mean(maes))  if maes  else float("inf"),
        "PearsonR_macro": float(np.mean(pears)) if pears else float("nan"),
        "CCC_macro":      float(np.mean(cccs))  if cccs  else float("nan"),
    }

def select_better(metric: str, new: float, best: float) -> bool:
    if metric in ("RMSE_macro", "MAE_macro"):
        return new < best
    return new > best

def prepare_multitask_arrays(
    tr_df: pd.DataFrame,
    te_df: pd.DataFrame,
    df_joined: pd.DataFrame,
    cat_cols: List[str],
    num_cols: List[str],
    vocabs: Dict[str, Dict[str, int]],
    action_cols: List[str],
):
    missing_tr = [a for a in action_cols if a not in tr_df.columns]
    missing_te = [a for a in action_cols if a not in te_df.columns]
    if missing_tr or missing_te:
        raise KeyError(f"Targets missing. tr missing={missing_tr}, te missing={missing_te}")

    both = pd.concat([tr_df[["PROLIFIC_PID","StampKey"]],
                      te_df[["PROLIFIC_PID","StampKey"]]], axis=0, ignore_index=True)

    ucat = both["PROLIFIC_PID"].astype(str).astype("category")
    icat = both["StampKey"].astype(str).astype("category")
    n_users = int(ucat.cat.categories.size)
    n_items = int(icat.cat.categories.size)

    u_tr = ucat.cat.codes.iloc[:len(tr_df)].to_numpy()
    i_tr = icat.cat.codes.iloc[:len(tr_df)].to_numpy()
    u_te = ucat.cat.codes.iloc[len(tr_df):].to_numpy()
    i_te = icat.cat.codes.iloc[len(tr_df):].to_numpy()

    y_tr = tr_df[action_cols].to_numpy(dtype=np.float32)
    y_te = te_df[action_cols].to_numpy(dtype=np.float32)

    right_cols = ["PROLIFIC_PID", "StampKey"] + cat_cols + num_cols

    def pick_rows(left_pairs: pd.DataFrame) -> pd.DataFrame:
        return left_pairs.merge(
            df_joined[right_cols],
            on=["PROLIFIC_PID", "StampKey"],
            how="left",
            validate="m:1",
        )

    tr_full = pick_rows(tr_df[["PROLIFIC_PID","StampKey"]])
    te_full = pick_rows(te_df[["PROLIFIC_PID","StampKey"]])

    tr_cats = encode_cats(tr_full, cat_cols, vocabs)
    te_cats = encode_cats(te_full, cat_cols, vocabs)
    tr_nums, stats = build_numeric_arrays(tr_full, num_cols, fit_stats=None)
    te_nums, _     = build_numeric_arrays(te_full, num_cols, fit_stats=stats)

    return (u_tr, i_tr, tr_cats, tr_nums, y_tr), (u_te, i_te, te_cats, te_nums, y_te), n_users, n_items

def train_stage1(
    cf: CFConfig,
    encoder: nn.Module,
    train_loader: DataLoader,
    n_tasks: int,
    epochs: int,
    use_uncertainty: bool,
    use_proj: bool,
) -> Tuple[Stage1EncoderOnly, Optional[UncertaintyWeighter]]:
    model = Stage1EncoderOnly(
        encoder=encoder,
        k_item=int(cf.k_item),
        k_user=int(cf.k_user),
        n_tasks=n_tasks,
        use_proj=use_proj,
    ).to(DEVICE)

    opt = torch.optim.AdamW(model.parameters(), lr=cf.lr, weight_decay=cf.weight_decay)
    unw = UncertaintyWeighter(n_tasks=n_tasks).to(DEVICE) if use_uncertainty else None

    for _ in range(int(epochs)):
        model.train()
        for _, _, c, x, yz, m in train_loader:
            c, x, yz, m = c.to(DEVICE), x.to(DEVICE), yz.to(DEVICE), m.to(DEVICE)
            pz = model(c, x)
            loss = unw.loss(pz, yz, m) if unw is not None else masked_mse(pz, yz, m)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), cf.grad_clip)
            opt.step()

    return model, unw

def train_stage2(
    cf: CFConfig,
    encoder: nn.Module,
    n_users: int,
    n_items: int,
    n_tasks: int,
    train_loader: DataLoader,
    epochs: int,
    use_uncertainty: bool,
    freeze_encoder_warmup_epochs: int,
) -> Tuple[MultiTaskHybridCF_CP, Optional[UncertaintyWeighter]]:
    model = MultiTaskHybridCF_CP(
        n_users=n_users,
        n_items=n_items,
        encoder=encoder,
        k_user=int(cf.k_user),
        k_item=int(cf.k_item),
        n_tasks=n_tasks,
        enc_as_residual=cf.enc_as_residual,
    ).to(DEVICE)

    opt = torch.optim.AdamW(model.parameters(), lr=cf.lr, weight_decay=cf.weight_decay)
    unw = UncertaintyWeighter(n_tasks=n_tasks).to(DEVICE) if use_uncertainty else None

    for ep in range(1, int(epochs) + 1):
        model.train()

        freeze = (ep <= int(freeze_encoder_warmup_epochs))
        for p in model.enc.parameters():
            p.requires_grad = (not freeze)

        for u, i, c, x, yz, m in train_loader:
            u, i, c, x, yz, m = u.to(DEVICE), i.to(DEVICE), c.to(DEVICE), x.to(DEVICE), yz.to(DEVICE), m.to(DEVICE)
            pz = model(u, i, c, x)
            loss = unw.loss(pz, yz, m) if unw is not None else masked_mse(pz, yz, m)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), cf.grad_clip)
            opt.step()

    return model, unw

def eval_stage1(
    model: Stage1EncoderOnly,
    loader: DataLoader,
    mu_t: torch.Tensor,
    sd_t: torch.Tensor,
    action_cols: List[str],
) -> Dict[str, float]:
    model.eval()
    PZ=[]; YZ=[]; M=[]
    with torch.no_grad():
        for _, _, c, x, yz, m in loader:
            PZ.append(model(c.to(DEVICE), x.to(DEVICE)).cpu())
            YZ.append(yz); M.append(m)
    PZ, YZ, M = torch.cat(PZ), torch.cat(YZ), torch.cat(M).bool()
    P = inv_z_transform(PZ, mu_t, sd_t)
    Y = inv_z_transform(YZ, mu_t, sd_t)
    return macro_scores_from_preds(P, Y, M, action_cols)

def eval_stage2(
    model: MultiTaskHybridCF_CP,
    loader: DataLoader,
    mu_t: torch.Tensor,
    sd_t: torch.Tensor,
    action_cols: List[str],
) -> Dict[str, float]:
    model.eval()
    PZ=[]; YZ=[]; M=[]
    with torch.no_grad():
        for u, i, c, x, yz, m in loader:
            PZ.append(model(u.to(DEVICE), i.to(DEVICE), c.to(DEVICE), x.to(DEVICE)).cpu())
            YZ.append(yz); M.append(m)
    PZ, YZ, M = torch.cat(PZ), torch.cat(YZ), torch.cat(M).bool()
    P = inv_z_transform(PZ, mu_t, sd_t)
    Y = inv_z_transform(YZ, mu_t, sd_t)
    return macro_scores_from_preds(P, Y, M, action_cols)

def run_inner_cv_epoch_grid(
    cf: CFConfig,
    df_train_subset: pd.DataFrame,     # subset of OUTER train pool (after used_frac sampling)
    df_joined: pd.DataFrame,
    cat_cols: List[str],
    num_cols: List[str],
    vocabs: Dict[str, Dict[str,int]],
    action_cols: List[str],
    inner_splits: int,
    epoch_grid: List[Tuple[int, int]], # (stage1_epochs, stage2_epochs)
    select_metric: str,
) -> Tuple[Tuple[int,int], pd.DataFrame]:
    """
    Returns:
      best_pair, log_df with per-(pair, inner_fold) scores (stage2 macro metric)
    """
    kf = KFold(n_splits=int(inner_splits), shuffle=True, random_state=cf.seed + 123)
    idx_all = np.arange(len(df_train_subset))

    logs = []
    best_pair = epoch_grid[0]
    best_score = float("inf") if select_metric in ("RMSE_macro","MAE_macro") else -float("inf")

    for (e1, e2) in epoch_grid:
        fold_scores = []
        for inner_fold, (tr_idx, va_idx) in enumerate(kf.split(idx_all)):
            tr_df = df_train_subset.iloc[tr_idx].reset_index(drop=True)
            va_df = df_train_subset.iloc[va_idx].reset_index(drop=True)

            (u_tr,i_tr,tr_c,tr_x,y_tr), (u_va,i_va,va_c,va_x,y_va), n_users, n_items = \
                prepare_multitask_arrays(tr_df, va_df, df_joined, cat_cols, num_cols, vocabs, action_cols)

            mu, sd = compute_task_stats(y_tr)
            y_tr_z = z_transform(y_tr, mu, sd)
            y_va_z = z_transform(y_va, mu, sd)

            ds_tr = MultiTaskRowCFDataset(u_tr,i_tr,tr_c,tr_x,y_tr_z)
            ds_va = MultiTaskRowCFDataset(u_va,i_va,va_c,va_x,y_va_z)
            dl_tr = DataLoader(ds_tr, batch_size=cf.batch_size, shuffle=True)
            dl_va = DataLoader(ds_va, batch_size=cf.batch_size, shuffle=False)

            # Build fresh encoder
            encoder = build_backbone(
                cf.backbone_name,
                n_num=len(num_cols),
                cat_vocab_sizes=[len(v) for v in vocabs.values()],
                cf=cf,
                out_dim=int(cf.k_item),
            ).to(DEVICE)

            # Stage-1 pretrain (encoder-only)
            s1_model, _ = train_stage1(
                cf=cf,
                encoder=encoder,
                train_loader=dl_tr,
                n_tasks=len(action_cols),
                epochs=int(e1),
                use_uncertainty=cf.stage1_use_uncertainty,
                use_proj=cf.stage1_use_proj,
            )

            # Stage-2 CF fine-tune: reuse the same encoder weights
            encoder2 = s1_model.encoder  # already trained
            s2_model, _ = train_stage2(
                cf=cf,
                encoder=encoder2,
                n_users=n_users,
                n_items=n_items,
                n_tasks=len(action_cols),
                train_loader=dl_tr,
                epochs=int(e2),
                use_uncertainty=cf.use_uncertainty,
                freeze_encoder_warmup_epochs=cf.freeze_encoder_warmup_epochs,
            )

            mu_t = torch.tensor(mu)
            sd_t = torch.tensor(sd)
            scores = eval_stage2(s2_model, dl_va, mu_t, sd_t, action_cols)
            score = float(scores.get(select_metric, float("inf")))
            fold_scores.append(score)

            logs.append({
                "stage1_epochs": int(e1),
                "stage2_epochs": int(e2),
                "inner_fold": int(inner_fold),
                "select_metric": select_metric,
                "score": score,
                **scores,
            })

        avg_score = float(np.nanmean(fold_scores)) if len(fold_scores) else (float("inf") if select_metric in ("RMSE_macro","MAE_macro") else -float("inf"))
        if np.isfinite(avg_score) and select_better(select_metric, avg_score, best_score):
            best_score = avg_score
            best_pair = (int(e1), int(e2))

    log_df = pd.DataFrame(logs)
    return best_pair, log_df

def train_eval_outer_fold(
    cf: CFConfig,
    tr_df: pd.DataFrame,   # outer-train subset (after used_frac sampling)
    te_df: pd.DataFrame,   # outer-test fold
    df_joined: pd.DataFrame,
    cat_cols: List[str],
    num_cols: List[str],
    vocabs: Dict[str, Dict[str,int]],
    action_cols: List[str],
    best_pair: Tuple[int,int],
    compute_stage1_baseline: bool,
) -> Tuple[Dict, Optional[Dict]]:
    # arrays for outer train/test
    (u_tr,i_tr,tr_c,tr_x,y_tr), (u_te,i_te,te_c,te_x,y_te), n_users, n_items = \
        prepare_multitask_arrays(tr_df, te_df, df_joined, cat_cols, num_cols, vocabs, action_cols)

    mu, sd = compute_task_stats(y_tr)
    y_tr_z = z_transform(y_tr, mu, sd)
    y_te_z = z_transform(y_te, mu, sd)

    ds_tr = MultiTaskRowCFDataset(u_tr,i_tr,tr_c,tr_x,y_tr_z)
    ds_te = MultiTaskRowCFDataset(u_te,i_te,te_c,te_x,y_te_z)
    dl_tr = DataLoader(ds_tr, batch_size=cf.batch_size, shuffle=True)
    dl_te = DataLoader(ds_te, batch_size=cf.batch_size, shuffle=False)

    mu_t = torch.tensor(mu)
    sd_t = torch.tensor(sd)

    e1, e2 = best_pair

    # build fresh encoder for final training
    encoder = build_backbone(
        cf.backbone_name,
        n_num=len(num_cols),
        cat_vocab_sizes=[len(v) for v in vocabs.values()],
        cf=cf,
        out_dim=int(cf.k_item),
    ).to(DEVICE)

    # Stage-1 pretrain
    s1_model, _ = train_stage1(
        cf=cf,
        encoder=encoder,
        train_loader=dl_tr,
        n_tasks=len(action_cols),
        epochs=int(e1),
        use_uncertainty=cf.stage1_use_uncertainty,
        use_proj=cf.stage1_use_proj,
    )

    stage1_scores = None
    if compute_stage1_baseline:
        stage1_scores = eval_stage1(s1_model, dl_te, mu_t, sd_t, action_cols)

    # Stage-2 CF fine-tune
    s2_model, _ = train_stage2(
        cf=cf,
        encoder=s1_model.encoder,
        n_users=n_users,
        n_items=n_items,
        n_tasks=len(action_cols),
        train_loader=dl_tr,
        epochs=int(e2),
        use_uncertainty=cf.use_uncertainty,
        freeze_encoder_warmup_epochs=cf.freeze_encoder_warmup_epochs,
    )
    stage2_scores = eval_stage2(s2_model, dl_te, mu_t, sd_t, action_cols)

    return stage2_scores, stage1_scores

def run_all_nested_epochs(
    cf: CFConfig,
    used_fracs: List[float],
    n_splits_outer: int,
    inner_splits: int,
    epoch_grid: List[Tuple[int,int]],
    compute_stage1_baseline: bool = True,
    select_metric: str = "RMSE_macro",
):
    set_seed(cf.seed)

    # ---- Load ALL Combined_extracted files ----
    df_base = load_all_combined_files()
    df_base["StampKey"] = df_base["IMAGE_ID"].astype(str).map(normalize_image_id_to_stampkey)
    df_base["PROLIFIC_PID"] = df_base["PROLIFIC_PID"].astype(str)
    df_base = df_base.sort_index()
    df_base["row_ord_base"] = df_base.groupby("StampKey").cumcount()

    # ---- 29 scene features ----
    if not Path(CSV_FEAT).exists():
        raise FileNotFoundError(CSV_FEAT)
    feat = pd.read_csv(CSV_FEAT)
    feat_cols_29 = pick_first_29_from_feat(feat)
    feat_use = feat[["Stamp"] + feat_cols_29].copy().rename(columns={"Stamp": "StampKey"})
    feat_use["StampKey"] = feat_use["StampKey"].astype(str)
    df = df_base.merge(feat_use, on="StampKey", how="left")

    # ---- optional: explanations ----
    expl_cat_cols: List[str] = []
    expl_val_cols: List[str] = []
    vocabs: Dict[str, Dict[str,int]] = {}

    if cf.use_explanations:
        csv_expl_path = resolve_expl_path(Path(CSV_EXPL))
        expl_use, expl_cat_cols, expl_val_cols = build_expl_rows(csv_expl_path)
        keep_k = cf.max_explv_cols if (cf.max_explv_cols is None or cf.max_explv_cols >= 0) else None
        expl_val_cols = select_topk_numeric_cols(expl_use, expl_val_cols, keep_k)
        vocabs = build_cat_vocabs(expl_use, expl_cat_cols)

        df = df.merge(
            expl_use[["StampKey", "row_ord_expl"] + expl_cat_cols + expl_val_cols]
                 .rename(columns={"row_ord_expl": "row_ord"}),
            left_on=["StampKey", "row_ord_base"],
            right_on=["StampKey", "row_ord"],
            how="left"
        ).drop(columns=["row_ord"], errors="ignore")

    # ---- numeric targets ----
    targets_present = [t for t in ACTIONS if t in df.columns]
    if not targets_present:
        raise ValueError("No action columns found across Combined_extracted files.")
    for t in targets_present:
        df[t] = pd.to_numeric(df[t], errors="coerce")

    for c in expl_cat_cols:
        if c not in df.columns: df[c] = ""
        df[c] = df[c].astype(str)

    # numeric feature list: 29 scene features + optional expl numeric columns
    num_cols: List[str] = []
    for c in feat_cols_29:
        if c not in df.columns: df[c] = np.nan
        num_cols.append(c)
    if cf.use_explanations:
        for c in expl_val_cols:
            if c not in df.columns: df[c] = np.nan
            num_cols.append(c)

    if not cf.use_explanations:
        vocabs = {}  # no cats
        expl_cat_cols = []

    print(f"[INFO] backbone={cf.backbone_name} | k_user={cf.k_user} k_item={cf.k_item} | tasks={len(targets_present)}")
    print(f"[INFO] used_fracs={used_fracs}")
    print(f"[INFO] epoch_grid={epoch_grid} | inner_splits={inner_splits} | outer_splits={n_splits_outer}")
    print(f"[INFO] select_metric={select_metric} | compute_stage1_baseline={compute_stage1_baseline}")

    # ---- Outer K-fold ----
    kf_outer = KFold(n_splits=int(n_splits_outer), shuffle=True, random_state=cf.seed)
    N = len(df)

    macro_long_rows = []
    epoch_log_rows = []
    stage1_long_rows = []

    for fold_id, (train_idx, test_idx) in enumerate(kf_outer.split(np.arange(N))):
        outer_train_pool = df.iloc[train_idx].reset_index(drop=True)
        outer_test = df.iloc[test_idx].reset_index(drop=True)

        # Save outer test split
        (RESULTS_DIR / "fold_splits").mkdir(parents=True, exist_ok=True)
        outer_test_path = RESULTS_DIR / "fold_splits" / f"outer_test_fold{fold_id}.csv"
        outer_test[["PROLIFIC_PID","StampKey"] + targets_present].to_csv(outer_test_path, index=False)

        rng = np.random.default_rng(cf.seed + 1000 * fold_id)

        for used in used_fracs:
            used = float(used)
            n_pool = len(outer_train_pool)

            if used <= 0.0:
                n_used = 0
                # still log placeholders (no training)
                macro_long_rows.append({
                    "fold": fold_id,
                    "used_frac_trainpool": used,
                    "n_train_used": n_used,
                    "n_train_pool": n_pool,
                    "RMSE_macro_stage2": np.nan,
                    "MAE_macro_stage2": np.nan,
                    "PearsonR_macro_stage2": np.nan,
                    "CCC_macro_stage2": np.nan,
                    "best_stage1_epochs": np.nan,
                    "best_stage2_epochs": np.nan,
                })
                if compute_stage1_baseline:
                    stage1_long_rows.append({
                        "fold": fold_id,
                        "used_frac_trainpool": used,
                        "n_train_used": n_used,
                        "n_train_pool": n_pool,
                        "RMSE_macro_stage1": np.nan,
                        "MAE_macro_stage1": np.nan,
                        "PearsonR_macro_stage1": np.nan,
                        "CCC_macro_stage1": np.nan,
                    })
                continue

            n_used = int(round(used * n_pool))
            n_used = max(2, min(n_used, n_pool))
            subset_idx = rng.choice(n_pool, size=n_used, replace=False)
            df_train_subset = outer_train_pool.iloc[subset_idx].reset_index(drop=True)

            # inner CV grid search over epochs
            best_pair, inner_log_df = run_inner_cv_epoch_grid(
                cf=cf,
                df_train_subset=df_train_subset,
                df_joined=df,
                cat_cols=expl_cat_cols,
                num_cols=num_cols,
                vocabs=vocabs,
                action_cols=targets_present,
                inner_splits=inner_splits,
                epoch_grid=epoch_grid,
                select_metric=select_metric,
            )
            inner_log_df = inner_log_df.copy()
            inner_log_df["fold"] = int(fold_id)
            inner_log_df["used_frac_trainpool"] = used
            inner_log_df["n_train_used"] = n_used
            epoch_log_rows.append(inner_log_df)

            # retrain on full outer-train subset and evaluate on outer test
            stage2_scores, stage1_scores = train_eval_outer_fold(
                cf=cf,
                tr_df=df_train_subset,
                te_df=outer_test,
                df_joined=df,
                cat_cols=expl_cat_cols,
                num_cols=num_cols,
                vocabs=vocabs,
                action_cols=targets_present,
                best_pair=best_pair,
                compute_stage1_baseline=compute_stage1_baseline,
            )

            macro_long_rows.append({
                "fold": fold_id,
                "used_frac_trainpool": used,
                "n_train_used": n_used,
                "n_train_pool": n_pool,
                "RMSE_macro_stage2": stage2_scores["RMSE_macro"],
                "MAE_macro_stage2": stage2_scores["MAE_macro"],
                "PearsonR_macro_stage2": stage2_scores["PearsonR_macro"],
                "CCC_macro_stage2": stage2_scores["CCC_macro"],
                "best_stage1_epochs": int(best_pair[0]),
                "best_stage2_epochs": int(best_pair[1]),
            })

            if compute_stage1_baseline and stage1_scores is not None:
                stage1_long_rows.append({
                    "fold": fold_id,
                    "used_frac_trainpool": used,
                    "n_train_used": n_used,
                    "n_train_pool": n_pool,
                    "RMSE_macro_stage1": stage1_scores["RMSE_macro"],
                    "MAE_macro_stage1": stage1_scores["MAE_macro"],
                    "PearsonR_macro_stage1": stage1_scores["PearsonR_macro"],
                    "CCC_macro_stage1": stage1_scores["CCC_macro"],
                })

            # ---- NEW: compact console includes stage1 + stage2 ----
            s1_rmse = stage1_scores["RMSE_macro"] if (compute_stage1_baseline and stage1_scores is not None) else float("nan")
            s1_r    = stage1_scores["PearsonR_macro"]  if (compute_stage1_baseline and stage1_scores is not None) else float("nan")
            
            print(
                f"[fold={fold_id} used={used:.2f}] backbone={cf.backbone_name} "
                f"epochs=(e1={best_pair[0]}, e2={best_pair[1]}) "
                f"S1_RMSE={s1_rmse:.4f} S1_r={s1_r:.4f} | "
                f"S2_RMSE={stage2_scores['RMSE_macro']:.4f} S2_r={stage2_scores['PearsonR_macro']:.4f}"
            )           
            # print(f"[fold={fold_id} used={used:.2f}] "
            #       f"best=(e1={best_pair[0]}, e2={best_pair[1]}) "
            #       f"stage2_RMSE={stage2_scores['RMSE_macro']:.4f}")

    macro_long = pd.DataFrame(macro_long_rows)
    epoch_log_df = pd.concat(epoch_log_rows, axis=0, ignore_index=True) if len(epoch_log_rows) else pd.DataFrame()
    stage1_long = pd.DataFrame(stage1_long_rows) if len(stage1_long_rows) else pd.DataFrame()

    # aggregate over folds by used_frac
    agg = (macro_long
           .groupby("used_frac_trainpool", as_index=False)
           .agg(
               RMSE_macro_stage2=("RMSE_macro_stage2", "mean"),
               MAE_macro_stage2=("MAE_macro_stage2", "mean"),
               PearsonR_macro_stage2=("PearsonR_macro_stage2", "mean"),
               CCC_macro_stage2=("CCC_macro_stage2", "mean"),
               best_stage1_epochs_mean=("best_stage1_epochs", "mean"),
               best_stage2_epochs_mean=("best_stage2_epochs", "mean"),
               n_train_used_mean=("n_train_used", "mean"),
               n_folds=("fold", "nunique"),
           )
           .sort_values("used_frac_trainpool")
           .reset_index(drop=True))

    return agg, macro_long, epoch_log_df, stage1_long

RESULTS_DIR = Path("./Manners-NestedEpochs-Results-fttransformer")

RESULTS_DIR = Path("./Manners-NestedEpochs-Sweep-Results-fttransformer")

RESULTS_DIR = Path("./Manners-NestedEpochs-Results-dcnv2")

RESULTS_DIR = Path("./Manners-NestedEpochs-Results-resmlp")

RESULTS_DIR = Path("./Manners-NestedEpochs-Results-mlp")

class GraceInspiredAE(nn.Module):
    def __init__(
        self,
        n_num: int,
        cat_vocab_sizes: List[int],
        cat_emb_dim: int,
        out_dim: int,
        enc_hidden: Tuple[int, ...] = (512, 256),
        latent_dim: int = 64,
        dropout: float = 0.10,
        feature_dropout: float = 0.0,
        use_wide_skip: bool = True,
        normalize_out: bool = True,
    ):
        super().__init__()
        self.n_num = int(n_num)
        self.n_cat = int(len(cat_vocab_sizes))
        self.cat_emb_dim = int(cat_emb_dim)
        self.d_in = int(self.n_num + self.cat_emb_dim * self.n_cat)

        self.embs = nn.ModuleList([nn.Embedding(v + 1, self.cat_emb_dim, padding_idx=0) for v in cat_vocab_sizes])

        self.feature_dropout = float(feature_dropout)
        self.use_wide_skip = bool(use_wide_skip)
        self.normalize_out = bool(normalize_out)

        # shared enc/dec with condition token (mode) prepended
        self.cond_emb = nn.Embedding(2, 16)  # mode {0,1} -> 16-d

        enc = []
        last = self.d_in + 16
        for h in enc_hidden:
            enc += [nn.LayerNorm(last), nn.Linear(last, int(h)), nn.GELU(), nn.Dropout(float(dropout))]
            last = int(h)
        enc += [nn.LayerNorm(last), nn.Linear(last, int(latent_dim))]
        self.shared_encoder = nn.Sequential(*enc)

        dec = []
        last = int(latent_dim) + 16
        for h in reversed(enc_hidden):
            dec += [nn.LayerNorm(last), nn.Linear(last, int(h)), nn.GELU(), nn.Dropout(float(dropout))]
            last = int(h)
        dec += [nn.LayerNorm(last), nn.Linear(last, self.d_in)]
        self.shared_decoder = nn.Sequential(*dec)

        self.head = nn.Linear(int(latent_dim), int(out_dim))
        self.skip = nn.Linear(self.d_in, int(out_dim), bias=False) if self.use_wide_skip else None

    def _apply_feature_dropout(self, x: torch.Tensor) -> torch.Tensor:
        if (not self.training) or self.feature_dropout <= 0.0:
            return x
        keep = (torch.rand_like(x) > self.feature_dropout).float()
        return x * keep

    def _build_x_raw(self, cats: torch.Tensor, nums: torch.Tensor) -> torch.Tensor:
        B = nums.size(0) if nums is not None else cats.size(0)

        if self.n_cat > 0:
            cat_vec = torch.cat([emb(cats[:, j]) for j, emb in enumerate(self.embs)], dim=-1)
        else:
            device = nums.device if nums is not None else cats.device
            cat_vec = torch.zeros((B, 0), device=device, dtype=torch.float32)

        if self.n_num > 0:
            nums_in = nums
        else:
            device = cats.device
            nums_in = torch.zeros((B, 0), device=device, dtype=torch.float32)

        return torch.cat([nums_in, cat_vec], dim=-1)  # [B, d_in]

    def encode(self, cats: torch.Tensor, nums: torch.Tensor, mode: int = 0) -> torch.Tensor:
        x_raw = self._build_x_raw(cats, nums)
        x = self._apply_feature_dropout(x_raw)
        c = self.cond_emb(torch.full((x.size(0),), int(mode), device=x.device, dtype=torch.long))
        h = self.shared_encoder(torch.cat([c, x], dim=-1))
        z = self.head(h)
        if self.skip is not None:
            z = z + self.skip(x_raw)
        return F.normalize(z, dim=-1) if self.normalize_out else z

    def reconstruct(self, cats: torch.Tensor, nums: torch.Tensor, mode: int = 0) -> torch.Tensor:
        x_raw = self._build_x_raw(cats, nums)
        x = self._apply_feature_dropout(x_raw)
        c = self.cond_emb(torch.full((x.size(0),), int(mode), device=x.device, dtype=torch.long))
        h = self.shared_encoder(torch.cat([c, x], dim=-1))
        x_hat = self.shared_decoder(torch.cat([c, h], dim=-1))
        return x_hat

    def ae_losses(
        self,
        cats: torch.Tensor,
        nums: torch.Tensor,
        *,
        mode: int = 0,
        alpha: float = 1.0,
        num_weight: float = 1.0,
        cat_weight: float = 1.0,
    ) -> torch.Tensor:
        x_raw = self._build_x_raw(cats, nums)
        x_hat = self.reconstruct(cats, nums, mode=mode)

        d_num = self.n_num
        loss_num = F.mse_loss(x_hat[:, :d_num], x_raw[:, :d_num]) if d_num > 0 else x_hat.new_tensor(0.0)
        loss_cat = (
            F.mse_loss(x_hat[:, d_num:], x_raw[:, d_num:]) if (self.d_in - d_num) > 0 else x_hat.new_tensor(0.0)
        )

        return float(alpha) * (float(num_weight) * loss_num + float(cat_weight) * loss_cat)

    def forward(self, cats: torch.Tensor, nums: torch.Tensor) -> torch.Tensor:
        return self.encode(cats, nums, mode=0)

@register_backbone("grace_ae")
def build_grace_ae_backbone(*, n_num: int, cat_vocab_sizes: List[int], cf: CFConfig, out_dim: int) -> nn.Module:
    enc_hidden = tuple(int(x) for x in (getattr(cf, "grace_ae_hidden", None) or []) if int(x) > 0) or (512, 256)
    latent_dim = int(getattr(cf, "grace_ae_latent_dim", 64))
    dropout = float(getattr(cf, "grace_ae_dropout", 0.10))
    feature_dropout = float(getattr(cf, "grace_ae_feature_dropout", 0.0))
    use_wide_skip = bool(getattr(cf, "grace_ae_use_wide_skip", True))

    return GraceInspiredAE(
        n_num=int(n_num),
        cat_vocab_sizes=cat_vocab_sizes,
        cat_emb_dim=int(cf.cat_emb_dim),
        out_dim=int(out_dim),
        enc_hidden=enc_hidden,
        latent_dim=latent_dim,
        dropout=dropout,
        feature_dropout=feature_dropout,
        use_wide_skip=use_wide_skip,
        normalize_out=True,
    )

RESULTS_DIR = Path("./Manners-NestedEpochs-Results-grace_ae")
