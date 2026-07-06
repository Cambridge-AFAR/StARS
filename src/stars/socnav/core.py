"""Core SocNav graph recommender-system implementation."""

from __future__ import annotations

from pathlib import Path

from dataclasses import dataclass

from typing import List, Dict, Optional, Tuple, Callable, Any

import math, glob, json

import warnings

import numpy as np

import pandas as pd

import torch

import torch.nn as nn

import torch.nn.functional as F

from torch.utils.data import Dataset, DataLoader

from sklearn.model_selection import KFold

RAW_DATA_DIR = Path("./SocNav1-master/raw_data").expanduser()

RESULTS_DIR = Path("./SocNav-NestedCV-Results-GNN")

CACHE_DIR = Path("./SocNav-GraphCache")

UNLABELLED_CACHE_PATH = CACHE_DIR / "socnav_unlabelled_graph_cache.pt"

LABELLED_CACHE_PATH   = CACHE_DIR / "socnav_labelled_graph_cache.pt"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

SCORE_SCALE = 100.0

def set_seed(s=42):
    np.random.seed(s)
    torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)

def subject_id_from_filename(p: str) -> int:
    stem = Path(p).stem.lower()
    if len(stem) == 1 and "a" <= stem <= "z":
        return ord(stem) - ord("a") + 1
    return abs(hash(stem)) % 10_000_000

def parse_identifier(identifier: str):
    s = str(identifier).strip()
    parts = s.split()
    base = parts[0] if parts else ""
    inst = parts[1] if len(parts) > 1 else ""
    return base, inst

def _cm_to_m(v: float) -> float:
    return float(v) / 100.0

def _deg2rad(deg: float) -> float:
    return float(deg) * (math.pi / 180.0)

def _angle_wrap_pi(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi

def _bearing(x_m: float, y_m: float) -> float:
    return math.atan2(y_m, x_m)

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

def load_socnav_raw_data(raw_data_dir: Path) -> pd.DataFrame:
    """
    Returns dataframe with:
      PROLIFIC_PID (annotator), StampKey (scenario base id), instance, score, score_norm,
      and 'scene' (dict).
    """
    raw_data_dir = Path(raw_data_dir).expanduser()
    files = sorted(glob.glob(str(raw_data_dir / "*.json")))
    if not files:
        raise FileNotFoundError(f"No .json files found under: {raw_data_dir}")

    rows = []
    for f in files:
        sid = subject_id_from_filename(f)
        with open(f, "r") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                scene = json.loads(line)
                base_id, inst = parse_identifier(scene.get("identifier", ""))
                score = float(scene.get("score", np.nan))
                rows.append({
                    "PROLIFIC_PID": str(sid),
                    "StampKey": str(base_id),
                    "instance": str(inst),
                    "score": score,
                    "score_norm": (score / SCORE_SCALE) if np.isfinite(score) else np.nan,
                    "scene": scene,
                })

    df = pd.DataFrame(rows)
    df["score"] = pd.to_numeric(df["score"], errors="coerce")
    df["score_norm"] = pd.to_numeric(df["score_norm"], errors="coerce")
    return df

NODE_TYPES = ["robot", "room", "wall", "human", "object", "interaction"]

TYPE2ID = {t: i for i, t in enumerate(NODE_TYPES)}

def rel_name(src_type: int, dst_type: int) -> str:
    return f"{NODE_TYPES[src_type]}->{NODE_TYPES[dst_type]}"

NODE_FEAT_DIM = 6

def _feat_robot() -> np.ndarray:
    return np.zeros((NODE_FEAT_DIM,), dtype=np.float32)

def _feat_room(dist_closest_h: float, n_h: float) -> np.ndarray:
    v = np.zeros((NODE_FEAT_DIM,), dtype=np.float32)
    v[0] = dist_closest_h
    v[1] = n_h
    return v

def _feat_entity(dist: float, bearing: float, rel_ori: float) -> np.ndarray:
    v = np.zeros((NODE_FEAT_DIM,), dtype=np.float32)
    v[0] = dist
    v[1] = math.sin(bearing)
    v[2] = math.cos(bearing)
    v[3] = math.sin(rel_ori)
    v[4] = math.cos(rel_ori)
    return v

def _feat_dist_ori(dist: float, ori: float) -> np.ndarray:
    v = np.zeros((NODE_FEAT_DIM,), dtype=np.float32)
    v[0] = dist
    v[1] = math.sin(ori)
    v[2] = math.cos(ori)
    return v

def scene_to_graph_unlabelled(scene: dict) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Unlabelled-edge transform with interaction nodes.
    Returns: X [N,F], A [2,E], T [N]
    """
    humans = scene.get("humans", []) or []
    objects = scene.get("objects", []) or []
    links = scene.get("links", []) or []
    room = scene.get("room", []) or []

    hxy = np.zeros((len(humans), 2), dtype=np.float32)
    hor = np.zeros((len(humans),), dtype=np.float32)
    hid = []
    for i, h in enumerate(humans):
        hxy[i, 0] = _cm_to_m(h.get("xPos", 0.0))
        hxy[i, 1] = _cm_to_m(h.get("yPos", 0.0))
        hor[i] = float(h.get("orientation", 0.0))
        hid.append(int(h.get("id", i)))

    oxy = np.zeros((len(objects), 2), dtype=np.float32)
    oor = np.zeros((len(objects),), dtype=np.float32)
    oid = []
    for i, o in enumerate(objects):
        oxy[i, 0] = _cm_to_m(o.get("xPos", 0.0))
        oxy[i, 1] = _cm_to_m(o.get("yPos", 0.0))
        oor[i] = float(o.get("orientation", 0.0))
        oid.append(int(o.get("id", i + 10_000)))

    room_xy = np.array(room, dtype=np.float32) / 100.0 if len(room) else np.zeros((0, 2), dtype=np.float32)
    if room_xy.shape[0] >= 2 and np.allclose(room_xy[0], room_xy[-1]):
        room_xy = room_xy[:-1]

    feats: List[np.ndarray] = []
    types: List[int] = []
    edges: List[Tuple[int, int]] = []

    # robot
    idx_robot = len(feats)
    feats.append(_feat_robot())
    types.append(TYPE2ID["robot"])

    # room
    idx_room = len(feats)
    if hxy.shape[0] > 0:
        hdist = np.sqrt(hxy[:, 0] ** 2 + hxy[:, 1] ** 2)
        dist_closest_h = float(hdist.min())
    else:
        dist_closest_h = 0.0
    feats.append(_feat_room(dist_closest_h, float(len(humans))))
    types.append(TYPE2ID["room"])
    edges.append((idx_robot, idx_room)); edges.append((idx_room, idx_robot))

    # walls as segments
    wall_node_idx = []
    if room_xy.shape[0] >= 2:
        for k in range(room_xy.shape[0]):
            a = room_xy[k]
            b = room_xy[(k + 1) % room_xy.shape[0]]
            center = 0.5 * (a + b)
            tang = math.atan2(float(b[1] - a[1]), float(b[0] - a[0]))
            dist = math.sqrt(float(center[0] ** 2 + center[1] ** 2))
            iw = len(feats)
            feats.append(_feat_dist_ori(dist, tang))
            types.append(TYPE2ID["wall"])
            wall_node_idx.append(iw)
            edges.append((iw, idx_room)); edges.append((idx_room, iw))

    # humans
    human_node_idx = []
    for i in range(hxy.shape[0]):
        x, y = float(hxy[i, 0]), float(hxy[i, 1])
        dist = math.sqrt(x * x + y * y)
        ang = _bearing(x, y)
        rel_ori = _angle_wrap_pi(_deg2rad(float(hor[i])) - ang)
        ih = len(feats)
        feats.append(_feat_entity(dist, ang, rel_ori))
        types.append(TYPE2ID["human"])
        human_node_idx.append(ih)

    # objects
    object_node_idx = []
    for i in range(oxy.shape[0]):
        x, y = float(oxy[i, 0]), float(oxy[i, 1])
        dist = math.sqrt(x * x + y * y)
        ang = _bearing(x, y)
        rel_ori = _angle_wrap_pi(_deg2rad(float(oor[i])) - ang)
        io = len(feats)
        feats.append(_feat_entity(dist, ang, rel_ori))
        types.append(TYPE2ID["object"])
        object_node_idx.append(io)

    # interaction nodes: one per interact link (dedup undirected)
    pairs_dir = [(int(a), int(b)) for a, b, t in links if t == "interact"]
    und = set()
    pairs_uniq = []
    for a, b in pairs_dir:
        key = (a, b) if a <= b else (b, a)
        if key in und:
            continue
        und.add(key)
        pairs_uniq.append((a, b))

    id2node: Dict[int, int] = {}
    id2pos: Dict[int, np.ndarray] = {}
    for j, eid in enumerate(hid):
        id2node[eid] = human_node_idx[j]
        id2pos[eid] = hxy[j]
    for j, eid in enumerate(oid):
        id2node[eid] = object_node_idx[j]
        id2pos[eid] = oxy[j]

    for a_id, b_id in pairs_uniq:
        na = id2node.get(a_id, None)
        nb = id2node.get(b_id, None)
        pa = id2pos.get(a_id, None)
        pb = id2pos.get(b_id, None)
        if na is None or nb is None or pa is None or pb is None:
            continue
        mid = 0.5 * (pa + pb)
        dx, dy = float(pb[0] - pa[0]), float(pb[1] - pa[1])
        tang = math.atan2(dy, dx)
        dist = math.sqrt(float(mid[0] ** 2 + mid[1] ** 2))

        ii = len(feats)
        feats.append(_feat_dist_ori(dist, tang))
        types.append(TYPE2ID["interaction"])
        edges.append((ii, na)); edges.append((na, ii))
        edges.append((ii, nb)); edges.append((nb, ii))

    # connect all nodes (except robot) to robot bidirectionally
    for n in range(1, len(feats)):
        edges.append((idx_robot, n))
        edges.append((n, idx_robot))

    X = np.stack(feats, axis=0).astype(np.float32)
    T = np.array(types, dtype=np.int64)
    A = np.array(edges, dtype=np.int64).T if len(edges) else np.zeros((2, 0), dtype=np.int64)
    return X, A, T

def scene_to_graph_labelled(scene: dict) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, Dict[str, int]]:
    """
    Labelled-edge transform (for RGCN / GG-NN):
    Returns: X [N,F], A [2,E], T [N], Etype_local [E], rel_vocab_local (name->local_id)
    """
    humans = scene.get("humans", []) or []
    objects = scene.get("objects", []) or []
    links = scene.get("links", []) or []
    room = scene.get("room", []) or []

    hxy = np.zeros((len(humans), 2), dtype=np.float32)
    hor = np.zeros((len(humans),), dtype=np.float32)
    hid = []
    for i, h in enumerate(humans):
        hxy[i, 0] = _cm_to_m(h.get("xPos", 0.0))
        hxy[i, 1] = _cm_to_m(h.get("yPos", 0.0))
        hor[i] = float(h.get("orientation", 0.0))
        hid.append(int(h.get("id", i)))

    oxy = np.zeros((len(objects), 2), dtype=np.float32)
    oor = np.zeros((len(objects),), dtype=np.float32)
    oid = []
    for i, o in enumerate(objects):
        oxy[i, 0] = _cm_to_m(o.get("xPos", 0.0))
        oxy[i, 1] = _cm_to_m(o.get("yPos", 0.0))
        oor[i] = float(o.get("orientation", 0.0))
        oid.append(int(o.get("id", i + 10_000)))

    room_xy = np.array(room, dtype=np.float32) / 100.0 if len(room) else np.zeros((0, 2), dtype=np.float32)
    if room_xy.shape[0] >= 2 and np.allclose(room_xy[0], room_xy[-1]):
        room_xy = room_xy[:-1]

    feats: List[np.ndarray] = []
    types: List[int] = []
    edges: List[Tuple[int, int]] = []
    etypes: List[int] = []
    rel_vocab: Dict[str, int] = {}

    def rel_id(s_t: int, d_t: int) -> int:
        name = rel_name(s_t, d_t)
        if name not in rel_vocab:
            rel_vocab[name] = len(rel_vocab)
        return rel_vocab[name]

    # robot
    idx_robot = len(feats)
    feats.append(_feat_robot()); types.append(TYPE2ID["robot"])

    # room
    idx_room = len(feats)
    if hxy.shape[0] > 0:
        hdist = np.sqrt(hxy[:, 0] ** 2 + hxy[:, 1] ** 2)
        dist_closest_h = float(hdist.min())
    else:
        dist_closest_h = 0.0
    feats.append(_feat_room(dist_closest_h, float(len(humans))))
    types.append(TYPE2ID["room"])

    # robot<->room
    edges += [(idx_robot, idx_room), (idx_room, idx_robot)]
    etypes += [rel_id(TYPE2ID["robot"], TYPE2ID["room"]), rel_id(TYPE2ID["room"], TYPE2ID["robot"])]

    # walls
    if room_xy.shape[0] >= 2:
        for k in range(room_xy.shape[0]):
            a = room_xy[k]
            b = room_xy[(k + 1) % room_xy.shape[0]]
            center = 0.5 * (a + b)
            tang = math.atan2(float(b[1] - a[1]), float(b[0] - a[0]))
            dist = math.sqrt(float(center[0] ** 2 + center[1] ** 2))
            iw = len(feats)
            feats.append(_feat_dist_ori(dist, tang)); types.append(TYPE2ID["wall"])
            edges += [(iw, idx_room), (idx_room, iw)]
            etypes += [rel_id(TYPE2ID["wall"], TYPE2ID["room"]), rel_id(TYPE2ID["room"], TYPE2ID["wall"])]

    # humans
    human_node_idx = []
    for i in range(hxy.shape[0]):
        x, y = float(hxy[i, 0]), float(hxy[i, 1])
        dist = math.sqrt(x * x + y * y)
        ang = _bearing(x, y)
        rel_ori = _angle_wrap_pi(_deg2rad(float(hor[i])) - ang)
        ih = len(feats)
        feats.append(_feat_entity(dist, ang, rel_ori)); types.append(TYPE2ID["human"])
        human_node_idx.append(ih)

    # objects
    object_node_idx = []
    for i in range(oxy.shape[0]):
        x, y = float(oxy[i, 0]), float(oxy[i, 1])
        dist = math.sqrt(x * x + y * y)
        ang = _bearing(x, y)
        rel_ori = _angle_wrap_pi(_deg2rad(float(oor[i])) - ang)
        io = len(feats)
        feats.append(_feat_entity(dist, ang, rel_ori)); types.append(TYPE2ID["object"])
        object_node_idx.append(io)

    # id -> node
    id2node: Dict[int, int] = {}
    for j, eid in enumerate(hid):
        id2node[eid] = human_node_idx[j]
    for j, eid in enumerate(oid):
        id2node[eid] = object_node_idx[j]

    # links
    for a, b, t in links:
        if t != "interact":
            continue
        a_id, b_id = int(a), int(b)
        na = id2node.get(a_id, None)
        nb = id2node.get(b_id, None)
        if na is None or nb is None:
            continue
        ta = types[na]
        tb = types[nb]
        edges += [(na, nb), (nb, na)]
        etypes += [rel_id(ta, tb), rel_id(tb, ta)]

    # connect all nodes to robot
    for n in range(1, len(feats)):
        tn = types[n]
        edges += [(idx_robot, n), (n, idx_robot)]
        etypes += [rel_id(TYPE2ID["robot"], tn), rel_id(tn, TYPE2ID["robot"])]

    X = np.stack(feats, axis=0).astype(np.float32)
    T = np.array(types, dtype=np.int64)
    A = np.array(edges, dtype=np.int64).T if len(edges) else np.zeros((2, 0), dtype=np.int64)
    Etype = np.array(etypes, dtype=np.int64) if len(etypes) else np.zeros((0,), dtype=np.int64)
    return X, A, T, Etype, rel_vocab

def build_global_rel_vocab(df: pd.DataFrame) -> Dict[str, int]:
    vocab: Dict[str, int] = {}
    for scene in df["scene"].tolist():
        _, _, _, _, relv = scene_to_graph_labelled(scene)
        for name in relv.keys():
            if name not in vocab:
                vocab[name] = len(vocab)
    return vocab

def build_graph_cache(df: pd.DataFrame, labelled: bool) -> Dict[str, Any]:
    """
    Produces a safe, minimal cache.

    Returns dict:
      - "labelled": bool
      - "graphs": list aligned with df rows:
          unlabelled element: (X, A, T)
          labelled element:   (X, A, T, Etype_global)
      - (labelled only) "global_rel_vocab": dict(name->id)
    """
    graphs: List[Any] = []

    if not labelled:
        for scene in df["scene"].tolist():
            X, A, T = scene_to_graph_unlabelled(scene)
            graphs.append((X, A, T))
        return {"labelled": False, "graphs": graphs}

    global_rel_vocab = build_global_rel_vocab(df)

    for scene in df["scene"].tolist():
        X, A, T, Etype_local, relv_local = scene_to_graph_labelled(scene)
        inv = {lid: name for name, lid in relv_local.items()}  # local_id -> name
        lid2gid = {lid: global_rel_vocab[inv[lid]] for lid in inv.keys()}  # local_id -> global_id
        if Etype_local.size > 0:
            Etype_global = np.array([lid2gid[int(x)] for x in Etype_local.tolist()], dtype=np.int64)
        else:
            Etype_global = np.zeros((0,), dtype=np.int64)
        graphs.append((X, A, T, Etype_global))

    return {"labelled": True, "graphs": graphs, "global_rel_vocab": global_rel_vocab}

def save_graph_cache(df: pd.DataFrame, labelled: bool):
    payload = build_graph_cache(df, labelled=labelled)
    path = LABELLED_CACHE_PATH if labelled else UNLABELLED_CACHE_PATH
    torch.save(payload, path)
    print(f"[cache] saved: {path} (labelled={labelled}, n={len(payload['graphs'])})")

def load_graph_cache(labelled: bool) -> dict:
    path = LABELLED_CACHE_PATH if labelled else UNLABELLED_CACHE_PATH
    if not path.exists():
        raise FileNotFoundError(f"Graph cache not found: {path}")
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="You are using `torch.load` with `weights_only=False`.*")
        return torch.load(path, map_location="cpu", weights_only=False)

def ensure_graph_cache(df: pd.DataFrame, labelled: bool):
    path = LABELLED_CACHE_PATH if labelled else UNLABELLED_CACHE_PATH
    if path.exists():
        return
    save_graph_cache(df, labelled=labelled)

def batch_graphs_unlabelled(graphs: List[Tuple[np.ndarray, np.ndarray, np.ndarray]]):
    Xs, As, Ts = [], [], []
    ptr = [0]
    node_off = 0
    for X, A, T in graphs:
        Xs.append(torch.from_numpy(X))
        Ts.append(torch.from_numpy(T))
        if A.shape[1] > 0:
            A2 = torch.from_numpy(A.copy()).long() + node_off
            As.append(A2)
        node_off += X.shape[0]
        ptr.append(node_off)
    Xb = torch.cat(Xs, dim=0).float()
    Tb = torch.cat(Ts, dim=0).long()
    Ab = torch.cat(As, dim=1).long() if len(As) else torch.zeros((2, 0), dtype=torch.long)
    graph_ptr = torch.tensor(ptr, dtype=torch.long)
    return Xb, Ab, Tb, graph_ptr

def batch_graphs_labelled_cached(graphs: List[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]):
    """
    Cached labelled graphs ALREADY have Etype_global, so no remapping needed.
    Returns Xb, Ab, Tb, ptr, Eb
    """
    Xs, As, Ts, Es = [], [], [], []
    ptr = [0]
    node_off = 0
    for X, A, T, Etype_g in graphs:
        Xs.append(torch.from_numpy(X))
        Ts.append(torch.from_numpy(T))
        if A.shape[1] > 0:
            A2 = torch.from_numpy(A.copy()).long() + node_off
            As.append(A2)
            Es.append(torch.from_numpy(Etype_g.copy()).long())
        node_off += X.shape[0]
        ptr.append(node_off)

    Xb = torch.cat(Xs, dim=0).float()
    Tb = torch.cat(Ts, dim=0).long()
    Ab = torch.cat(As, dim=1).long() if len(As) else torch.zeros((2, 0), dtype=torch.long)
    Eb = torch.cat(Es, dim=0).long() if len(Es) else torch.zeros((0,), dtype=torch.long)
    graph_ptr = torch.tensor(ptr, dtype=torch.long)
    return Xb, Ab, Tb, graph_ptr, Eb

def scatter_add(dst_index: torch.Tensor, src_msg: torch.Tensor, n_nodes: int) -> torch.Tensor:
    out = torch.zeros((n_nodes, src_msg.size(1)), device=src_msg.device, dtype=src_msg.dtype)
    out.index_add_(0, dst_index, src_msg)
    return out

class GCNLayer(nn.Module):
    def __init__(self, d_in: int, d_out: int):
        super().__init__()
        self.lin = nn.Linear(d_in, d_out, bias=False)
        nn.init.xavier_uniform_(self.lin.weight)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        N = x.size(0)
        if edge_index.size(1) == 0:
            return self.lin(x)

        src, dst = edge_index[0], edge_index[1]
        deg = torch.zeros((N,), device=x.device, dtype=x.dtype)
        deg.scatter_add_(0, dst, torch.ones_like(dst, dtype=x.dtype))
        deg = deg.clamp_min(1.0)
        norm = (deg[dst].pow(-0.5)) * (deg[src].pow(-0.5))

        h = self.lin(x)
        msg = h[src] * norm.unsqueeze(-1)
        out = scatter_add(dst, msg, N)
        return out

class GraphSAGELayer(nn.Module):
    def __init__(self, d_in: int, d_out: int):
        super().__init__()
        self.lin = nn.Linear(d_in * 2, d_out)
        nn.init.xavier_uniform_(self.lin.weight)
        nn.init.zeros_(self.lin.bias)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        N = x.size(0)
        if edge_index.size(1) == 0:
            return self.lin(torch.cat([x, x], dim=-1))

        src, dst = edge_index[0], edge_index[1]
        msg = x[src]
        agg = scatter_add(dst, msg, N)

        deg = torch.zeros((N,), device=x.device, dtype=x.dtype)
        deg.scatter_add_(0, dst, torch.ones_like(dst, dtype=x.dtype))
        deg = deg.clamp_min(1.0)
        agg = agg / deg.unsqueeze(-1)

        out = self.lin(torch.cat([x, agg], dim=-1))
        return out

class GINLayer(nn.Module):
    def __init__(self, d_in: int, d_out: int, eps: float = 0.0):
        super().__init__()
        self.eps = nn.Parameter(torch.tensor(float(eps)))
        self.mlp = nn.Sequential(
            nn.Linear(d_in, d_out),
            nn.ReLU(),
            nn.Linear(d_out, d_out),
        )
        for m in self.mlp:
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        N = x.size(0)
        if edge_index.size(1) == 0:
            return self.mlp((1.0 + self.eps) * x)

        src, dst = edge_index[0], edge_index[1]
        agg = scatter_add(dst, x[src], N)
        out = self.mlp((1.0 + self.eps) * x + agg)
        return out

class GATLayer(nn.Module):
    """
    Original pragmatic GAT (kept as-is).
    If you want your "no divisibility constraint" version, replace this class definition.
    """
    def __init__(self, in_dim: int, out_dim: int, n_heads: int = 2, dropout: float = 0.0, alpha: float = 0.2, concat: bool = True):
        super().__init__()
        assert out_dim % n_heads == 0 if concat else True
        self.n_heads = int(n_heads)
        self.dropout = float(dropout)
        self.concat = bool(concat)

        head_dim = out_dim // n_heads if concat else out_dim
        self.W = nn.Linear(in_dim, self.n_heads * head_dim, bias=False)
        self.a_src = nn.Parameter(torch.zeros(self.n_heads, head_dim))
        self.a_dst = nn.Parameter(torch.zeros(self.n_heads, head_dim))
        nn.init.xavier_uniform_(self.W.weight)
        nn.init.xavier_uniform_(self.a_src)
        nn.init.xavier_uniform_(self.a_dst)

        self.leaky = nn.LeakyReLU(alpha)
        self.out_proj = nn.Identity() if concat else nn.Linear(self.n_heads * head_dim, out_dim, bias=False)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        N = x.size(0)
        E = edge_index.size(1)
        if E == 0:
            h = self.W(x)
            if self.concat:
                return h
            return self.out_proj(h)

        h = self.W(x)
        head_dim = h.size(1) // self.n_heads
        h = h.view(N, self.n_heads, head_dim)

        src = edge_index[0]
        dst = edge_index[1]
        hs = h[src]
        hd = h[dst]

        e = (hs * self.a_src.unsqueeze(0)).sum(dim=-1) + (hd * self.a_dst.unsqueeze(0)).sum(dim=-1)
        e = self.leaky(e)

        attn = torch.zeros_like(e)
        for head in range(self.n_heads):
            e_h = e[:, head]
            max_per_dst = torch.full((N,), -1e9, device=x.device, dtype=x.dtype)
            max_per_dst.scatter_reduce_(0, dst, e_h, reduce="amax", include_self=True)
            exp_e = torch.exp(e_h - max_per_dst[dst])
            sum_per_dst = torch.zeros((N,), device=x.device, dtype=x.dtype)
            sum_per_dst.scatter_add_(0, dst, exp_e)
            attn[:, head] = exp_e / (sum_per_dst[dst] + 1e-12)

        attn = F.dropout(attn, p=self.dropout, training=self.training)

        out = torch.zeros((N, self.n_heads, head_dim), device=x.device, dtype=x.dtype)
        for head in range(self.n_heads):
            msg = hs[:, head, :] * attn[:, head].unsqueeze(-1)
            out[:, head, :].index_add_(0, dst, msg)

        out = out.reshape(N, self.n_heads * head_dim)
        if not self.concat:
            out = self.out_proj(out)
        return out

class RGCNLayer(nn.Module):
    def __init__(self, d_in: int, d_out: int, n_rels: int, num_bases: int = 0):
        super().__init__()
        self.d_in = d_in
        self.d_out = d_out
        self.n_rels = int(n_rels)
        self.num_bases = int(num_bases)

        if self.num_bases and self.num_bases < self.n_rels:
            self.bases = nn.Parameter(torch.empty(self.num_bases, d_in, d_out))
            self.coeff = nn.Parameter(torch.empty(self.n_rels, self.num_bases))
            nn.init.xavier_uniform_(self.bases)
            nn.init.xavier_uniform_(self.coeff)
            self.W = None
        else:
            self.W = nn.Parameter(torch.empty(self.n_rels, d_in, d_out))
            nn.init.xavier_uniform_(self.W)
            self.bases = None
            self.coeff = None

        self.W0 = nn.Linear(d_in, d_out, bias=False)
        nn.init.xavier_uniform_(self.W0.weight)

    def rel_weight(self) -> torch.Tensor:
        if self.W is not None:
            return self.W
        return torch.einsum("rb,bij->rij", self.coeff, self.bases)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, edge_type: torch.Tensor) -> torch.Tensor:
        N = x.size(0)
        E = edge_index.size(1)
        out = self.W0(x)

        if E == 0:
            return out

        src, dst = edge_index[0], edge_index[1]
        W = self.rel_weight()

        deg = torch.zeros((N,), device=x.device, dtype=x.dtype)
        deg.scatter_add_(0, dst, torch.ones_like(dst, dtype=x.dtype))
        deg = deg.clamp_min(1.0)

        msg_all = torch.zeros((E, self.d_out), device=x.device, dtype=x.dtype)
        for r in range(W.size(0)):
            mask = (edge_type == r)
            if mask.sum().item() == 0:
                continue
            xs = x[src[mask]]
            msg_all[mask] = xs @ W[r]

        agg = scatter_add(dst, msg_all, N)
        agg = agg / deg.unsqueeze(-1)
        return out + agg

class GGNNLayer(nn.Module):
    def __init__(self, d: int, n_rels: int):
        super().__init__()
        self.d = int(d)
        self.n_rels = int(n_rels)
        self.Wr = nn.Parameter(torch.empty(self.n_rels, d, d))
        nn.init.xavier_uniform_(self.Wr)
        self.gru = nn.GRUCell(d, d)

    def forward(self, h: torch.Tensor, edge_index: torch.Tensor, edge_type: torch.Tensor) -> torch.Tensor:
        N = h.size(0)
        E = edge_index.size(1)
        if E == 0:
            return h

        src, dst = edge_index[0], edge_index[1]
        msg_all = torch.zeros((E, self.d), device=h.device, dtype=h.dtype)

        for r in range(self.n_rels):
            mask = (edge_type == r)
            if mask.sum().item() == 0:
                continue
            hs = h[src[mask]]
            msg_all[mask] = hs @ self.Wr[r]

        m = scatter_add(dst, msg_all, N)
        return self.gru(m, h)

class BaseRobotReadoutEncoder(nn.Module):
    def __init__(self, in_dim: int, type_emb_dim: int, n_types: int, hidden: int, out_dim: int, dropout: float):
        super().__init__()
        self.type_emb = nn.Embedding(n_types, type_emb_dim)
        self.in_proj = nn.Linear(in_dim + type_emb_dim, hidden)
        self.drop = nn.Dropout(dropout)
        self.out_proj = nn.Linear(hidden, out_dim)

        nn.init.xavier_uniform_(self.in_proj.weight); nn.init.zeros_(self.in_proj.bias)
        nn.init.xavier_uniform_(self.out_proj.weight); nn.init.zeros_(self.out_proj.bias)

    def encode_input(self, Xb: torch.Tensor, Tb: torch.Tensor) -> torch.Tensor:
        te = self.type_emb(Tb)
        h = torch.cat([Xb, te], dim=-1)
        return self.in_proj(h)

    @staticmethod
    def robot_readout(h: torch.Tensor, graph_ptr: torch.Tensor) -> torch.Tensor:
        robot_idx = graph_ptr[:-1]
        return h[robot_idx]

class GCNEncoder(BaseRobotReadoutEncoder):
    def __init__(self, in_dim: int, type_emb_dim: int, hidden: int, n_layers: int, out_dim: int, dropout: float):
        super().__init__(in_dim, type_emb_dim, len(NODE_TYPES), hidden, out_dim, dropout)
        self.layers = nn.ModuleList([GCNLayer(hidden, hidden) for _ in range(n_layers)])
        self.norms = nn.ModuleList([nn.LayerNorm(hidden) for _ in range(n_layers)])

    def forward(self, Xb, Ab, Tb, graph_ptr):
        h = self.encode_input(Xb, Tb)
        for gcn, ln in zip(self.layers, self.norms):
            h2 = self.drop(F.relu(gcn(h, Ab)))
            h = ln(h + h2)
        return self.out_proj(self.robot_readout(h, graph_ptr))

class GraphSAGEEncoder(BaseRobotReadoutEncoder):
    def __init__(self, in_dim: int, type_emb_dim: int, hidden: int, n_layers: int, out_dim: int, dropout: float):
        super().__init__(in_dim, type_emb_dim, len(NODE_TYPES), hidden, out_dim, dropout)
        self.layers = nn.ModuleList([GraphSAGELayer(hidden, hidden) for _ in range(n_layers)])
        self.norms = nn.ModuleList([nn.LayerNorm(hidden) for _ in range(n_layers)])

    def forward(self, Xb, Ab, Tb, graph_ptr):
        h = self.encode_input(Xb, Tb)
        for sage, ln in zip(self.layers, self.norms):
            h2 = self.drop(F.relu(sage(h, Ab)))
            h = ln(h + h2)
        return self.out_proj(self.robot_readout(h, graph_ptr))

class GINEncoder(BaseRobotReadoutEncoder):
    def __init__(self, in_dim: int, type_emb_dim: int, hidden: int, n_layers: int, out_dim: int, dropout: float):
        super().__init__(in_dim, type_emb_dim, len(NODE_TYPES), hidden, out_dim, dropout)
        self.layers = nn.ModuleList([GINLayer(hidden, hidden) for _ in range(n_layers)])
        self.norms = nn.ModuleList([nn.LayerNorm(hidden) for _ in range(n_layers)])

    def forward(self, Xb, Ab, Tb, graph_ptr):
        h = self.encode_input(Xb, Tb)
        for gin, ln in zip(self.layers, self.norms):
            h2 = self.drop(F.relu(gin(h, Ab)))
            h = ln(h + h2)
        return self.out_proj(self.robot_readout(h, graph_ptr))

class GATEncoder(BaseRobotReadoutEncoder):
    def __init__(self, in_dim: int, type_emb_dim: int, hidden: int, n_layers: int, out_dim: int,
                 dropout: float, n_heads: int, n_heads_last: int, alpha: float):
        super().__init__(in_dim, type_emb_dim, len(NODE_TYPES), hidden, out_dim, dropout)
        layers = []
        norms = []
        for li in range(n_layers):
            heads = n_heads_last if li == (n_layers - 1) else n_heads
            layers.append(GATLayer(hidden, hidden, n_heads=heads, dropout=dropout, alpha=alpha, concat=True))
            norms.append(nn.LayerNorm(hidden))
        self.layers = nn.ModuleList(layers)
        self.norms = nn.ModuleList(norms)

    def forward(self, Xb, Ab, Tb, graph_ptr):
        h = self.encode_input(Xb, Tb)
        for gat, ln in zip(self.layers, self.norms):
            h2 = self.drop(F.elu(gat(h, Ab)))
            h = ln(h + h2)
        return self.out_proj(self.robot_readout(h, graph_ptr))

class RGCNEncoder(BaseRobotReadoutEncoder):
    def __init__(self, in_dim: int, type_emb_dim: int, hidden: int, n_layers: int, out_dim: int,
                 dropout: float, n_rels: int, num_bases: int = 0):
        super().__init__(in_dim, type_emb_dim, len(NODE_TYPES), hidden, out_dim, dropout)
        self.layers = nn.ModuleList([RGCNLayer(hidden, hidden, n_rels=n_rels, num_bases=num_bases) for _ in range(n_layers)])
        self.norms = nn.ModuleList([nn.LayerNorm(hidden) for _ in range(n_layers)])

    def forward(self, Xb, Ab, Tb, graph_ptr, Eb):
        h = self.encode_input(Xb, Tb)
        for rgcn, ln in zip(self.layers, self.norms):
            h2 = self.drop(F.relu(rgcn(h, Ab, Eb)))
            h = ln(h + h2)
        return self.out_proj(self.robot_readout(h, graph_ptr))

class GGNNEncoder(BaseRobotReadoutEncoder):
    def __init__(self, in_dim: int, type_emb_dim: int, hidden: int, n_steps: int, out_dim: int,
                 dropout: float, n_rels: int):
        super().__init__(in_dim, type_emb_dim, len(NODE_TYPES), hidden, out_dim, dropout)
        self.steps = int(n_steps)
        self.layer = GGNNLayer(hidden, n_rels=n_rels)
        self.norm = nn.LayerNorm(hidden)

    def forward(self, Xb, Ab, Tb, graph_ptr, Eb):
        h = self.encode_input(Xb, Tb)
        for _ in range(self.steps):
            h2 = self.drop(self.layer(h, Ab, Eb))
            h = self.norm(h + h2)
        return self.out_proj(self.robot_readout(h, graph_ptr))

@dataclass
class RunConfig:
    backbone: str = "gat"  # one of: gcn, gat, graphsage, gin, rgcn, ggnn
    type_emb_dim: int = 8

    hidden: int = 129
    layers: int = 4
    gat_heads: int = 2
    gat_heads_last: int = 3
    gat_alpha: float = 0.2114
    dropout: float = 0.0

    rgcn_num_bases: int = 0
    ggnn_steps: int = 4

    k_user: int = 64
    k_item: int = 64
    enc_out_dim: int = 64

    # NEW: residual / fusion toggles
    enc_in_interaction: bool = True      # v = qi_u + h  (if False => v = qi_u)
    enc_as_residual: bool = True         # + enc_res_head(h) at output

    batch_size: int = 256
    lr: float = 5e-5
    weight_decay: float = 1e-5
    grad_clip: float = 1.0
    seed: int = 42

    stage1_lr: Optional[float] = None
    stage2_lr: Optional[float] = None
    freeze_encoder_warmup_epochs: int = 0

CFG = RunConfig()

def backbone_requires_edge_types(name: str) -> bool:
    name = name.lower().strip()
    return name in ("rgcn", "ggnn")

def build_backbone(cfg: RunConfig, n_rels_global: int = 0) -> nn.Module:
    name = cfg.backbone.lower().strip()
    if name == "gcn":
        return GCNEncoder(NODE_FEAT_DIM, cfg.type_emb_dim, cfg.hidden, cfg.layers, cfg.enc_out_dim, cfg.dropout)
    if name == "graphsage":
        return GraphSAGEEncoder(NODE_FEAT_DIM, cfg.type_emb_dim, cfg.hidden, cfg.layers, cfg.enc_out_dim, cfg.dropout)
    if name == "gin":
        return GINEncoder(NODE_FEAT_DIM, cfg.type_emb_dim, cfg.hidden, cfg.layers, cfg.enc_out_dim, cfg.dropout)
    if name == "gat":
        return GATEncoder(NODE_FEAT_DIM, cfg.type_emb_dim, cfg.hidden, cfg.layers, cfg.enc_out_dim, cfg.dropout,
                          cfg.gat_heads, cfg.gat_heads_last, cfg.gat_alpha)
    if name == "rgcn":
        if n_rels_global <= 0:
            raise ValueError("RGCN requires n_rels_global > 0.")
        return RGCNEncoder(NODE_FEAT_DIM, cfg.type_emb_dim, cfg.hidden, cfg.layers, cfg.enc_out_dim, cfg.dropout,
                           n_rels=n_rels_global, num_bases=cfg.rgcn_num_bases)
    if name == "ggnn":
        if n_rels_global <= 0:
            raise ValueError("GGNN requires n_rels_global > 0.")
        return GGNNEncoder(NODE_FEAT_DIM, cfg.type_emb_dim, cfg.hidden, cfg.ggnn_steps, cfg.enc_out_dim, cfg.dropout,
                           n_rels=n_rels_global)
    raise ValueError(f"Unknown backbone: {cfg.backbone}")

def compute_stats(y: np.ndarray) -> Tuple[float, float]:
    mu = float(np.nanmean(y))
    sd = float(np.nanstd(y))
    if not np.isfinite(sd) or sd < 1e-6:
        sd = 1.0
    if not np.isfinite(mu):
        mu = 0.0
    return mu, sd

def z_transform(y: np.ndarray, mu: float, sd: float) -> np.ndarray:
    return (y - mu) / sd

def inv_z_transform(yz: torch.Tensor, mu: float, sd: float) -> torch.Tensor:
    return yz * sd + mu

class SocNavCachedCFDataset(Dataset):
    """
    Stage2 CF:
      - unlabelled: returns (u, i, X, A, T, None, y)
      - labelled:   returns (u, i, X, A, T, Etype_global, y)
    """
    def __init__(self, u_idx: np.ndarray, i_idx: np.ndarray, row_ids: np.ndarray, y_z: np.ndarray,
                 labelled: bool, cache_graphs: List[Any]):
        self.u = torch.tensor(u_idx, dtype=torch.long)
        self.i = torch.tensor(i_idx, dtype=torch.long)
        self.row_ids = np.asarray(row_ids, dtype=np.int64)
        self.y = torch.tensor(y_z, dtype=torch.float32).view(-1, 1)
        self.labelled = bool(labelled)
        self.cache_graphs = cache_graphs

    def __len__(self): return self.row_ids.size

    def __getitem__(self, k):
        rid = int(self.row_ids[k])
        g = self.cache_graphs[rid]
        if not self.labelled:
            X, A, T = g
            return self.u[k], self.i[k], X, A, T, None, self.y[k]
        X, A, T, E = g
        return self.u[k], self.i[k], X, A, T, E, self.y[k]

class SocNavCachedSceneDataset(Dataset):
    """
    Stage1 encoder-only:
      - unlabelled: returns (X, A, T, None, y)
      - labelled:   returns (X, A, T, Etype_global, y)
    """
    def __init__(self, row_ids: np.ndarray, y_z: np.ndarray, labelled: bool, cache_graphs: List[Any]):
        self.row_ids = np.asarray(row_ids, dtype=np.int64)
        self.y = torch.tensor(y_z, dtype=torch.float32).view(-1, 1)
        self.labelled = bool(labelled)
        self.cache_graphs = cache_graphs

    def __len__(self): return self.row_ids.size

    def __getitem__(self, k):
        rid = int(self.row_ids[k])
        g = self.cache_graphs[rid]
        if not self.labelled:
            X, A, T = g
            return X, A, T, None, self.y[k]
        X, A, T, E = g
        return X, A, T, E, self.y[k]

def collate_cf_unlabelled_cached(batch):
    us, it, graphs, ys = [], [], [], []
    for u, i, X, A, T, _, y in batch:
        us.append(u); it.append(i)
        graphs.append((X, A, T))
        ys.append(y)
    Xb, Ab, Tb, ptr = batch_graphs_unlabelled(graphs)
    return torch.stack(us), torch.stack(it), Xb, Ab, Tb, ptr, None, torch.stack(ys)

def collate_scene_unlabelled_cached(batch):
    graphs, ys = [], []
    for X, A, T, _, y in batch:
        graphs.append((X, A, T))
        ys.append(y)
    Xb, Ab, Tb, ptr = batch_graphs_unlabelled(graphs)
    return Xb, Ab, Tb, ptr, None, torch.stack(ys)

def collate_cf_labelled_cached(batch):
    us, it, graphs, ys = [], [], [], []
    for u, i, X, A, T, E, y in batch:
        us.append(u); it.append(i)
        graphs.append((X, A, T, E))
        ys.append(y)
    Xb, Ab, Tb, ptr, Eb = batch_graphs_labelled_cached(graphs)
    return torch.stack(us), torch.stack(it), Xb, Ab, Tb, ptr, Eb, torch.stack(ys)

def collate_scene_labelled_cached(batch):
    graphs, ys = [], []
    for X, A, T, E, y in batch:
        graphs.append((X, A, T, E))
        ys.append(y)
    Xb, Ab, Tb, ptr, Eb = batch_graphs_labelled_cached(graphs)
    return Xb, Ab, Tb, ptr, Eb, torch.stack(ys)

class Stage1Regressor(nn.Module):
    def __init__(self, encoder: nn.Module, enc_out_dim: int):
        super().__init__()
        self.encoder = encoder
        self.head = nn.Linear(enc_out_dim, 1)
        nn.init.xavier_uniform_(self.head.weight); nn.init.zeros_(self.head.bias)

    def forward(self, Xb, Ab, Tb, ptr, Eb=None):
        z = self.encoder(Xb, Ab, Tb, ptr) if Eb is None else self.encoder(Xb, Ab, Tb, ptr, Eb)
        return self.head(z)

class CFHybridSceneEncoder(nn.Module):
    """
    Stage2 CF + scene encoder with:
      - optional interaction fusion: v = qi_u + h  (cfg.enc_in_interaction)
      - optional encoder residual to output: + enc_res_head(h) (cfg.enc_as_residual)
    """
    def __init__(self, n_users: int, n_items: int, encoder: nn.Module, cfg: RunConfig):
        super().__init__()
        self.cfg = cfg

        self.user = nn.Embedding(n_users, cfg.k_user)
        self.item = nn.Embedding(n_items, cfg.k_item)
        self.bu = nn.Embedding(n_users, 1)
        self.bi = nn.Embedding(n_items, 1)
        self.global_bias = nn.Parameter(torch.zeros(1))

        nn.init.normal_(self.user.weight, 0, 0.05)
        nn.init.normal_(self.item.weight, 0, 0.05)
        nn.init.zeros_(self.bu.weight)
        nn.init.zeros_(self.bi.weight)

        self.encoder = encoder
        self.enc_proj = nn.Linear(cfg.enc_out_dim, cfg.k_user, bias=False)
        nn.init.xavier_uniform_(self.enc_proj.weight)

        self.item_proj = nn.Identity() if cfg.k_item == cfg.k_user else nn.Linear(cfg.k_item, cfg.k_user, bias=False)
        if isinstance(self.item_proj, nn.Linear):
            nn.init.xavier_uniform_(self.item_proj.weight)

        # NEW: encoder residual head (scalar); init to zero so behavior matches old code at start
        self.enc_res_head = nn.Linear(cfg.k_user, 1, bias=False)
        nn.init.zeros_(self.enc_res_head.weight)

    def forward(self, u, i, Xb, Ab, Tb, ptr, Eb=None):
        pu = self.user(u)
        qi = self.item(i)
        qi_u = self.item_proj(qi)

        z = self.encoder(Xb, Ab, Tb, ptr) if Eb is None else self.encoder(Xb, Ab, Tb, ptr, Eb)
        h = self.enc_proj(z)

        # interaction fusion toggle
        if self.cfg.enc_in_interaction:
            v = qi_u + h
        else:
            v = qi_u

        dot = (pu * v).sum(dim=-1, keepdim=True)

        bias = self.global_bias + self.bu(u) + self.bi(i)

        # encoder residual-to-output toggle
        enc_res = self.enc_res_head(h) if self.cfg.enc_as_residual else 0.0

        return bias + dot + enc_res

def train_stage1(cfg: RunConfig, encoder: nn.Module, dl_tr: DataLoader, epochs: int) -> Stage1Regressor:
    model = Stage1Regressor(encoder=encoder, enc_out_dim=cfg.enc_out_dim).to(DEVICE)
    lr = cfg.stage1_lr if cfg.stage1_lr is not None else cfg.lr
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=cfg.weight_decay)

    for _ in range(int(epochs)):
        model.train()
        for Xb, Ab, Tb, ptr, Eb, yz in dl_tr:
            Xb = Xb.to(DEVICE); Ab = Ab.to(DEVICE); Tb = Tb.to(DEVICE); ptr = ptr.to(DEVICE)
            yz = yz.to(DEVICE)
            Eb = Eb.to(DEVICE) if Eb is not None else None

            pz = model(Xb, Ab, Tb, ptr, Eb)
            loss = F.mse_loss(pz, yz)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            opt.step()

    return model

def train_stage2(cfg: RunConfig, encoder: nn.Module, n_users: int, n_items: int, dl_tr: DataLoader, epochs: int) -> CFHybridSceneEncoder:
    model = CFHybridSceneEncoder(n_users=n_users, n_items=n_items, encoder=encoder, cfg=cfg).to(DEVICE)
    lr = cfg.stage2_lr if cfg.stage2_lr is not None else cfg.lr
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=cfg.weight_decay)

    for ep in range(1, int(epochs) + 1):
        model.train()
        freeze = (ep <= int(cfg.freeze_encoder_warmup_epochs))
        for p in model.encoder.parameters():
            p.requires_grad = (not freeze)

        for u, i, Xb, Ab, Tb, ptr, Eb, yz in dl_tr:
            u = u.to(DEVICE); i = i.to(DEVICE)
            Xb = Xb.to(DEVICE); Ab = Ab.to(DEVICE); Tb = Tb.to(DEVICE); ptr = ptr.to(DEVICE)
            yz = yz.to(DEVICE)
            Eb = Eb.to(DEVICE) if Eb is not None else None

            pz = model(u, i, Xb, Ab, Tb, ptr, Eb)
            loss = F.mse_loss(pz, yz)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            opt.step()

    return model

def eval_model_stage1(model: Stage1Regressor, dl: DataLoader, mu: float, sd: float) -> Dict[str, float]:
    model.eval()
    PZ, YZ = [], []
    for Xb, Ab, Tb, ptr, Eb, yz in dl:
        Xb = Xb.to(DEVICE); Ab = Ab.to(DEVICE); Tb = Tb.to(DEVICE); ptr = ptr.to(DEVICE)
        Eb = Eb.to(DEVICE) if Eb is not None else None
        pz = model(Xb, Ab, Tb, ptr, Eb).cpu()
        PZ.append(pz); YZ.append(yz.cpu())
    PZ = torch.cat(PZ, dim=0).view(-1)
    YZ = torch.cat(YZ, dim=0).view(-1)

    pred = inv_z_transform(PZ, mu, sd)
    true = inv_z_transform(YZ, mu, sd)
    ft = torch.isfinite(pred) & torch.isfinite(true)
    if ft.sum().item() < 2:
        return {"RMSE_norm": float("nan"), "MAE_norm": float("nan"), "PearsonR": float("nan"),
                "CCC": float("nan"), "MSE_norm": float("nan"), "n": int(ft.sum().item())}

    p = pred[ft]; y = true[ft]
    e = p - y
    mse = float((e**2).mean().item())
    rmse = float(torch.sqrt((e**2).mean()).item())
    mae = float(e.abs().mean().item())
    r = _pearsonr_torch(p, y)
    ccc = _ccc_torch(p, y)
    return {"MSE_norm": mse, "RMSE_norm": rmse, "MAE_norm": mae, "PearsonR": float(r), "CCC": float(ccc), "n": int(ft.sum().item())}

def eval_model_stage2(model: CFHybridSceneEncoder, dl: DataLoader, mu: float, sd: float) -> Dict[str, float]:
    model.eval()
    PZ, YZ = [], []
    for u, i, Xb, Ab, Tb, ptr, Eb, yz in dl:
        u = u.to(DEVICE); i = i.to(DEVICE)
        Xb = Xb.to(DEVICE); Ab = Ab.to(DEVICE); Tb = Tb.to(DEVICE); ptr = ptr.to(DEVICE)
        Eb = Eb.to(DEVICE) if Eb is not None else None
        pz = model(u, i, Xb, Ab, Tb, ptr, Eb).cpu()
        PZ.append(pz); YZ.append(yz.cpu())
    PZ = torch.cat(PZ, dim=0).view(-1)
    YZ = torch.cat(YZ, dim=0).view(-1)

    pred = inv_z_transform(PZ, mu, sd)
    true = inv_z_transform(YZ, mu, sd)
    ft = torch.isfinite(pred) & torch.isfinite(true)
    if ft.sum().item() < 2:
        return {"RMSE_norm": float("nan"), "MAE_norm": float("nan"), "PearsonR": float("nan"),
                "CCC": float("nan"), "MSE_norm": float("nan"), "n": int(ft.sum().item())}

    p = pred[ft]; y = true[ft]
    e = p - y
    mse = float((e**2).mean().item())
    rmse = float(torch.sqrt((e**2).mean()).item())
    mae = float(e.abs().mean().item())
    r = _pearsonr_torch(p, y)
    ccc = _ccc_torch(p, y)
    return {"MSE_norm": mse, "RMSE_norm": rmse, "MAE_norm": mae, "PearsonR": float(r), "CCC": float(ccc), "n": int(ft.sum().item())}

def select_better(metric: str, new: float, best: float) -> bool:
    if metric in ("RMSE_norm", "MAE_norm", "MSE_norm"):
        return new < best
    return new > best

def prepare_split_indices(tr_df: pd.DataFrame, te_df: pd.DataFrame):
    both = pd.concat([tr_df[["PROLIFIC_PID", "StampKey"]], te_df[["PROLIFIC_PID", "StampKey"]]], axis=0, ignore_index=True)
    ucat = both["PROLIFIC_PID"].astype(str).astype("category")
    icat = both["StampKey"].astype(str).astype("category")

    u_tr = ucat.cat.codes.iloc[:len(tr_df)].to_numpy()
    i_tr = icat.cat.codes.iloc[:len(tr_df)].to_numpy()
    u_te = ucat.cat.codes.iloc[len(tr_df):].to_numpy()
    i_te = icat.cat.codes.iloc[len(tr_df):].to_numpy()
    return u_tr, i_tr, u_te, i_te, int(ucat.cat.categories.size), int(icat.cat.categories.size)

def run_inner_epoch_grid(
    cfg: RunConfig,
    df_train_subset: pd.DataFrame,
    inner_splits: int,
    epoch_grid: List[Tuple[int, int]],
    select_metric: str,
    labelled: bool,
    cache_graphs: List[Any],
    global_rel_vocab: Optional[Dict[str, int]] = None,
) -> Tuple[Tuple[int, int], pd.DataFrame]:
    kf = KFold(n_splits=int(inner_splits), shuffle=True, random_state=cfg.seed + 123)
    idx_all = np.arange(len(df_train_subset))

    logs = []
    best_pair = epoch_grid[0]
    best_score = float("inf") if select_metric in ("RMSE_norm", "MAE_norm", "MSE_norm") else -float("inf")

    for (e1, e2) in epoch_grid:
        fold_scores = []
        for inner_fold, (tr_idx, va_idx) in enumerate(kf.split(idx_all)):
            tr_df = df_train_subset.iloc[tr_idx].reset_index(drop=True)
            va_df = df_train_subset.iloc[va_idx].reset_index(drop=True)

            u_tr, i_tr, u_va, i_va, n_users, n_items = prepare_split_indices(tr_df, va_df)

            y_tr = tr_df["score_norm"].to_numpy(dtype=np.float32)
            y_va = va_df["score_norm"].to_numpy(dtype=np.float32)
            mu, sd = compute_stats(y_tr)
            y_tr_z = z_transform(y_tr, mu, sd).astype(np.float32)
            y_va_z = z_transform(y_va, mu, sd).astype(np.float32)

            tr_rows = tr_df["_row_id"].to_numpy(dtype=np.int64)
            va_rows = va_df["_row_id"].to_numpy(dtype=np.int64)

            ds_s1_tr = SocNavCachedSceneDataset(tr_rows, y_tr_z, labelled=labelled, cache_graphs=cache_graphs)
            ds_s1_va = SocNavCachedSceneDataset(va_rows, y_va_z, labelled=labelled, cache_graphs=cache_graphs)

            ds_s2_tr = SocNavCachedCFDataset(u_tr, i_tr, tr_rows, y_tr_z, labelled=labelled, cache_graphs=cache_graphs)
            ds_s2_va = SocNavCachedCFDataset(u_va, i_va, va_rows, y_va_z, labelled=labelled, cache_graphs=cache_graphs)

            if not labelled:
                dl_s1_tr = DataLoader(ds_s1_tr, batch_size=cfg.batch_size, shuffle=True,  collate_fn=collate_scene_unlabelled_cached)
                dl_s1_va = DataLoader(ds_s1_va, batch_size=cfg.batch_size, shuffle=False, collate_fn=collate_scene_unlabelled_cached)
                dl_s2_tr = DataLoader(ds_s2_tr, batch_size=cfg.batch_size, shuffle=True,  collate_fn=collate_cf_unlabelled_cached)
                dl_s2_va = DataLoader(ds_s2_va, batch_size=cfg.batch_size, shuffle=False, collate_fn=collate_cf_unlabelled_cached)
                encoder = build_backbone(cfg).to(DEVICE)
            else:
                assert global_rel_vocab is not None
                dl_s1_tr = DataLoader(ds_s1_tr, batch_size=cfg.batch_size, shuffle=True,  collate_fn=collate_scene_labelled_cached)
                dl_s1_va = DataLoader(ds_s1_va, batch_size=cfg.batch_size, shuffle=False, collate_fn=collate_scene_labelled_cached)
                dl_s2_tr = DataLoader(ds_s2_tr, batch_size=cfg.batch_size, shuffle=True,  collate_fn=collate_cf_labelled_cached)
                dl_s2_va = DataLoader(ds_s2_va, batch_size=cfg.batch_size, shuffle=False, collate_fn=collate_cf_labelled_cached)
                encoder = build_backbone(cfg, n_rels_global=len(global_rel_vocab)).to(DEVICE)

            s1 = train_stage1(cfg, encoder=encoder, dl_tr=dl_s1_tr, epochs=int(e1))
            s2 = train_stage2(cfg, encoder=s1.encoder, n_users=n_users, n_items=n_items, dl_tr=dl_s2_tr, epochs=int(e2))

            scores = eval_model_stage2(s2, dl_s2_va, mu=mu, sd=sd)
            score = float(scores.get(select_metric, float("inf")))
            fold_scores.append(score)

            logs.append({
                "stage1_epochs": int(e1),
                "stage2_epochs": int(e2),
                "inner_fold": int(inner_fold),
                "score": score,
                **scores,
            })

        avg_score = float(np.nanmean(fold_scores)) if fold_scores else (
            float("inf") if select_metric in ("RMSE_norm", "MAE_norm", "MSE_norm") else -float("inf")
        )
        if np.isfinite(avg_score) and select_better(select_metric, avg_score, best_score):
            best_score = avg_score
            best_pair = (int(e1), int(e2))

    return best_pair, pd.DataFrame(logs)

def train_eval_outer_fold(
    cfg: RunConfig,
    tr_df: pd.DataFrame,
    te_df: pd.DataFrame,
    best_pair: Tuple[int, int],
    compute_stage1_baseline: bool,
    labelled: bool,
    cache_graphs: List[Any],
    global_rel_vocab: Optional[Dict[str, int]] = None,
) -> Tuple[Dict[str, float], Optional[Dict[str, float]]]:

    u_tr, i_tr, u_te, i_te, n_users, n_items = prepare_split_indices(tr_df, te_df)

    y_tr = tr_df["score_norm"].to_numpy(dtype=np.float32)
    y_te = te_df["score_norm"].to_numpy(dtype=np.float32)
    mu, sd = compute_stats(y_tr)
    y_tr_z = z_transform(y_tr, mu, sd).astype(np.float32)
    y_te_z = z_transform(y_te, mu, sd).astype(np.float32)

    tr_rows = tr_df["_row_id"].to_numpy(dtype=np.int64)
    te_rows = te_df["_row_id"].to_numpy(dtype=np.int64)

    ds_s1_tr = SocNavCachedSceneDataset(tr_rows, y_tr_z, labelled=labelled, cache_graphs=cache_graphs)
    ds_s1_te = SocNavCachedSceneDataset(te_rows, y_te_z, labelled=labelled, cache_graphs=cache_graphs)
    ds_s2_tr = SocNavCachedCFDataset(u_tr, i_tr, tr_rows, y_tr_z, labelled=labelled, cache_graphs=cache_graphs)
    ds_s2_te = SocNavCachedCFDataset(u_te, i_te, te_rows, y_te_z, labelled=labelled, cache_graphs=cache_graphs)

    if not labelled:
        dl_s1_tr = DataLoader(ds_s1_tr, batch_size=cfg.batch_size, shuffle=True,  collate_fn=collate_scene_unlabelled_cached)
        dl_s1_te = DataLoader(ds_s1_te, batch_size=cfg.batch_size, shuffle=False, collate_fn=collate_scene_unlabelled_cached)
        dl_s2_tr = DataLoader(ds_s2_tr, batch_size=cfg.batch_size, shuffle=True,  collate_fn=collate_cf_unlabelled_cached)
        dl_s2_te = DataLoader(ds_s2_te, batch_size=cfg.batch_size, shuffle=False, collate_fn=collate_cf_unlabelled_cached)
        encoder = build_backbone(cfg).to(DEVICE)
    else:
        assert global_rel_vocab is not None
        dl_s1_tr = DataLoader(ds_s1_tr, batch_size=cfg.batch_size, shuffle=True,  collate_fn=collate_scene_labelled_cached)
        dl_s1_te = DataLoader(ds_s1_te, batch_size=cfg.batch_size, shuffle=False, collate_fn=collate_scene_labelled_cached)
        dl_s2_tr = DataLoader(ds_s2_tr, batch_size=cfg.batch_size, shuffle=True,  collate_fn=collate_cf_labelled_cached)
        dl_s2_te = DataLoader(ds_s2_te, batch_size=cfg.batch_size, shuffle=False, collate_fn=collate_cf_labelled_cached)
        encoder = build_backbone(cfg, n_rels_global=len(global_rel_vocab)).to(DEVICE)

    e1, e2 = best_pair
    s1 = train_stage1(cfg, encoder=encoder, dl_tr=dl_s1_tr, epochs=int(e1))
    stage1_scores = eval_model_stage1(s1, dl_s1_te, mu=mu, sd=sd) if compute_stage1_baseline else None

    s2 = train_stage2(cfg, encoder=s1.encoder, n_users=n_users, n_items=n_items, dl_tr=dl_s2_tr, epochs=int(e2))
    stage2_scores = eval_model_stage2(s2, dl_s2_te, mu=mu, sd=sd)

    return stage2_scores, stage1_scores

def run_nested_cv(
    cfg: RunConfig,
    raw_data_dir: Path,
    n_splits_outer: int,
    inner_splits: int,
    used_fracs: List[float],
    epoch_grid: List[Tuple[int, int]],
    select_metric: str = "RMSE_norm",
    compute_stage1_baseline: bool = True,
):
    set_seed(cfg.seed)
    df = load_socnav_raw_data(raw_data_dir).reset_index(drop=True)
    N = len(df)

    for used in used_fracs:
        if used < 0.0 or used > 1.0:
            raise ValueError("used_fracs must be in [0,1]")

    labelled = backbone_requires_edge_types(cfg.backbone)

    # stable row ids for cache indexing
    df["_row_id"] = np.arange(N, dtype=np.int64)

    # ensure & load graph cache
    ensure_graph_cache(df, labelled=labelled)
    cache = load_graph_cache(labelled=labelled)
    cache_graphs = cache["graphs"]

    # labelled: take global vocab from cache (fast + consistent)
    global_rel_vocab = cache.get("global_rel_vocab", None) if labelled else None
    if labelled and global_rel_vocab is None:
        global_rel_vocab = build_global_rel_vocab(df)

    kf_outer = KFold(n_splits=int(n_splits_outer), shuffle=True, random_state=cfg.seed)

    macro_long_rows = []
    epoch_log_rows = []
    stage1_long_rows = []

    for fold_id, (train_idx, test_idx) in enumerate(kf_outer.split(np.arange(N))):
        outer_train_pool = df.iloc[train_idx].reset_index(drop=True)
        outer_test = df.iloc[test_idx].reset_index(drop=True)

        (RESULTS_DIR / "fold_splits").mkdir(parents=True, exist_ok=True)
        outer_test_path = RESULTS_DIR / "fold_splits" / f"outer_test_fold{fold_id}.csv"
        outer_test[["PROLIFIC_PID", "StampKey", "score_norm"]].to_csv(outer_test_path, index=False)

        rng = np.random.default_rng(cfg.seed + 1000 * fold_id)

        for used in used_fracs:
            used = float(used)
            n_pool = len(outer_train_pool)

            if used <= 0.0:
                macro_long_rows.append({
                    "fold": fold_id,
                    "used_frac_trainpool": used,
                    "n_train_used": 0,
                    "n_train_pool": n_pool,
                    "best_stage1_epochs": np.nan,
                    "best_stage2_epochs": np.nan,
                    "stage2_RMSE_norm": np.nan,
                    "stage2_MAE_norm": np.nan,
                    "stage2_PearsonR": np.nan,
                    "stage2_CCC": np.nan,
                })
                if compute_stage1_baseline:
                    stage1_long_rows.append({
                        "fold": fold_id,
                        "used_frac_trainpool": used,
                        "n_train_used": 0,
                        "n_train_pool": n_pool,
                        "stage1_RMSE_norm": np.nan,
                        "stage1_MAE_norm": np.nan,
                        "stage1_PearsonR": np.nan,
                        "stage1_CCC": np.nan,
                    })
                continue

            n_used = int(round(used * n_pool))
            n_used = max(2, min(n_used, n_pool))
            subset_idx = rng.choice(n_pool, size=n_used, replace=False)
            df_train_subset = outer_train_pool.iloc[subset_idx].reset_index(drop=True)

            # inner search (cached graphs)
            best_pair, inner_log_df = run_inner_epoch_grid(
                cfg=cfg,
                df_train_subset=df_train_subset,
                inner_splits=inner_splits,
                epoch_grid=epoch_grid,
                select_metric=select_metric,
                labelled=labelled,
                cache_graphs=cache_graphs,
                global_rel_vocab=global_rel_vocab,
            )
            inner_log_df = inner_log_df.copy()
            inner_log_df["fold"] = int(fold_id)
            inner_log_df["used_frac_trainpool"] = used
            inner_log_df["n_train_used"] = n_used
            epoch_log_rows.append(inner_log_df)

            # retrain on subset using best epochs; eval outer test (cached graphs)
            stage2_scores, stage1_scores = train_eval_outer_fold(
                cfg=cfg,
                tr_df=df_train_subset,
                te_df=outer_test,
                best_pair=best_pair,
                compute_stage1_baseline=compute_stage1_baseline,
                labelled=labelled,
                cache_graphs=cache_graphs,
                global_rel_vocab=global_rel_vocab,
            )

            macro_long_rows.append({
                "fold": fold_id,
                "used_frac_trainpool": used,
                "n_train_used": n_used,
                "n_train_pool": n_pool,
                "best_stage1_epochs": int(best_pair[0]),
                "best_stage2_epochs": int(best_pair[1]),
                "stage2_RMSE_norm": stage2_scores["RMSE_norm"],
                "stage2_MAE_norm": stage2_scores["MAE_norm"],
                "stage2_PearsonR": stage2_scores["PearsonR"],
                "stage2_CCC": stage2_scores["CCC"],
            })

            if compute_stage1_baseline and stage1_scores is not None:
                stage1_long_rows.append({
                    "fold": fold_id,
                    "used_frac_trainpool": used,
                    "n_train_used": n_used,
                    "n_train_pool": n_pool,
                    "stage1_RMSE_norm": stage1_scores["RMSE_norm"],
                    "stage1_MAE_norm": stage1_scores["MAE_norm"],
                    "stage1_PearsonR": stage1_scores["PearsonR"],
                    "stage1_CCC": stage1_scores["CCC"],
                })

            s1_rmse = stage1_scores["RMSE_norm"] if (compute_stage1_baseline and stage1_scores is not None) else float("nan")
            s1_r    = stage1_scores["PearsonR"]  if (compute_stage1_baseline and stage1_scores is not None) else float("nan")

            print(
                f"[fold={fold_id} used={used:.2f}] backbone={cfg.backbone} "
                f"best=(e1={best_pair[0]}, e2={best_pair[1]}) "
                f"S1_RMSE={s1_rmse:.4f} S1_r={s1_r:.4f} | "
                f"S2_RMSE={stage2_scores['RMSE_norm']:.4f} S2_r={stage2_scores['PearsonR']:.4f}"
            )

    macro_long = pd.DataFrame(macro_long_rows)
    epoch_log_df = pd.concat(epoch_log_rows, axis=0, ignore_index=True) if len(epoch_log_rows) else pd.DataFrame()
    stage1_long = pd.DataFrame(stage1_long_rows) if len(stage1_long_rows) else pd.DataFrame()

    agg = (macro_long.groupby("used_frac_trainpool", as_index=False)
           .agg(
               stage2_RMSE_norm_mean=("stage2_RMSE_norm", "mean"),
               stage2_MAE_norm_mean=("stage2_MAE_norm", "mean"),
               stage2_PearsonR_mean=("stage2_PearsonR", "mean"),
               stage2_CCC_mean=("stage2_CCC", "mean"),
               best_stage1_epochs_mean=("best_stage1_epochs", "mean"),
               best_stage2_epochs_mean=("best_stage2_epochs", "mean"),
               n_train_used_mean=("n_train_used", "mean"),
               n_folds=("fold", "nunique"),
           )
           .sort_values("used_frac_trainpool")
           .reset_index(drop=True))

    return agg, macro_long, epoch_log_df, stage1_long

class GATLayer(nn.Module):
    """
    Multi-head GAT layer where out_dim does NOT need to be divisible by n_heads.
    We concatenate heads in head_dim space, then project back to out_dim.
    """
    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        n_heads: int = 2,
        dropout: float = 0.0,
        alpha: float = 0.2,
        concat: bool = True,   # kept for compatibility; output is always out_dim
    ):
        super().__init__()
        self.n_heads = int(n_heads)
        self.dropout = float(dropout)
        self.concat = bool(concat)

        # head_dim chosen to avoid divisibility constraint
        head_dim = int(math.ceil(out_dim / self.n_heads))
        self.head_dim = head_dim
        self.out_dim = int(out_dim)

        self.W = nn.Linear(in_dim, self.n_heads * head_dim, bias=False)
        self.a_src = nn.Parameter(torch.zeros(self.n_heads, head_dim))
        self.a_dst = nn.Parameter(torch.zeros(self.n_heads, head_dim))
        nn.init.xavier_uniform_(self.W.weight)
        nn.init.xavier_uniform_(self.a_src)
        nn.init.xavier_uniform_(self.a_dst)

        self.leaky = nn.LeakyReLU(alpha)

        # ALWAYS project concatenated heads -> out_dim (this is the key change)
        self.out_proj = nn.Linear(self.n_heads * head_dim, out_dim, bias=False)
        nn.init.xavier_uniform_(self.out_proj.weight)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        N = x.size(0)
        E = edge_index.size(1)

        h = self.W(x)  # [N, n_heads*head_dim]
        h = h.view(N, self.n_heads, self.head_dim)

        if E == 0:
            out = h.reshape(N, self.n_heads * self.head_dim)
            return self.out_proj(out)

        src, dst = edge_index[0], edge_index[1]
        hs = h[src]  # [E, H, D]
        hd = h[dst]  # [E, H, D]

        e = (hs * self.a_src.unsqueeze(0)).sum(dim=-1) + (hd * self.a_dst.unsqueeze(0)).sum(dim=-1)
        e = self.leaky(e)  # [E, H]

        # per-destination softmax
        attn = torch.zeros_like(e)
        for head in range(self.n_heads):
            e_h = e[:, head]
            max_per_dst = torch.full((N,), -1e9, device=x.device, dtype=x.dtype)
            max_per_dst.scatter_reduce_(0, dst, e_h, reduce="amax", include_self=True)
            exp_e = torch.exp(e_h - max_per_dst[dst])
            sum_per_dst = torch.zeros((N,), device=x.device, dtype=x.dtype)
            sum_per_dst.scatter_add_(0, dst, exp_e)
            attn[:, head] = exp_e / (sum_per_dst[dst] + 1e-12)

        attn = F.dropout(attn, p=self.dropout, training=self.training)

        out = torch.zeros((N, self.n_heads, self.head_dim), device=x.device, dtype=x.dtype)
        for head in range(self.n_heads):
            msg = hs[:, head, :] * attn[:, head].unsqueeze(-1)
            out[:, head, :].index_add_(0, dst, msg)

        out = out.reshape(N, self.n_heads * self.head_dim)
        return self.out_proj(out)

RESULTS_DIR = Path("./RESIDUAL_SOCNAV-100-100/SocNav-NestedCV-Results-GCN-Sweep")

RESULTS_DIR = Path("./RESIDUAL_SOCNAV-100-100/SocNav-NestedCV-Results-GAT-Sweep")

RESULTS_DIR = Path("./RESIDUAL_SOCNAV-100-100/SocNav-NestedCV-Results-GRAPHSAGE-Sweep")

RESULTS_DIR = Path("./RESIDUAL_SOCNAV-100-100/SocNav-NestedCV-Results-GIN-Sweep")

RESULTS_DIR = Path("./RESIDUAL_SOCNAV-100-100/SocNav-NestedCV-Results-RGCN-Sweep")

RESULTS_DIR = Path("./RESIDUAL_SOCNAV-100-100/SocNav-NestedCV-Results-GGNN-Sweep")
