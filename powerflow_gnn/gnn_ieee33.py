import os # for path
import sys # for logging
class Tee:
    def __init__(self, *files): self.files = files
    def write(self, obj):
        for file in self.files:
            file.write(obj); file.flush()
    def flush(self):
        for file in self.files:
            file.flush()
if os.environ.get("GNN_NOLOG", "0") != "1":
    log_file = open("powerflow_gnn/gnn_output.log", "a", encoding="utf-8")
    sys.stdout = Tee(sys.stdout, log_file); sys.stderr = Tee(sys.stderr, log_file)

import pandas as pd; pd.set_option("display.max_rows", None);pd.set_option("display.max_columns", None);pd.set_option("display.max_colwidth", None);pd.set_option("display.expand_frame_repr", False)
import numpy as np # for array

from collections import defaultdict, deque # for adjacency list, BFS = Breadth-First Search
import math # for hypot
import heapq # for Dijkstra's algorithm

import re # for helper
import pickle # for saving scaler

import torch # for PyG
from torch_geometric.data import Data; from torch.utils.data import Dataset; from torch_geometric.loader import DataLoader # for PyG
from dataclasses import dataclass # for scaler
import torch.nn as nn; import torch.nn.functional as nnf; from torch_geometric.nn import GATv2Conv, SAGEConv, global_mean_pool, BatchNorm # for model
import pathlib # for saving model

# ============================================================
# Paths
# ============================================================

SCRIPT_DIR  = os.path.dirname(os.path.abspath(__file__)); DEFAULT_DATASET_DIR  = os.path.join(SCRIPT_DIR, "dataset")
PATH_EDGES  = os.path.join(DEFAULT_DATASET_DIR, "edges_ieee33.csv")
graph_no    = os.environ.get("GNN_GRAPH_NO", "1000") # 🔥
PATH_NODES  = os.path.join(DEFAULT_DATASET_DIR, f"nodes_ieee33_{graph_no}graphs.csv")
PATH_LABELS = os.path.join(DEFAULT_DATASET_DIR, f"labels_ieee33_{graph_no}graphs.csv")

DEFAULT_ARTIFACT_DIR = os.path.join(SCRIPT_DIR, "artifacts")
os.makedirs(DEFAULT_ARTIFACT_DIR, exist_ok=True)

# ============================================================
# 1) Load CSVs
# ============================================================

def read_csv_smart(path, **kw):
    try:
        return pd.read_csv(path,engine="pyarrow",**{key: value for key, value in kw.items() if key not in {"low_memory","memory_map"}})
    except Exception:
        return pd.read_csv(path, low_memory=False, **kw)

edges  = read_csv_smart(PATH_EDGES, dtype={"from_bus":"string","to_bus":"string"})
edges  = edges[["line_name","from_bus","to_bus","r1","x1"]] # 🔥
nodes  = read_csv_smart(PATH_NODES , dtype = {"scenario_idx":"int32","bus":"string"})
nodes  = nodes[["scenario_idx","ess_count","ess_buses","models","states","p_percents","p_multiplier","q_fraction_cap","bus","v_pu"]] # 🔥
labels = read_csv_smart(PATH_LABELS, dtype = {"scenario_idx":"int32"})
labels = labels[["scenario_idx","idx_total_p_loss","idx_total_q_loss"]] # 🔥
print("\n📌 Logs and Tests"); print("\nEdges :",  edges.shape,list(edges.columns)); print("Nodes :",  nodes.shape, list(nodes.columns)); print("Labels:", labels.shape, list(labels.columns))

# ============================================================
# 2) Static Topology Features / Node Degree / Hop / Shortest Distance
# ============================================================

all_buses = sorted(nodes["bus"].unique().tolist())
bus_to_idx = {bus:idx for idx,bus in enumerate(all_buses)}
N_ALL_BUSES = len(all_buses)
REF_BUS_IDX = bus_to_idx["1"]
print("\nTotal Unique Buses:", N_ALL_BUSES, "| Ref Bus Index:", REF_BUS_IDX)

seen = set()
edge_index_list = []
for _, row in edges.iterrows():
    from_bus, to_bus = row["from_bus"], row["to_bus"]
    if (from_bus in bus_to_idx) and (to_bus in bus_to_idx):
        from_bus_idx, to_bus_idx = bus_to_idx[from_bus], bus_to_idx[to_bus]
        key = (min(from_bus_idx, to_bus_idx), max(from_bus_idx, to_bus_idx))
        if key in seen:
            continue
        seen.add(key)
        edge_index_list.append((from_bus_idx, to_bus_idx))
        edge_index_list.append((to_bus_idx, from_bus_idx))
edge_index_np = np.array(edge_index_list, dtype=np.int64).T # [2, E]
print("Edge Index shape  :", edge_index_np.shape)

edge_map = {}
for _, row in edges.iterrows():
    from_bus_idx = bus_to_idx.get(row["from_bus"])
    to_bus_idx = bus_to_idx.get(row["to_bus"])
    if from_bus_idx is not None and to_bus_idx is not None:
        attrs = [float(row["r1"]), float(row["x1"])]
        edge_map[(from_bus_idx, to_bus_idx)] = attrs
        edge_map[(to_bus_idx, from_bus_idx)] = attrs

edge_attr_list = []
for i in range(edge_index_np.shape[1]):
    from_idx, to_idx = edge_index_np[0, i], edge_index_np[1, i]
    edge_attr_list.append(edge_map.get((from_idx, to_idx), [0.0, 0.0]))
edge_attr_np = np.array(edge_attr_list, dtype=np.float32) # Shape: [E, 2]
print("Edge Attr shape   :", edge_attr_np.shape)

node_degree = np.zeros((N_ALL_BUSES,), dtype=np.float32)
np.add.at(node_degree, edge_index_np[1], 1)
node_degree = node_degree.reshape(-1, 1) # [N, 1]
print("Node Degree shape :", node_degree.shape, "\n"); print(("-" * 150), "\n")

# - - - - - - - - -

r_array = edges["r1"].astype("float32").to_numpy()
x_array = edges["x1"].astype("float32").to_numpy()
print("Edge Features:"); print("r_array:", r_array[:5], "..."); print("x_array:", x_array[:5], "...",)

adjacency_list = defaultdict(list)
for idx, row in edges.reset_index(drop=True).iterrows():
    if (row["from_bus"] not in bus_to_idx) or (row["to_bus"] not in bus_to_idx):
        continue
    from_bus_idx, to_bus_idx = bus_to_idx[row["from_bus"]], bus_to_idx[row["to_bus"]]
    
    r_value = float(r_array[idx]) if np.isfinite(r_array[idx]) else 0.0
    x_value = float(x_array[idx]) if np.isfinite(x_array[idx]) else 0.0
    z_abs = math.hypot(r_value, x_value)
    edge_weight = max(1e-9, z_abs)

    adjacency_list[from_bus_idx].append((to_bus_idx, edge_weight))
    adjacency_list[to_bus_idx].append((from_bus_idx, edge_weight))
print("\nSample Adjacency List:")
for node in range(min(4, N_ALL_BUSES)):
    print(f"node{node:2d} :", adjacency_list[node])
print("...")

# - - - - - - - - -

root_idx = bus_to_idx["1"]

hops = np.full((N_ALL_BUSES,), np.inf, dtype=np.float32) # hop = graph distance
dq = deque([root_idx]); hops[root_idx] = 0.0 # dq = double-ended queue
while dq:
    current_node = dq.popleft()
    for neighbor_node, _ in adjacency_list[current_node]:
        if hops[neighbor_node] == np.inf:
            hops[neighbor_node] = hops[current_node] + 1.0
            dq.append(neighbor_node)
print("\nHops shape:", hops.reshape(-1, 1).shape) # [N, 1]

shortest_distance = np.full((N_ALL_BUSES,), np.inf, dtype=np.float32)
shortest_distance[root_idx] = 0.0
pq = [(0.0, root_idx)] # pq = priority queue
while pq:
    current_distance, current_node = heapq.heappop(pq)
    if current_distance != shortest_distance[current_node]:
        continue
    for neighbor_node, edge_weight in adjacency_list[current_node]:
        new_distance = current_distance + float(edge_weight)
        if new_distance < shortest_distance[neighbor_node]:
            shortest_distance[neighbor_node] = new_distance
            heapq.heappush(pq, (new_distance, neighbor_node))

mask_hops = np.isfinite(hops)
hops_normalized = np.zeros_like(hops, dtype=np.float32)
if mask_hops.any():
    hops_minimum, hops_maximum = hops[mask_hops].min(), hops[mask_hops].max()
    hops_normalized[mask_hops] = (hops[mask_hops] - hops_minimum) / (hops_maximum - hops_minimum + 1e-9)
    hops_normalized[~mask_hops] = 0.0
else:
    hops_normalized[:] = 0.0
print("Hops Normalized: \n", hops_normalized.reshape(-1, 1)[:3], "\n ...", "\n")

mask_distance = np.isfinite(shortest_distance)
shortest_distance_normalized = np.zeros_like(shortest_distance, dtype=np.float32)
if mask_distance.any():
    distance_minimum, distance_maximum = shortest_distance[mask_distance].min(), shortest_distance[mask_distance].max()
    shortest_distance_normalized[mask_distance] = (shortest_distance[mask_distance] - distance_minimum) / (distance_maximum - distance_minimum + 1e-9)
    shortest_distance_normalized[~mask_distance] = 0.0
else:
    shortest_distance_normalized[:] = 0.0
print("Shortest Distance Normalized: \n", shortest_distance_normalized.reshape(-1, 1)[:3], "\n ...", "\n")

# ============================================================
# 3) Feature Helpers
# ============================================================

def onehot_state(name: str):
    state = (name or "").strip().lower()
    return [1.0 if state == "charging" else 0.0, 1.0 if state == "discharging" else 0.0, 1.0 if state == "idling" else 0.0]
print("-" * 150, "\n")# ; print("(Example) onehot_state('charging')    =", onehot_state("charging"))

csv_splitter = re.compile(r"[;,]")
def parse_list_cell(cell):
    if isinstance(cell, list):
        return cell
    string = ("" if pd.isna(cell) else str(cell)).strip()
    if not string:
        return []
    return [token.strip() for token in csv_splitter.split(string) if token.strip()]
# print("(Example) parse_list_cell('701;702;703') =", parse_list_cell("701;702;703"))

model_kw_kwh_re = re.compile(r"(?i)(?P<ess_kw>\d+(\.\d+)?)\s*kW.*?(?P<ess_kwh>\d+(\.\d+)?)\s*kWh")
def parse_model_ratings(name: str) -> tuple[float, float]:
    string = (name or "").strip()
    match = model_kw_kwh_re.search(string)
    if not match:
        return 0.0, 0.0
    ess_kw = float(match.group("ess_kw")); ess_kwh = float(match.group("ess_kwh"))
    return ess_kw, ess_kwh
# print("(Example) parse_model_ratings('LFP_CI_500kW_2000kWh_4h') =", parse_model_ratings("LFP_CI_500kW_2000kWh_4h"))

INPUT_FEATURE_DIMENSION = 17 # 🔥
def build_feature_matrix_from_nodes_graph(df_nodes_one_graph: pd.DataFrame, meta_idx: int | None = None, log_mode: bool = False):
    start_row = meta_idx; bus_count  = min(N_ALL_BUSES, len(df_nodes_one_graph) - meta_idx); end_row = meta_idx + bus_count - 1
    if log_mode:
        print("Node Feature:"); print(f"total_rows: {len(df_nodes_one_graph)} | meta_row_used: {meta_idx} | rows_used: {start_row}-{end_row}\n")

    row0 = df_nodes_one_graph.iloc[meta_idx]
    ess_buses      = parse_list_cell(row0.get("ess_buses", []))
    ess_states     = parse_list_cell(row0.get("states", []))
    ess_p_percents = parse_list_cell(row0.get("p_percents", []))
    ess_p_percents = [float(x) if (str(x).strip() != "") else 0.0 for x in ess_p_percents]
    ess_models     = parse_list_cell(row0.get("models", []))

    ess_map = {}
    for idx, bus in enumerate(ess_buses):
        if bus in bus_to_idx:
            ess_state = ess_states[idx] if idx < len(ess_states) else ""
            ess_p_percent = ess_p_percents[idx] if idx < len(ess_p_percents) else 0.0
            ess_model = ess_models[idx] if idx < len(ess_models) else ""
            ess_kw, ess_kwh = parse_model_ratings(ess_model)
            ess_map[str(bus)] = {"ess_state": ess_state, "ess_p_percent": ess_p_percent, "ess_kw": ess_kw, "ess_kwh": ess_kwh}
    if log_mode:
        print(f"ESS Map: {ess_map}\n")

    global_ess_count    = float(row0.get("ess_count", 0.0) or 0.0)
    global_p_multiplier = float(row0.get("p_multiplier", 1.0) or 1.0)
    global_q_cap = float(row0.get("q_fraction_cap", 0.30) or 0.30)

    feature = np.zeros((N_ALL_BUSES, INPUT_FEATURE_DIMENSION), dtype=np.float32)
    feature[:, 5:7]  = np.array([global_ess_count, global_p_multiplier], dtype=np.float32)
    feature[:, 7:8]  = node_degree
    feature[:, 8:9]  = hops_normalized.reshape(-1,1)
    feature[:, 9:10] = shortest_distance_normalized.reshape(-1,1)

    for _, row in df_nodes_one_graph.head(N_ALL_BUSES).iterrows():
        bus = row["bus"]; idx = bus_to_idx.get(bus, None)
        if idx is None:
            continue
        info = ess_map.get(str(bus), {"ess_state":"", "ess_p_percent":0.0, "ess_kw":0.0, "ess_kwh":0.0})
        ess_p_percent = float(info["ess_p_percent"])
        ess_kw  = float(info["ess_kw"])
        ess_kwh = float(info["ess_kwh"])
        ess_p_set_kw = (ess_p_percent/100.0) * ess_kw * global_p_multiplier

        feature[idx,0]   = 1.0 if str(bus) in ess_map else 0.0
        feature[idx,1]   = ess_p_percent
        feature[idx,2:5] = np.array(onehot_state(info["ess_state"]), dtype=np.float32)
        feature[idx,10]  = ess_kw
        feature[idx,11]  = ess_kwh
        feature[idx,12]  = ess_p_set_kw
    feature[:,13] = sum(v["ess_kw"]  for v in ess_map.values())
    feature[:,14] = sum(v["ess_kwh"] for v in ess_map.values())
    feature[:,15] = sum((v["ess_p_percent"]/100.0) * v["ess_kw"] * global_p_multiplier for v in ess_map.values())
    feature[:,16] = global_q_cap

    # - - - - - - - - -

    columns = ["ess_here","p_pct","st_ch","st_dis","st_i","ess_count","p_mul","deg","hops_norm","dist_norm","ess_kw","ess_kwh","ess_p_set_kw","sum_ess_kw","sum_ess_kwh","sum_ess_p_set_kw","q_cap"] # 🔥
    bus_column = [""] * N_ALL_BUSES
    for bus, idx in bus_to_idx.items():
        if 0 <= idx < N_ALL_BUSES:
            bus_column[idx] = bus
    df = pd.DataFrame(feature, columns=columns); df.insert(0, "bus", bus_column)
    if log_mode:
        print(df, "\n"); print("-" * 150, "\n")

    return feature
build_feature_matrix_from_nodes_graph(nodes, 132, log_mode=True)

def build_node_targets_from_nodes_graph(df_nodes_one_graph: pd.DataFrame, meta_idx: int | None = None, log_mode: bool = False):
    start_iloc = meta_idx; bus_count  = min(N_ALL_BUSES, len(df_nodes_one_graph) - meta_idx); end_iloc   = meta_idx + bus_count - 1

    target = np.zeros((N_ALL_BUSES, 1), dtype=np.float32)
    for _, row in df_nodes_one_graph.iloc[meta_idx:end_iloc+1].iterrows():
        bus = row["bus"]; idx = bus_to_idx.get(bus, None)
        if idx is None:
            continue
        target[idx, 0] = float(row["v_pu"])
    if log_mode:
        print("Node Target:"); print(f"total_rows: {len(df_nodes_one_graph)} | meta_row_used: {meta_idx} | rows_used: iloc {start_iloc}-{end_iloc}\n")
           
    # - - - - - - - - -

    bus_column = [""] * N_ALL_BUSES
    for bus, idx in bus_to_idx.items():
        if 0 <= idx < N_ALL_BUSES:
            bus_column[idx] = bus
    df_show = pd.DataFrame(target, columns=["v"]); df_show.insert(0, "bus", bus_column)
    if log_mode:
        print(df_show.to_string(index=False), "\n")

    return target
build_node_targets_from_nodes_graph(nodes, 132, log_mode=True); print("-" * 150)

# ============================================================
# 4) Dataset (PyG)
# ============================================================

np.random.seed(42); torch.manual_seed(42)
if torch.cuda.is_available(): torch.cuda.manual_seed_all(42)
torch.set_float32_matmul_precision("high")

nodes = nodes.sort_values(["scenario_idx","bus"]).reset_index(drop=True) #; print(nodes.head(3), "\n"); print("...")
# assert nodes.groupby(["scenario_idx"])["bus"].nunique().min() == len(all_buses), "Found a scenario with missing buses"
obj_group = nodes.groupby(["scenario_idx"], sort=False)
keys = sorted(obj_group.groups.keys()); print("\nTotal graphs:", len(keys)) #; print(keys)
sizes  = obj_group.size().to_numpy() #; print("Group Sizes:", sizes, "...", "\n")
offset = np.concatenate([[0], sizes.cumsum()]) #; print("Offsets:", offset, "\n")
labels_idx = labels.set_index(["scenario_idx"]); print("\nLabels Index:\n"); print(labels.reset_index().head(3).to_string(), "\n...\n"); print("-" * 150)

@dataclass
class StandardScalerNP:
    mean: np.ndarray
    std: np.ndarray
    def transform(self, x: np.ndarray) -> np.ndarray:
        return (x - self.mean) / np.clip(self.std, 1e-9, None)
    def inverse_transform(self, z: np.ndarray) -> np.ndarray:
        return z * np.clip(self.std, 1e-9, None) + self.mean

class IEEEG37Dataset(Dataset):
    def __init__(self, nodes, keys, offset, labels_idx, scaler: StandardScalerNP|None=None):
        self.nodes = nodes
        self.keys  = keys
        self.offset= offset
        self.labels_idx = labels_idx
        self.scaler = scaler
    def __len__(self): return len(self.keys)
    def __getitem__(self, idx):
        scenario_idx = self.keys[idx]
        start_idx, end_idx = int(self.offset[idx]), int(self.offset[idx+1])
        df_nodes_one_graph = self.nodes.iloc[start_idx:end_idx]

        rowL = self.labels_idx.loc[scenario_idx]
        y_graph = np.array([
            float(rowL["idx_total_p_loss"]),
            float(rowL["idx_total_q_loss"]),
        ], dtype=np.float32)
        x = build_feature_matrix_from_nodes_graph(df_nodes_one_graph, 0).astype(np.float32)
        if self.scaler is not None:
            x = self.scaler.transform(x)
        y_node = build_node_targets_from_nodes_graph(df_nodes_one_graph, 0).astype(np.float32)
        return Data(
            x=torch.from_numpy(x),
            edge_index=torch.from_numpy(edge_index_np),
            edge_attr=torch.from_numpy(edge_attr_np),
            y_graph=torch.from_numpy(y_graph).view(1, -1),
            y_node=torch.from_numpy(y_node),
            scenario_idx=scenario_idx,
        )
full_dataset = IEEEG37Dataset(nodes, keys, offset, labels_idx, scaler=None)
print(f"\nFull Dataset : {len(full_dataset)} (graphs)"); print("Sample[0]    :", full_dataset[0])

# Split into train/validation/test
GENERATOR = torch.Generator().manual_seed(42) #; print("\nGenerator initial state:", GENERATOR.get_state())
n_total = len(full_dataset)
n_train = int(0.7 * n_total); n_val   = int(0.15 * n_total); n_test  = n_total - n_train - n_val
train_dataset_idx, val_dataset_idx, test_dataset_idx = torch.utils.data.random_split(
    range(n_total), [n_train, n_val, n_test], generator=GENERATOR
)

def fit_feature_scaler_sample(dataset: IEEEG37Dataset, idx_subset, max_graphs):
    idxs = list(idx_subset)
    if len(idxs) == 0:
        return StandardScalerNP(mean=np.zeros((INPUT_FEATURE_DIMENSION,), dtype=np.float32), std=np.ones((INPUT_FEATURE_DIMENSION,), dtype=np.float32))
    rand_num_generator = np.random.default_rng(42)
    pick_local = rand_num_generator.choice(len(idxs), size=min(max_graphs, len(idxs)), replace=False)
    xs = []
    for j in pick_local:
        data_j = dataset[idxs[j]]  # scaler=None → raw x
        xs.append(data_j.x.numpy())
    x = np.vstack(xs)
    mean = x.mean(axis=0).astype(np.float32)
    std  = x.std(axis=0).astype(np.float32)
    std  = np.clip(std, 1e-9, None)
    return StandardScalerNP(mean, std), x
feature_scaler, x_raw = fit_feature_scaler_sample(full_dataset, train_dataset_idx, max_graphs=100000)
# print("\nFeature Scaler:"); print("mean =", feature_scaler.mean); print("std  =", feature_scaler.std)
# print("\nscaled mean (per feature) ~ 0:\n", feature_scaler.transform(x_raw).mean(axis=0)); print("scaled std  (per feature) ~ 1:\n", feature_scaler.transform(x_raw).std(axis=0))
full_dataset.scaler = feature_scaler

class _Subset(torch.utils.data.Dataset):
    def __init__(self, base, indices):
        self.base = base
        self.indices = list(indices)
    def __len__(self): return len(self.indices)
    def __getitem__(self, i): return self.base[self.indices[i]]

train_dataset = _Subset(full_dataset, train_dataset_idx.indices)
val_dataset   = _Subset(full_dataset, val_dataset_idx.indices)
test_dataset  = _Subset(full_dataset, test_dataset_idx.indices)
print(f"\nTrain Dataset: {len(train_dataset)} (graphs)"); print("Sample[0]    :", train_dataset[0]); print(f"Val   Dataset: {len(val_dataset)} (graphs)");   print("Sample[0]    :", val_dataset[0]); print(f"Test  Dataset: {len(test_dataset)} (graphs)");  print("Sample[0]    :", test_dataset[0])

use_cuda = torch.cuda.is_available(); use_mps  = hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
if use_cuda:
    device = torch.device("cuda")
elif use_mps:
    device = torch.device("mps")
else:
    device = torch.device("cpu")
print("\nUsing device:", device)

pin = bool(use_cuda); num_workers = 0; batch_size = 128 # 🔥 ;32, 64, 128, ...
train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True,  num_workers=num_workers, pin_memory=pin, persistent_workers=(num_workers>0)) # batch_size depends on RAM you have to check on activity monitor
val_loader   = DataLoader(val_dataset,   batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=pin, persistent_workers=(num_workers>0))
test_loader  = DataLoader(test_dataset,  batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=pin, persistent_workers=(num_workers>0))
print(f"\nTrain Loader     : {len(train_loader)} (batches)"); print("Sample[0]        :", next(iter(train_loader))); print(f"Validation Loader: {len(val_loader)} (batches)");   print("Sample[0]        :", next(iter(val_loader))); print(f"Test  Loader     : {len(test_loader)} (batches)");  print("Sample[0]        :", next(iter(test_loader)), "\n"); print("-" * 150)

# ============================================================
# 5) Model
# ============================================================

print("\nInput feature dimension:", INPUT_FEATURE_DIMENSION, "\n"); print("-" * 150)

class GNN3Layer(nn.Module):
    def __init__(self, in_dim, hidden_dim, conv_dim, out_graph_dim, out_node_dim, dropout_p):
        super().__init__()
        heads = 4
        edge_feature_dim = 2 # [r1, x1]

        self.enc   = nn.Linear(in_dim, hidden_dim)
        self.conv1 = GATv2Conv(hidden_dim, conv_dim, heads=heads, concat=True, edge_dim=edge_feature_dim, add_self_loops=True, fill_value=0.0)
        self.bn1   = BatchNorm(conv_dim * heads)
        self.conv2 = GATv2Conv(conv_dim * heads, conv_dim, heads=heads, concat=True, edge_dim=edge_feature_dim, add_self_loops=True, fill_value=0.0)
        self.bn2   = BatchNorm(conv_dim * heads)
        self.dropout_p = dropout_p
        
        final_conv_dim = conv_dim * heads
        self.graph_head = nn.Sequential(nn.Linear(final_conv_dim, final_conv_dim//2), nn.ReLU(), nn.Linear(final_conv_dim//2, out_graph_dim))
        self.node_head  = nn.Sequential(nn.Linear(final_conv_dim, final_conv_dim//2), nn.ReLU(), nn.Linear(final_conv_dim//2, out_node_dim))
        self.graph_to_node_bias = nn.Linear(final_conv_dim, 1)
        nn.init.zeros_(self.graph_to_node_bias.weight)
        nn.init.zeros_(self.graph_to_node_bias.bias)
    
    def forward(self, data):
        x, edge_index, edge_attr = data.x, data.edge_index, data.edge_attr
        batch = getattr(data, "batch", None)
        if batch is None:
            batch = x.new_zeros(x.size(0), dtype=torch.long)
        x = nnf.relu(self.enc(x)) # encode

        # conv block 1
        x = self.conv1(x, edge_index, edge_attr=edge_attr)
        x = self.bn1(x); x = nnf.relu(x); x = nnf.dropout(x, p=self.dropout_p, training=self.training)
        # conv block 2
        x = self.conv2(x, edge_index, edge_attr=edge_attr)
        x = self.bn2(x); x = nnf.relu(x); x = nnf.dropout(x, p=self.dropout_p, training=self.training)
        # node-level head
        y_node_hat = self.node_head(x)   # node-level predictions (shape ≈ [N, out_node_dim])

        # graph head + bias
        g = global_mean_pool(x, batch)               # [B, conv_dim]
        y_graph_hat = self.graph_head(g)             # [B, out_graph_dim]
        bias_per_graph = self.graph_to_node_bias(g)  # [B, 1]
        bias = bias_per_graph[batch]                 # [N, 1]
        y_node_hat = y_node_hat + bias               # apply bias

        if "REF_BUS_IDX" in globals():
            ref_bus_mask = torch.arange(x.size(0), device=x.device) % N_ALL_BUSES == REF_BUS_IDX
            y_node_hat[ref_bus_mask] = 1.0

        return y_graph_hat, y_node_hat
    
# ============================================================
# 6) Train/Eval (AMP-enabled) + Save
# ============================================================

hidden_dim = 256; conv_dim = 256; out_graph_dim = 2; out_node_dim = 1; dropout_p = 0.2 # 🔥
model = GNN3Layer(in_dim=INPUT_FEATURE_DIMENSION, hidden_dim=hidden_dim, conv_dim=conv_dim, out_graph_dim=out_graph_dim, out_node_dim=out_node_dim, dropout_p=dropout_p).to(device)

print(); print("edge_dim conv1 =", getattr(model.conv1, "edge_dim", None)); print("edge_dim conv2 =", getattr(model.conv2, "edge_dim", None))
print("conv1 has lin_edge?", hasattr(model.conv1, "lin_edge") and model.conv1.lin_edge is not None); print("conv2 has lin_edge?", hasattr(model.conv2, "lin_edge") and model.conv2.lin_edge is not None)
print("conv1 uses edge_attr?",any(n.startswith("conv1.lin_edge") for n,_ in model.named_parameters())); print("conv2 uses edge_attr?",any(n.startswith("conv2.lin_edge") for n,_ in model.named_parameters())); print(); print("-" * 150)

#use_compile = bool(use_cuda) and hasattr(torch, "compile")
#if use_compile:
#    model = torch.compile(model); print("\ntorch.compile enabled\n")

w_graph, w_node = 0.04, 0.96 # 🔥 for 70% / 30% desired importance cause for scale is different around 10:1 --> 10x0.04 / 1x0.96 = 5 / 12 = 29.167 / 70
# optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
decay, no_decay = [], []
for name, p in model.named_parameters():
    if not p.requires_grad: continue
    # no weight decay for bias, BN/Norm parameters, and the graph-conditioned bias head
    if p.ndim == 1 or name.endswith(".bias") or ("bn" in name.lower()) or ("norm" in name.lower()) or ("graph_to_node_bias" in name): no_decay.append(p)
    else: decay.append(p)
optimizer = torch.optim.AdamW([{"params": decay,    "weight_decay": 1e-4}, {"params": no_decay, "weight_decay": 0.0}], lr=3e-4)
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=25)

#if use_cuda:
#    grad_scaler = torch.cuda.amp.GradScaler()
#else:
#    grad_scaler = None

@torch.no_grad()
def compute_target_scales(dataset, idxs, max_graphs=2000): # 🔥
    rand_num_generator = np.random.default_rng(0)
    pick = rand_num_generator.choice(len(idxs), size=min(max_graphs, len(idxs)), replace=False)
    graph_list, node_list = [], []
    for j in pick:
        d = dataset[idxs[j]]
        graph_list.append(d.y_graph.numpy())  # [4]
        node_list.append(d.y_node.numpy())    # [N, 3]
    graph_targets_matrix = np.vstack(graph_list)           # [B, 4]
    node_targets_matrix  = np.vstack(node_list)            # [sum_N, 3]
    graph_scale = np.clip(graph_targets_matrix.std(axis=0, ddof=0), 1e-3, None).astype(np.float32)  # shape [4]
    node_scale  = np.clip(node_targets_matrix.std(axis=0, ddof=0), 1e-3, None).astype(np.float32)   # shape [3]
    return torch.tensor(graph_scale), torch.tensor(node_scale)
graph_scale_tensor, node_scale_tensor = compute_target_scales(full_dataset, train_dataset_idx.indices)
graph_scale_tensor = graph_scale_tensor.to(device)  # shape [4]
node_scale_tensor  = node_scale_tensor.to(device)   # shape [3]

def train_one_epoch(model, loader, optimizer, device):
    model.train()
    clip = 1.0
    total, n_graphs = 0.0, 0
    for batch in loader:
        batch = batch.to(device)
        optimizer.zero_grad(set_to_none=True)
        #if grad_scaler is not None:
        #    with torch.cuda.amp.autocast():
        #        y_graph_hat, y_node_hat = model(batch)
        #        loss_graph = torch.mean(torch.abs((y_graph_hat - batch.y_graph) / graph_scale_tensor))
        #        loss_node = torch.mean(torch.abs((y_node_hat - batch.y_node)  / node_scale_tensor))
        #        loss   = 0.5*loss_graph + 0.5*loss_node
        #    grad_scaler.scale(loss).backward(); grad_scaler.unscale_(optimizer)         
        #    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        #    grad_scaler.step(optimizer); grad_scaler.update()
        #else:  # CPU/MPS
        y_graph_hat, y_node_hat = model(batch)
        loss_graph = torch.mean(torch.abs((y_graph_hat - batch.y_graph) / graph_scale_tensor))
        loss_node  = torch.mean(torch.abs((y_node_hat  - batch.y_node ) / node_scale_tensor)) # MAE
        # loss_node = torch.mean(((y_node_hat - batch.y_node) / node_scale_tensor)**2) # MSE
        loss = w_graph * loss_graph + w_node * loss_node

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
        optimizer.step()

        batch_size = batch.y_graph.size(0)
        total     += loss.item() * batch_size
        n_graphs  += batch_size
    return total / max(1, n_graphs)

@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    graph_true_all, graph_pred_all = [], []
    node_true_all, node_pred_all   = [], []
    for batch in loader:
        batch = batch.to(device)
        y_graph_hat, y_node_hat = model(batch)
        graph_true_all.append(batch.y_graph.detach().cpu())  # [B,2]
        graph_pred_all.append(y_graph_hat.detach().cpu())    # [B,2]
        node_true_all.append(batch.y_node.detach().cpu())    # [N,1]
        node_pred_all.append(y_node_hat.detach().cpu())      # [N,1]

    if not graph_true_all:
        return {"graph": None, "node": None, "combo_loss": None}

    graph_true = torch.cat(graph_true_all, dim=0); graph_pred = torch.cat(graph_pred_all, dim=0)
    node_true  = torch.cat(node_true_all, dim=0) ; node_pred  = torch.cat(node_pred_all, dim=0)

    # use scale from train that calculated: graph_scale_tensor, node_scale_tensor
    graph_scale = graph_scale_tensor.detach().cpu()  # shape [2]
    node_scale  = node_scale_tensor.detach().cpu()   # shape [1]

    # Graph metrics
    graph_err  = graph_pred - graph_true
    graph_mae  = torch.mean(torch.abs(graph_err), dim=0)
    graph_mse  = torch.mean(graph_err**2, dim=0)
    graph_rmse = torch.sqrt(graph_mse)
    graph_var  = torch.var(graph_true, dim=0, unbiased=False).clamp_min(1e-12)
    graph_r2_each = 1.0 - graph_mse / graph_var
    graph_r2_mean = float(graph_r2_each.mean())

    # Node metrics
    node_err  = node_pred - node_true
    node_mae  = torch.mean(torch.abs(node_err), dim=0)
    node_mse  = torch.mean(node_err**2, dim=0)
    node_rmse = torch.sqrt(node_mse)
    node_var  = torch.var(node_true, dim=0, unbiased=False).clamp_min(1e-12)
    node_r2_each = 1.0 - node_mse / node_var
    node_r2_mean = float(node_r2_each.mean())

    # NMAE/STD
    # graph_nmae_each = graph_mae / torch.clamp(graph_scale, min=1e-9)
    # node_nmae_each  = node_mae / torch.clamp(node_scale, min=1e-9)
    graph_mean_abs_true = torch.mean(torch.abs(graph_true), dim=0).clamp_min(1e-9)  # shape [2]
    node_mean_abs_true  = 1 # torch.mean(torch.abs(node_true ), dim=0).clamp_min(1e-9)  # shape [1]
    graph_nmae_each = graph_mae / graph_mean_abs_true
    node_nmae_each  = node_mae  / node_mean_abs_true
    graph_nmae_mean = float(graph_nmae_each.mean())
    node_nmae_mean  = float(node_nmae_each.mean())
    nmae_overall    = float((w_graph * graph_nmae_mean) + (w_node * node_nmae_mean))
    r2_overall = float((w_graph * graph_r2_mean) + (w_node * node_r2_mean))

    # Combo loss (L1)
    loss_graph  = torch.mean(torch.abs(graph_err)); loss_node  = torch.mean(torch.abs(node_err))
    combo = w_graph*loss_graph + w_node*loss_node

    # Normalized loss
    loss_graph_norm  = torch.mean(torch.abs(graph_err / torch.clamp(graph_scale, min=1e-9)))
    loss_node_norm   = torch.mean(torch.abs(node_err / torch.clamp(node_scale, min=1e-9)))
    loss_norm = 0.5*loss_graph_norm + 0.5*loss_node_norm

    return {
        "graph": {
            "mae": graph_mae.numpy(), 
            "rmse": graph_rmse.numpy(),
            "r2": graph_r2_mean, 
            "r2_each": graph_r2_each.numpy(),
            "nmae_each": graph_nmae_each.numpy(), 
            "nmae_mean": graph_nmae_mean,
        },
        "node":  {
            "mae": node_mae.numpy(), 
            "rmse": node_rmse.numpy(),
            "r2": node_r2_mean, 
            "r2_each": node_r2_each.numpy(),
            "nmae_each": node_nmae_each.numpy(), 
            "nmae_mean": node_nmae_mean,
        },
        "combo_loss": float(combo.item()),
        "loss_norm":  float(loss_norm.item()),
        "r2_overall": r2_overall,
        "nmae_overall": nmae_overall,
        "denoms": {
            "graph_mean_abs_true": graph_mean_abs_true.numpy(),  # shape [2]
            "node_mean_abs_true":  node_mean_abs_true,   # shape [1]
            "graph_scale_std":     graph_scale.numpy(),          # std
            "node_scale_std":      node_scale.numpy(),
        },
    }

@torch.no_grad()
def print_random_val_row(
    model, val_dataset, device, epoch: int,
    fixed_row: int | None = None,
    graph_scale_tensor: torch.Tensor | None = None,
    num_candidates: int = 256,
    batch_size_scan: int = 64,
):
    # Choose a random graph from validation set
    if fixed_row is not None:
        rand_idx = int(max(0, min(fixed_row, len(val_dataset)-1)))
    else:
        rand_num_generator = np.random.default_rng(seed=epoch * 9973 + 42)
        rand_idx = int(rand_num_generator.integers(0, len(val_dataset)))

    def _fmt(a): return np.array2string(a, precision=3, separator=", ")

    # Randomly sample a subset for scanning (graph-level)
    if num_candidates == -1 or num_candidates >= len(val_dataset):
        candidate_idxs = list(range(len(val_dataset)))
    else:
        rand_num_generator = np.random.default_rng(seed=epoch * 11113 + 7)
        candidate_idxs = rand_num_generator.choice(len(val_dataset), size=min(num_candidates, len(val_dataset)), replace=False).tolist()
    if rand_idx not in candidate_idxs:
        candidate_idxs.append(rand_idx)

    scan_loader = DataLoader(torch.utils.data.Subset(val_dataset, candidate_idxs), batch_size=batch_size_scan, shuffle=False)

    pred_list, true_list, key_sidx = [], [], []
    was_training = model.training
    model.eval()
    for b in scan_loader:
        b = b.to(device)
        ygh, _ = model(b)
        pred_list.append(ygh.detach().cpu())          # [B,2]
        true_list.append(b.y_graph.detach().cpu())    # [B,2]
        if isinstance(b.scenario_idx, torch.Tensor):
            key_sidx.extend([int(x) for x in b.scenario_idx.cpu().tolist()])
        else:
            key_sidx.extend([int(x) for x in list(b.scenario_idx)])
    if was_training:
        model.train()

    G_pred = torch.cat(pred_list, dim=0).numpy()  # [M,2]
    G_true = torch.cat(true_list, dim=0).numpy()  # [M,2]

    mean_abs_true = np.clip(np.mean(np.abs(G_true), axis=0, keepdims=True), 1e-9, None)  # shape [1,2]
    per_row_err = np.mean(np.abs(G_pred - G_true) / mean_abs_true, axis=1)  # NMAE(mean)
    err_name = "row_err(NMAE_mean)"

    i_best  = int(np.argmin(per_row_err))
    i_worst = int(np.argmax(per_row_err))

    print(
        f"Graph-level overview (candidates={len(candidate_idxs)}/{len(val_dataset)}) | metric={err_name}\n"
        f"BEST    : sidx={key_sidx[i_best]}  err={float(per_row_err[i_best]):.4f}\n"
        f"  pred  : [idx_total_p_loss, idx_total_q_loss] = {_fmt(G_pred[i_best])}\n"
        f"  truth : [idx_total_p_loss, idx_total_q_loss] = {_fmt(G_true[i_best])}\n"
        f"WORST   : sidx={key_sidx[i_worst]} err={float(per_row_err[i_worst]):.4f}\n"
        f"  pred  : [idx_total_p_loss, idx_total_q_loss] = {_fmt(G_pred[i_worst])}\n"
        f"  truth : [idx_total_p_loss, idx_total_q_loss] = {_fmt(G_true[i_worst])}\n"
    )

    rng_node = np.random.default_rng(seed=epoch * 22433 + 9)
    node_rand_idx = int(rng_node.integers(0, len(val_dataset)))

    sample = val_dataset[node_rand_idx]
    sample.batch = torch.zeros((sample.x.size(0),), dtype=torch.long)
    sample = sample.to(device)

    sidx_n = int(sample.scenario_idx)

    was_training = model.training
    model.eval()
    _, y_n_hat = model(sample)
    if was_training:
        model.train()

    y_pred_n = y_n_hat.detach().cpu().numpy()        # [N,1]
    y_true_n = sample.y_node.detach().cpu().numpy()  # [N,1]
    abs_err  = np.abs(y_pred_n - y_true_n).reshape(-1)

    abs_err_for_search = abs_err.copy()
    abs_err_for_search[REF_BUS_IDX] = np.inf 
    i_best_node  = int(np.argmin(abs_err_for_search))
    abs_err_for_search[REF_BUS_IDX] = -np.inf
    i_worst_node = int(np.argmax(abs_err_for_search))

    print(f"Node volt check — RANDOM sample row #{node_rand_idx} | sidx={sidx_n} | node_idx= {REF_BUS_IDX} (bus1) = 1 pu\n")
    pv = float(y_pred_n[i_best_node, 0]); tv = float(y_true_n[i_best_node, 0]); ev = abs(pv - tv)
    print(f"BEST    : node_idx={i_best_node:>4} | pred(v)={pv:.4f} | true={tv:.4f} | |err|={ev:.4f}")
    pv = float(y_pred_n[i_worst_node,0]); tv = float(y_true_n[i_worst_node,0]); ev = abs(pv - tv)
    print(f"WORST   : node_idx={i_worst_node:>4} | pred(v)={pv:.4f} | true={tv:.4f} | |err|={ev:.4f}")

    print("\n" + "-" * 150)

# - - - - - - - - -

SELECT_METRIC = os.environ.get("GNN_SELECT_METRIC", "overall").lower()  # 'overall' | 'node'
AUTOSAVE_EVERY = int(os.environ.get("GNN_AUTOSAVE_EVERY", "10"))        # 🔥 # autosave frequency (epochs) 
CKPT_DIR = os.environ.get("GNN_CKPT_DIR", DEFAULT_ARTIFACT_DIR)
BEST_TAG = f"best_{SELECT_METRIC}"

pathlib.Path(CKPT_DIR).mkdir(parents=True, exist_ok=True)

def _save_ckpt(path, model, optimizer, epoch, metrics, note=None, scaler=None):
    def get_plain_state_dict(m): return m._orig_mod.state_dict() if hasattr(m, "_orig_mod") else m.state_dict()
    torch.save({
        "state_dict": get_plain_state_dict(model),
        "optimizer_state": optimizer.state_dict() if optimizer is not None else None,
        "epoch": epoch,
        "metrics": metrics,
        "note": note,
        "input_feature_dimension": INPUT_FEATURE_DIMENSION,
        "n_all_buses": N_ALL_BUSES,
    }, path)

    if scaler is not None:
        stem, _ = os.path.splitext(path); pkl_path = stem + ".pkl"
        with open(pkl_path, "wb") as f: pickle.dump(scaler, f)

DEBUG_FIXED_ROW = os.environ.get("GNN_DEBUG_ROW")
DEBUG_FIXED_ROW = int(DEBUG_FIXED_ROW) if (DEBUG_FIXED_ROW is not None and str(DEBUG_FIXED_ROW).strip() != "") else None

if os.environ.get("GNN_MODE", "train") == "train":
    # selection init (lower is better for NMAE)
    best_selection_value = float("inf")
    best_state = None
    best_epoch = -1
    best_val_m = None
    patience = 100 # 🔥 ;if bad >= patience: break
    bad = 0
    max_epochs = 1200 # 🔥
    saved_epochs = []

    _sel_name = "Node_NMAE" if SELECT_METRIC == "node" else "Overall_NMAE"
    try:
        for epoch in range(1, max_epochs + 1):
            train_loss = train_one_epoch(model, train_loader, optimizer, device)
            val_metrics = evaluate(model, val_loader, device)

            if epoch == 1:
                print("\nGraph mean(|y_true|) =", val_metrics["denoms"]["graph_mean_abs_true"])
                print("Node  (1)            =", val_metrics["denoms"]["node_mean_abs_true"])
                print("Graph STD (train)    =", val_metrics["denoms"]["graph_scale_std"])
                print("Node  STD (train)    =", val_metrics["denoms"]["node_scale_std"]); print(""); print("-" * 150)

            if SELECT_METRIC == "node":
                val_selection_metric = float(val_metrics["node"]["nmae_mean"])  # focus node
            else:
                val_selection_metric = float(val_metrics["nmae_overall"])       # original behavior

            scheduler.step(val_selection_metric)

            improved = val_selection_metric < best_selection_value
            if improved:
                best_selection_value = val_selection_metric
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                best_epoch = epoch
                best_val_m = val_metrics
                saved_epochs.append(epoch)
                bad = 0
                _save_ckpt(os.path.join(CKPT_DIR, f"{BEST_TAG}.pt"), model, optimizer, epoch, val_metrics, note=f"best {_sel_name} so far", scaler=feature_scaler)
            else:
                bad += 1

            graph = val_metrics["graph"]; node = val_metrics["node"]
            def arr_str(a):
                return np.array2string(a, precision=3, separator=", ") if a is not None else "None"
            g_mae_s   = arr_str(graph["mae"]  if graph else None)
            g_rmse_s  = arr_str(graph["rmse"] if graph else None)
            n_mae_s   = arr_str(node["mae"]  if node else None)
            n_rmse_s  = arr_str(node["rmse"] if node else None)
            g_r2_each_s = arr_str(graph["r2_each"])
            n_r2_each_s = arr_str(node["r2_each"])
            g_nmae_each_s = arr_str(graph["nmae_each"])
            n_nmae_each_s = arr_str(node["nmae_each"])

            mark = "✅" if improved else ""
            print(
                f"\n[Epoch {epoch:03d}]{mark} \n\n"
                f"train_loss = {train_loss:.4f} | {_sel_name} ↓ = {val_selection_metric:.5f}\n"
                f"Overall_R2 = {val_metrics['r2_overall']:.4f}\n\n"
                f"[p_loss, q_loss]\n"
                f"Graph_NMAE (each 2) = {g_nmae_each_s} | mean = {graph['nmae_mean']:.4f}\n"  # Graph_NMAE_byStd
                f"Graph_R2 (each 2)   = {g_r2_each_s} | mean = {graph['r2']:.4f}\n"
                f"Graph_MAE  (each 2) = {g_mae_s}\n"
                f"Graph_RMSE (each 2) = {g_rmse_s}\n\n"
                f"[v]\n"
                f"Node_NMAE  (each 1) = {n_nmae_each_s} | mean = {node['nmae_mean']:.4f}\n"
                f"Node_R2 (each 1)    = {n_r2_each_s} | mean = {node['r2']:.4f}\n"
                f"Node_MAE  (each 1)  = {n_mae_s}\n"
                f"Node_RMSE (each 1)  = {n_rmse_s}\n"
            )
            print_random_val_row(model, val_dataset, device, epoch, fixed_row=DEBUG_FIXED_ROW)

            if AUTOSAVE_EVERY > 0 and (epoch % AUTOSAVE_EVERY == 0):
                _save_ckpt(os.path.join(CKPT_DIR, f"autosave_{epoch:03d}.pt"), model, optimizer, epoch, val_metrics, note="periodic autosave", scaler=feature_scaler)

            if bad >= patience:
                print(f"Early stopping @ {epoch}")
                break

    except KeyboardInterrupt:
        _save_ckpt(os.path.join(CKPT_DIR, "interrupt_last.pt"), model, optimizer, epoch, val_metrics, note="keyboard interrupt", scaler=feature_scaler)
        print("\n[SAFE-EXIT] Saved 'interrupt_last.pt'. Bye.")

    # load best in-memory state (keeps old behavior) + report based on selector
    if best_state is not None:
        model.load_state_dict(best_state)
        print(f"\nLoaded best epoch {best_epoch} with {_sel_name}(val) = {best_selection_value:.4f}")

    _test = evaluate(model, test_loader, device)
    print("\nFINAL TEST 📍\n\n")
    def arr_str(a):
        return np.array2string(a, precision=3, separator=", ") if a is not None else "None"
    print(
        f"Overall_NMAE        = {_test['nmae_overall']:.4f}\n"
        f"Overall_R2          = {_test['r2_overall']:.4f}\n\n"
        f"[p_loss, q_loss]\n"
        f"Graph_NMAE (each 2) = {arr_str(_test['graph']['nmae_each'])} | mean = {_test['graph']['nmae_mean']:.4f}\n"
        f"Graph_R2 (each 2)   = {arr_str(_test['graph']['r2_each'])} | mean = {_test['graph']['r2']:.4f}\n"
        f"Graph_MAE  (each 2) = {arr_str(_test['graph']['mae'])}\n"
        f"Graph_RMSE (each 2) = {arr_str(_test['graph']['rmse'])}\n\n"
        f"[v]\n"
        f"Node_NMAE  (each 1) = {arr_str(_test['node']['nmae_each'])} | mean = {_test['node']['nmae_mean']:.4f}\n"
        f"Node_R2 (each 1)    = {arr_str(_test['node']['r2_each'])} | mean = {_test['node']['r2']:.4f}\n"
        f"Node_MAE  (each 1)  = {arr_str(_test['node']['mae'])}\n"
        f"Node_RMSE (each 1)  = {arr_str(_test['node']['rmse'])}\n"
    )

    # persist scaler & final model (unchanged behavior)
    with open(os.path.join(DEFAULT_ARTIFACT_DIR, f"feature_scaler_{graph_no}.pkl"), "wb") as f:
        pickle.dump(feature_scaler, f)

    def get_plain_state_dict(m):
        return m._orig_mod.state_dict() if hasattr(m, "_orig_mod") else m.state_dict()

    torch.save({
        "state_dict": get_plain_state_dict(model),
        "input_feature_dimension": INPUT_FEATURE_DIMENSION,
        "n_all_buses": N_ALL_BUSES,
        "metadata": {
            "feature_def": "[ess_here, p_pct, state(3), g_ess_count, g_p_multiplier, degree, hops_norm, dist_norm, kw_rated, kwh_rated, p_set_kw, g_sum_kw_rated, g_sum_kwh_rated, g_sum_p_set_kw, q_cap]",
            "node_target": "[v_pu]",
            "graph_target": "[idx_total_p_loss, idx_total_q_loss]",
        }
    }, os.path.join(DEFAULT_ARTIFACT_DIR, f"ess_gnn_{graph_no}.pt"))