# =========================
# Setup — IEEE-33 bus, keep ONLY: line_name, from_bus, to_bus, r1, x1
# =========================

import dss
import pandas as pd
pd.set_option("display.max_rows", None)
pd.set_option("display.max_columns", None)
pd.set_option("display.max_colwidth", None)
pd.set_option("display.expand_frame_repr", False)

import numpy as np
import os

# path to your IEEE-33 master file
dss_file = ".../bess_gnn_aro_opendss/ieee33bus/master33.dss"

# OpenDSS bootstrap
dss_engine = dss.DSS
dss_engine.Text.Command = "Clear"
dss_engine.Text.Command = f'Compile "{dss_file}"'

# keep legacy var name for pipeline compatibility
ieee37bus = dss_engine.ActiveCircuit
print('Active circuit name:', ieee37bus.Name)
print('Total buses:', len(ieee37bus.AllBusNames))
print('Total lines:', ieee37bus.Lines.Count)

# =========================
# Helper: normalize bus name
# =========================

def base_bus_name(bus: str) -> str:
    if not isinstance(bus, str):
        return str(bus)
    return bus.split('.')[0]

# =========================
# Collect LINES — ONLY r1/x1 scalars
# =========================

rows = []
lines = ieee37bus.Lines
ok = lines.First
while True:
    name = lines.Name
    if not name:
        break

    bus1 = base_bus_name(lines.Bus1)
    bus2 = base_bus_name(lines.Bus2)

    r1 = float(lines.R1)
    x1 = float(lines.X1)

    rows.append({
        'line_name': name,
        'from_bus': bus1,
        'to_bus': bus2,
        'r1': r1,
        'x1': x1,
    })

    if lines.Next == 0:
        break

df = pd.DataFrame(rows)
print('Collected line edges:', df.shape)

# =========================
# Clean & sort
# =========================

# drop duplicates & self-loops
before = len(df)
df = df.drop_duplicates(subset=['line_name','from_bus','to_bus']).reset_index(drop=True)
after = len(df)
print(f'De-duplicated: {before} -> {after}')

bad = df[df['from_bus'] == df['to_bus']]
if not bad.empty:
    print('Warning: self-loop lines found (will be dropped):', len(bad))
    df = df[df['from_bus'] != df['to_bus']].reset_index(drop=True)

# convert from_bus and to_bus to numeric if possible for proper numeric sorting
df['from_bus_num'] = pd.to_numeric(df['from_bus'], errors='coerce')
df['to_bus_num'] = pd.to_numeric(df['to_bus'], errors='coerce')

# sort numerically by from_bus then to_bus
df = df.sort_values(by=['from_bus_num','to_bus_num']).reset_index(drop=True)

# drop helper numeric columns
df = df.drop(columns=['from_bus_num','to_bus_num'])

# =========================
# Save CSV — minimal schema
# =========================

SAVE_DIR = ".../bess_gnn_aro_opendss/powerflow_gnn/dataset"
edges_path = os.path.join(SAVE_DIR, "edges_ieee33.csv")
df.to_csv(edges_path, index=False, encoding='utf-8')
print('✅ Edges saved (minimal columns, sorted numerically by from_bus→to_bus):', edges_path)
