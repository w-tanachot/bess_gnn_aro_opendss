#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Quick DSS one-line visualizer (no OpenDSS required)
- Parses 'new line/transformer/xfmr ... bus1=... bus2=...' (and simple winding= bus= ... for transformers)
- Follows 'redirect ...' inclusions (relative paths)
- Draws a connectivity one-line (auto-layout) similar to a quick pandapower net plot

Usage:
  python plot_dss_oneline.py --dss path/to/main.dss --out out.png --root SUBSTATION
"""
import re, argparse
from pathlib import Path
import networkx as nx
import matplotlib.pyplot as plt
from collections import deque

def read_with_redirects(main_path: Path, visited=None):
    if visited is None: visited = set()
    main_path = main_path.resolve()
    if main_path in visited or not main_path.exists():
        return ""
    visited.add(main_path)
    content = main_path.read_text(errors="ignore")
    acc = [content]
    for m in re.finditer(r'^\s*redirect\s+("?)([^"\n\r]+)\1\s*$', content, flags=re.I|re.M):
        rel = m.group(2).strip()
        inc = (main_path.parent / rel).resolve()
        if inc.exists():
            acc.append(read_with_redirects(inc, visited))
    return "\n".join(acc)

ELEM_RE = re.compile(r'^\s*(new|edit)\s+(line|transformer|xfmr)\.([^\s]+)\s+(.*?)\s*$',
                     flags=re.I|re.M)

def parse_params(s: str):
    params = {}
    for k,v in re.findall(r'(\w+)\s*=\s*("[^"]+"|\'[^\']+\'|[^\s]+)', s):
        params[k.lower()] = v.strip().strip('"').strip("'")
    return params

def base_bus(name: str):
    if not name: return None
    return name.split(".")[0]

def build_graph(all_text: str):
    G = nx.Graph()
    for m in ELEM_RE.finditer(all_text):
        kind = m.group(2).lower()
        p = parse_params(m.group(4))
        b1 = p.get("bus1") or p.get("bus")
        b2 = p.get("bus2")
        if kind in ("transformer", "xfmr") and (not b1 or not b2):
            wind = re.findall(r'winding\s*=\s*([0-9]+)\s+bus\s*=\s*([^\s]+)', m.group(4), flags=re.I)
            by_w = {w:b for w,b in wind}
            if "1" in by_w and "2" in by_w:
                b1, b2 = by_w["1"], by_w["2"]
        b1b, b2b = base_bus(b1), base_bus(b2)
        if b1b and b2b and b1b != b2b:
            if not G.has_edge(b1b, b2b):
                G.add_edge(b1b, b2b, kinds=set([kind]))
            else:
                G[b1b][b2b]["kinds"].add(kind)
    return G

def radial_layout(G: nx.Graph, root=None):
    if root is None:
        # pick a plausible root
        candidates = [n for n in G.nodes if re.search(r'(sub|source|head|swing|slack|sourcebus|bus1|bus_1)', n, re.I)]
        root = candidates[0] if candidates else max(G.degree, key=lambda x:x[1])[0]
    layers, seen = {}, {root}
    q = deque([(root,0)])
    while q:
        n,l = q.popleft()
        layers[n] = l
        for nb in G.neighbors(n):
            if nb not in seen:
                seen.add(nb); q.append((nb,l+1))
    by_layer = {}
    for n,l in layers.items():
        by_layer.setdefault(l, []).append(n)
    pos = {}
    for l, nodes in by_layer.items():
        nodes = sorted(nodes)
        for i,n in enumerate(nodes):
            pos[n] = (l, -i)
    # place disconnected components (if any)
    for n in G.nodes:
        if n not in pos:
            pos[n] = (0, -len(pos))
    return pos, root

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dss", required=True, help="Path to main .dss")
    ap.add_argument("--out", default="one_line.png", help="Output image")
    ap.add_argument("--root", default=None, help="Root/substation bus name (optional)")
    args = ap.parse_args()

    text = read_with_redirects(Path(args.dss))
    if not text.strip():
        raise SystemExit(f"Cannot read {args.dss} or its includes.")
    G = build_graph(text)
    if G.number_of_edges() == 0:
        raise SystemExit("No edges parsed. The DSS may use constructs this parser doesn't cover.")

    pos, root = radial_layout(G, root=args.root)
    plt.figure(figsize=(14,10))
    nx.draw(G, pos, with_labels=True, node_size=550, font_size=8)
    plt.title(f"One-line connectivity (root: {root})")
    plt.tight_layout()
    plt.savefig(args.out, dpi=220)
    print(f"Saved: {args.out}")

if __name__ == "__main__":
    import sys
    if len(sys.argv) == 1:
        sys.argv += [
            "--dss",
            "/Users/aunpatar/Documents/Coding Project/Optimal Placement, Sizing, and Scheduling of BESS in Distribution Systems Using an OpenDSS-Based GNN and ARO/IEEE33Bus/master33.dss",
            "--out",
            "ieee33_oneline.png",
        ]
    main()