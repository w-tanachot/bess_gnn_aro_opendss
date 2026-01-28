import dss

import pandas as pd; pd.set_option("display.max_rows", None); pd.set_option("display.max_columns", None); pd.set_option("display.max_colwidth", None); pd.set_option("display.expand_frame_repr", False)

import numpy as np
import time

import os, uuid, random, math

time_start = time.time()

# ============================================================
# Paths & DSS bootstrap — IEEE-33 version
# ============================================================

dss_file = ".../bess_gnn_aro_opendss/ieee33bus/master33.dss"
dss_engine = dss.DSS
_dss_text = dss_engine.Text
_dss_text.Command = "Clear"
_dss_text.Command = f'Compile "{dss_file}"'

ieee33bus = dss_engine.ActiveCircuit

BUS_LIST = list(ieee33bus.AllBusNames)
BUS_INDEX = {name: i for i, name in enumerate(BUS_LIST)}

EXCLUDED_BUSES = {"sourcebus"}

# ============================================================
# Base Case
# ============================================================

def get_output_bus_voltage_ln():
    ac = ieee33bus
    set_active_bus = ac.SetActiveBus
    buses = BUS_LIST  # feeder order already

    rows = []
    for bus in buses:
        set_active_bus(bus)
        vpa = ac.Buses.puVmagAngle  # [V1, ang1, V2, ang2, ...]
        n = (len(vpa) // 2)
        rec = {"Bus": bus}
        for i in range(n):
            rec[f"V(pu) Ph-{i+1}"] = vpa[2*i]
            rec[f"Angle Ph-{i+1}"] = vpa[2*i + 1]
        rows.append(rec)

    df_voltage_ln = pd.DataFrame(rows)

    column_order = [
        "V(pu) Ph-1", "Angle Ph-1",
        "V(pu) Ph-2", "Angle Ph-2",
        "V(pu) Ph-3", "Angle Ph-3",
    ]
    existing = [c for c in column_order if c in df_voltage_ln.columns]
    others = [c for c in df_voltage_ln.columns if c not in (['Bus'] + existing)]
    df_voltage_ln = df_voltage_ln[['Bus'] + existing + others]

    df_voltage_ln.reset_index(drop=True, inplace=True)
    return df_voltage_ln


# ============================================================
# Install ESS
# ============================================================

ESS_CATALOG = { # https://atb.nrel.gov/electricity/2024/commercial_battery_storage
    "LFP_CI_400kW_1600kWh_4h": {"kw_rated": 400, "kwh_rated": 1600, "cost_per_kw": 97.5, "cost_per_kwh": 199, "fom_rate": 0.025,},
    #"LFP_CI_500kW_2000kWh_4h": {"kw_rated": 500, "kwh_rated": 2000, "cost_per_kw": 97.5, "cost_per_kwh": 199, "fom_rate": 0.025},
    "LFP_CI_600kW_2400kWh_4h": {"kw_rated": 600, "kwh_rated": 2400, "cost_per_kw": 97.5, "cost_per_kwh": 199, "fom_rate": 0.025},
    #"LFP_CI_750kW_3000kWh_4h": {"kw_rated": 750, "kwh_rated": 3000, "cost_per_kw": 97.5, "cost_per_kwh": 199, "fom_rate": 0.025},
    "LFP_CI_900kW_3600kWh_4h": {"kw_rated": 900, "kwh_rated": 3600, "cost_per_kw": 97.5, "cost_per_kwh": 199, "fom_rate": 0.025},
    #"LFP_CI_1000kW_4000kWh_4h": {"kw_rated": 1000, "kwh_rated": 4000, "cost_per_kw": 97.5, "cost_per_kwh": 199, "fom_rate": 0.025},
    #"LFP_CI_1200kW_4800kWh_4h": {"kw_rated": 1200, "kwh_rated": 4800, "cost_per_kw": 97.5, "cost_per_kwh": 199, "fom_rate": 0.025},
    "LFP_CI_1500kW_6000kWh_4h": {"kw_rated": 1500, "kwh_rated": 6000, "cost_per_kw": 97.5, "cost_per_kwh": 199, "fom_rate": 0.025},
    #"LFP_CI_1800kW_7200kWh_4h": {"kw_rated": 1800, "kwh_rated": 7200, "cost_per_kw": 97.5, "cost_per_kwh": 199, "fom_rate": 0.025},
    "LFP_CI_2000kW_8000kWh_4h": {"kw_rated": 2000, "kwh_rated": 8000, "cost_per_kw": 97.5, "cost_per_kwh": 199, "fom_rate": 0.025},
}

def install_ess(
    dss_engine,
    dss_file,
    storage_name,
    ess_bus,
    kv_ll,
    kw_rated,
    kwh_rated,
    soc_percent,
    state,
    p_percent,
    p_multiplier,
    q_fraction_cap,
    q_auto=True,
    reset_compile=True
):
    ac = dss_engine.ActiveCircuit
    txt = dss_engine.Text

    if reset_compile:
        txt.Command = "Clear"
        txt.Command = f'Compile "{dss_file}"'
        txt.Command = f"Set LoadMult={p_multiplier:.6f}"
    else:
        txt.Command = f"Set LoadMult={p_multiplier:.6f}"

    kwh_stored = float(kwh_rated) * float(soc_percent) / 100.0
    txt.Command = (
        f"New Storage.{storage_name} phases=3 bus1={ess_bus} conn=delta "
        f"kV={kv_ll} kWRated={kw_rated} "
        f"kWhRated={kwh_rated} kWhStored={kwh_stored} "
        f"%stored={soc_percent} state={state} "
        f"%R=0.5 %X=1.0 "
    )
    kva_factor = 1.0
    txt.Command = f"Edit Storage.{storage_name} kVA={kva_factor*kw_rated:.6f}"

    try:
        txt.Command = f"Edit Storage.{storage_name} PFPriority=no"
    except Exception:
        pass

    txt.Command = f"Edit Storage.{storage_name} state=idling kvar=0"
    txt.Command = "Solve"

    ac.SetActiveBus(ess_bus)
    vpa0 = ac.ActiveBus.puVmagAngle
    v_base = [float(vpa0[i]) for i in range(0, len(vpa0), 2)] or [1.0]
    v_base = [round(v, 4) for v in v_base]
    v_base_avg = round(sum(v_base)/len(v_base), 4)

    st = state.strip().lower()
    if st == "discharging":
        txt.Command = f"Edit Storage.{storage_name} state=discharging %Discharge={p_percent} kvar=0"
    elif st == "charging":
        txt.Command = f"Edit Storage.{storage_name} state=charging %Charge={p_percent} kvar=0"
    else:
        txt.Command = f"Edit Storage.{storage_name} state=idling kvar=0"

    txt.Command = "Solve"

    ac.SetActiveElement(f"Storage.{storage_name}")
    pqs_pre = ac.ActiveCktElement.Powers
    ac.SetActiveBus(ess_bus)
    vpa_pre = ac.ActiveBus.puVmagAngle
    v_pre = [float(vpa_pre[i]) for i in range(0, len(vpa_pre), 2)] or [1.0]
    v_pre = [round(v, 4) for v in v_pre]
    v_pre_avg = round(sum(v_pre)/len(v_pre), 4)

    P_pre_total = (pqs_pre[0] if len(pqs_pre) > 0 else 0.0) \
                + (pqs_pre[2] if len(pqs_pre) > 2 else 0.0) \
                + (pqs_pre[4] if len(pqs_pre) > 4 else 0.0)
    P_abs = abs(P_pre_total)
    S = float(kva_factor) * float(kw_rated)
    q_max = math.sqrt(S*S - P_abs*P_abs) if P_abs < S - 1e-6 else 0.0
    q_max = float(q_fraction_cap) * q_max

    q_output = 0.0
    idling_mode = "off"
    idling_kvar = 0.0
    v_low, v_high = 0.95, 1.05

    if st == "idling":
        if idling_mode == "off":
            txt.Command = f"Edit Storage.{storage_name} kvar=0"
        elif idling_mode == "fixed":
            q_output = max(-q_max, min(float(idling_kvar), q_max))
            txt.Command = f"Edit Storage.{storage_name} kvar={q_output:.6f}"
        elif idling_mode == "volt-var" and q_auto:
            vpu_c = max(v_low, min(v_pre_avg, v_high))
            q_des = float(np.interp(vpu_c, [v_low, 1.00, v_high], [-q_max, 0.0, +q_max]))
            q_output = max(-q_max, min(q_des, q_max))
            txt.Command = f"Edit Storage.{storage_name} kvar={q_output:.6f}"
        else:
            txt.Command = f"Edit Storage.{storage_name} kvar=0"
    else:
        if q_auto:
            vpu_c = max(v_low, min(v_pre_avg, v_high))
            q_des = float(np.interp(vpu_c, [v_low, 1.00, v_high], [-q_max, 0.0, +q_max]))
            q_output = max(-q_max, min(q_des, q_max))
            txt.Command = f"Edit Storage.{storage_name} kvar={-q_output:.6f}"
        else:
            txt.Command = f"Edit Storage.{storage_name} kvar=0"

    txt.Command = "Solve"

    ac.SetActiveElement(f"Storage.{storage_name}")
    pqs = ac.ActiveCktElement.Powers
    ac.SetActiveBus(ess_bus)
    vpa2 = ac.ActiveBus.puVmagAngle
    v_post = [float(vpa2[i]) for i in range(0, len(vpa2), 2)] or [1.0]
    v_post = [round(v, 4) for v in v_post]
    v_post_avg = round(sum(v_post)/len(v_post), 4)

    rows, p_sum, q_sum = [], 0.0, 0.0
    for scenario_idx, ph in zip(range(0, 6, 2), "ABC"):
        p = round(pqs[scenario_idx], 2)   if scenario_idx     < len(pqs) else 0.0
        q = round(pqs[scenario_idx+1], 2) if scenario_idx + 1 < len(pqs) else 0.0
        vb = v_base[scenario_idx//2] if (scenario_idx//2) < len(v_base) else None
        vp = v_pre[scenario_idx//2]  if (scenario_idx//2) < len(v_pre)  else None
        vf = v_post[scenario_idx//2] if (scenario_idx//2) < len(v_post) else None
        rows.append({
            "State": state.upper(),
            "Phase": ph,
            "kW": p,
            "kVAr": q,
            "V_base(pu)": vb,
            "V_pre(pu)": vp,
            "V(pu)": vf,
            "p_multiplier": p_multiplier,
            "q_fraction_cap": float(q_fraction_cap),
        })
        p_sum += p; q_sum += q

    rows.append({
        "State": state.upper(),
        "Phase": "TOTAL",
        "kW": round(p_sum, 2),
        "kVAr": round(q_sum, 2),
        "V_base(pu)": v_base_avg,
        "V_pre(pu)": v_pre_avg,
        "V(pu)": v_post_avg,
        "p_multiplier": p_multiplier,
        "q_fraction_cap": float(q_fraction_cap)
    })
    df_ess = pd.DataFrame(rows)

    p_percent_str = f"{p_percent:.1f}%" if st != "idling" else "N/A"
    print(f"✅ {storage_name} installed at bus {ess_bus} (state={state.UPPER() if hasattr(state, 'UPPER') else state.upper()})")
    print(f"🔋 kWhStored = {kwh_stored:.2f} | SOC = {soc_percent:.1f}%")
    print(f"⚡ Set by %: {p_percent_str} of {kw_rated} kW | P = {p_sum:.2f} kW")
    print(
        f"🧰 Q-auto = {'ON' if (q_auto or 'volt-var'=='volt-var' and False) else 'OFF'} | "
        f"S (Inverter) = {kva_factor*kw_rated:.1f} kVA | "
        f"Q = {q_sum:.2f} kVAr | Q Max={q_max:.2f} | "
        f"Q_fraction_cap={q_fraction_cap:.2f} | "
        f"LoadMult = {p_multiplier}"
    )

    return df_ess


# ============================================================
# Power Output Detail
# ============================================================

def get_total_loss(ac):
    loss_W, loss_var = ac.Losses
    P_loss_kW   = loss_W / 1000.0
    Q_loss_kVAr = loss_var / 1000.0

    P_source, Q_source = ac.TotalPower
    P_source = -P_source
    Q_source = -Q_source

    loss_pct_p = (P_loss_kW / P_source * 100.0) if abs(P_source) > 1e-6 else 0.0
    loss_pct_q = (abs(Q_loss_kVAr) / abs(Q_source) * 100.0) if abs(Q_source) > 1e-6 else 0.0

    assert P_loss_kW >= -1.0, f"Unexpected negative P_loss {P_loss_kW:.2f} kW"

    print(
        f"🔎 Total Loss = {P_loss_kW:.2f} kW, {Q_loss_kVAr:.2f} kVAr "
        f"(P-loss {loss_pct_p:.2f}% of {P_source:.2f} kW | "
        f"Q-loss {loss_pct_q:.2f}% of {Q_source:.2f} kVAr source)"
    )

    return {
        "P_loss_net_kW": round(P_loss_kW, 3),
        "Q_loss_net_kVAr": round(Q_loss_kVAr, 3),
        "P_source_kW": round(P_source, 3),
        "Q_source_kVAr": round(Q_source, 3),
        "P_loss_percent": round(loss_pct_p, 3),
        "Q_loss_percent": round(loss_pct_q, 3),
    }


def get_total_load(ac):
    P_sum, Q_sum = 0.0, 0.0
    loads = ac.Loads
    if loads.First > 0:
        while True:
            name = loads.Name
            ac.SetActiveElement(f"Load.{name}")
            tp = ac.ActiveCktElement.TotalPowers
            if len(tp) >= 2:
                P_sum += tp[0]
                Q_sum += tp[1]
            if not loads.Next > 0:
                break
    S = (P_sum**2 + Q_sum**2) ** 0.5
    pf = (P_sum / S) if S > 1e-9 else 0.0
    return {
        "P_load_kW": round(P_sum, 3),
        "Q_load_kVAr": round(Q_sum, 3),
        "S_load_kVA": round(S, 3),
        "PF_load": round(pf, 6),
    }


# ============================================================
# GNN Dataset Builder (now emits v_pu, angle only)
# ============================================================

SAVE_DIR = ".../bess_gnn_aro_opendss/powerflow_gnn/dataset"
os.makedirs(SAVE_DIR, exist_ok=True)

def generate_gnn_dataset(n_samples=None, seed=123):
    rng = np.random.default_rng(seed)
    all_buses_pool = [b for b in BUS_LIST if str(b).lower() not in {x.lower() for x in EXCLUDED_BUSES}]
    rows_all = []

    for scenario_idx in range(1, (n_samples or 0) + 1):
        print(f"\n==================== SCENARIO {scenario_idx} ====================\n")

        ess_count = int(rng.integers(0, 4 + 1))
        def sample_p_multiplier(rng):
            r = rng.random()
            if r < 0.20:
                val = rng.integers(0, 600 + 1) / 1000.0
            elif r < 0.80:
                val = rng.integers(600, 1300 + 1) / 1000.0
            else:
                val = rng.integers(1300, 1500 + 1) / 1000.0
            return float(round(val, 2))
        p_multiplier = sample_p_multiplier(rng)
        # p_multiplier = float(round(rng.integers(0, 1500 + 1) / 1000.0, 2))
        q_fraction_cap = float(rng.choice([0.0, 0.30, 0.50, 0.70, 0.90]))

        if ess_count == 0:
            _dss_text.Command = "Clear"
            _dss_text.Command = f'Compile "{dss_file}"'
            _dss_text.Command = f"Set LoadMult={p_multiplier:.6f}"
            _dss_text.Command = "Solve"                 

            df_volt = get_output_bus_voltage_ln()
            loss_result = get_total_loss(ieee33bus)
            load_result = get_total_load(ieee33bus)

            df_volt["scenario_id"]  = str(uuid.uuid4())
            df_volt["scenario_idx"] = scenario_idx
            df_volt["ess_count"]    = 0
            df_volt["ess_buses"]    = ""
            df_volt["models"]       = ""
            df_volt["states"]       = ""
            df_volt["p_percents"]   = ""
            df_volt["p_multiplier"] = p_multiplier
            df_volt["q_fraction_cap"] = q_fraction_cap
            df_volt["q_auto"]       = True

            df_volt["ess_p_total_kW"]   = 0.0
            df_volt["ess_q_total_kVAr"] = 0.0

            df_volt["idx_total_p_loss"]     = loss_result["P_loss_net_kW"]
            df_volt["idx_total_q_loss"]     = loss_result["Q_loss_net_kVAr"]
            df_volt["idx_total_p_loss_pct"] = loss_result["P_loss_percent"]
            df_volt["idx_total_q_loss_pct"] = loss_result["Q_loss_percent"]
            df_volt["idx_total_p_source"]   = loss_result["P_source_kW"]
            df_volt["idx_total_q_source"]   = loss_result["Q_source_kVAr"]

            df_volt["idx_total_p_load"]     = load_result["P_load_kW"]
            df_volt["idx_total_q_load"]     = load_result["Q_load_kVAr"]

            rows_all.append(df_volt)
            continue

        ess_buses = list(rng.choice(all_buses_pool, size=min(ess_count, len(all_buses_pool)), replace=False))
        ess_P_sum, ess_Q_sum = 0.0, 0.0
        models_used, states_used, pperc_used = [], [], []

        for j, set_ess_bus in enumerate(ess_buses):
            ieee33bus.SetActiveBus(set_ess_bus)
            set_kv_ln = ieee33bus.ActiveBus.kVBase
            set_kv_ll = set_kv_ln * math.sqrt(3.0)

            selected_model = random.choice(list(ESS_CATALOG.keys()))
            st = random.choice(["discharging","charging","idling"])
            pperc = 0 if st == "idling" else random.choice([0,5,10,15,20,25,50,75,85,90,95,100])
            spec = ESS_CATALOG[selected_model]

            df_ess = install_ess(
                dss_engine,
                dss_file,
                storage_name=f"{set_ess_bus}_{selected_model}",
                ess_bus=set_ess_bus,
                kv_ll=set_kv_ll,
                kw_rated=spec["kw_rated"],
                kwh_rated=spec["kwh_rated"],
                soc_percent=25.0,
                state=st,
                p_percent=float(pperc),
                p_multiplier=p_multiplier,
                q_auto=True,
                q_fraction_cap=q_fraction_cap,
                reset_compile=(j==0),
            )

            rec = df_ess.loc[df_ess["Phase"]=="TOTAL"].iloc[0].to_dict()
            ess_P_sum += float(rec.get("kW", 0.0))
            ess_Q_sum += float(rec.get("kVAr", 0.0))
            models_used.append(selected_model)
            states_used.append(st)
            pperc_used.append(pperc)

        df_volt = get_output_bus_voltage_ln()
        loss_result = get_total_loss(ieee33bus)
        load_result = get_total_load(ieee33bus)

        df_volt["scenario_id"]  = str(uuid.uuid4())
        df_volt["scenario_idx"] = scenario_idx
        df_volt["ess_count"]    = len(ess_buses)
        df_volt["ess_buses"]    = ";".join(map(str, ess_buses))
        df_volt["models"]       = ";".join(models_used)
        df_volt["states"]       = ";".join(states_used)
        df_volt["p_percents"]   = ";".join(map(str, pperc_used))
        df_volt["p_multiplier"] = p_multiplier
        df_volt["q_fraction_cap"] = q_fraction_cap
        df_volt["q_auto"]       = True

        df_volt["ess_p_total_kW"]   = round(ess_P_sum, 3)
        df_volt["ess_q_total_kVAr"] = round(ess_Q_sum, 3)

        df_volt["idx_total_p_loss"]     = loss_result["P_loss_net_kW"]
        df_volt["idx_total_q_loss"]     = loss_result["Q_loss_net_kVAr"]
        df_volt["idx_total_p_loss_pct"] = loss_result["P_loss_percent"]
        df_volt["idx_total_q_loss_pct"] = loss_result["Q_loss_percent"]
        df_volt["idx_total_p_source"]   = loss_result["P_source_kW"]
        df_volt["idx_total_q_source"]   = loss_result["Q_source_kVAr"]
        df_volt["idx_total_p_load"]     = load_result["P_load_kW"]
        df_volt["idx_total_q_load"]     = load_result["Q_load_kVAr"]

        rows_all.append(df_volt)

    df_out = pd.concat(rows_all, ignore_index=True) if rows_all else pd.DataFrame()

    if "p_multiplier" in df_out.columns:
        df_out["p_multiplier"] = df_out["p_multiplier"].astype(float).round(2)
    for c in ["V(pu) Ph-1","Angle Ph-1","V(pu) Ph-2","Angle Ph-2","V(pu) Ph-3","Angle Ph-3"]:
        if c in df_out.columns:
            df_out[c] = df_out[c].astype(float).round(4)

    # --- Rename phase columns to a/b/c then collapse to v_pu, angle ---
    rename_map = {
        "Bus": "bus",
        "V(pu) Ph-1": "v_pu_a",
        "Angle Ph-1": "angle_a",
        "V(pu) Ph-2": "v_pu_b",
        "Angle Ph-2": "angle_b",
        "V(pu) Ph-3": "v_pu_c",
        "Angle Ph-3": "angle_c",
    }
    df_out = df_out.rename(columns=rename_map)

    # Collapse per-phase -> single columns (mean over existing phases)
    v_cols = [c for c in ["v_pu_a","v_pu_b","v_pu_c"] if c in df_out.columns]
    ang_cols = [c for c in ["angle_a","angle_b","angle_c"] if c in df_out.columns]
    if v_cols:
        df_out["v_pu"] = df_out[v_cols].mean(axis=1).round(4)
    else:
        df_out["v_pu"] = np.nan
    if ang_cols:
        df_out["angle"] = df_out[ang_cols].mean(axis=1).round(4)
    else:
        df_out["angle"] = np.nan

    # Drop per-phase columns (keep only v_pu, angle)
    df_out = df_out.drop(columns=["v_pu_a","v_pu_b","v_pu_c","angle_a","angle_b","angle_c"], errors="ignore")

    # Reorder columns (front columns now use v_pu, angle)
    front_cols = [
        "scenario_id","scenario_idx",
        "ess_count","ess_buses","models","states","p_percents",
        "p_multiplier","q_fraction_cap","q_auto",
        "bus","v_pu","angle",
        "idx_total_p_loss","idx_total_q_loss","idx_total_p_loss_pct","idx_total_q_loss_pct",
        "idx_total_p_source","idx_total_q_source",
        "idx_total_p_load","idx_total_q_load",
    ]
    cols = [c for c in front_cols if c in df_out.columns] + [c for c in df_out.columns if c not in front_cols]
    if not df_out.empty:
        df_out = df_out[cols]

    label_cols = [
        "ess_p_total_kW","ess_q_total_kVAr",
        "idx_total_p_loss","idx_total_q_loss","idx_total_p_loss_pct","idx_total_q_loss_pct",
        "idx_total_p_source","idx_total_q_source",
        "idx_total_p_load","idx_total_q_load",
    ]

    if not df_out.empty:
        df_labels = (
            df_out[["scenario_id","scenario_idx"] + label_cols]
            .drop_duplicates()
            .sort_values(["scenario_idx"])
            .reset_index(drop=True)
        )
    else:
        df_labels = pd.DataFrame(columns=["scenario_id","scenario_idx"] + label_cols)

    df_nodes = df_out.drop(columns=label_cols, errors='ignore')

    nodes_name  = f"nodes_ieee33_{df_labels.shape[0]}graphs.csv"
    labels_name = f"labels_ieee33_{df_labels.shape[0]}graphs.csv"
    nodes_path  = os.path.join(SAVE_DIR, nodes_name)
    labels_path = os.path.join(SAVE_DIR, labels_name)

    df_nodes.to_csv(nodes_path,  index=False, encoding="utf-8")
    df_labels.to_csv(labels_path, index=False, encoding="utf-8")

    print(f"\n✅ GNN nodes saved : {nodes_path}")
    print(f"✅ GNN labels saved: {labels_path}")

    return (nodes_path, labels_path), df_out


# Example direct call
path, df = generate_gnn_dataset(n_samples=1000)
# path, df = generate_gnn_dataset()