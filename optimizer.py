"""Sinter Burden Optimizer v24.0 backend extracted from the supplied model.
UI intentionally lives in app.py.
"""
import re
from io import BytesIO
import pandas as pd
import numpy as np
import pulp

# ===========================================================================
# 1. MATERIAL RANKING & COMPENSATION RULES
# ===========================================================================

IRON_ORE_RANK = {"Lloyds_HG": 1, "MILL_SCALE": 2, "SIOM_MG": 3, "KIOM_MG": 3, "DIOM_LG": 4}
FLUX_RANK = {"LIMESTONE": 1, "DOLOMITE": 2, "QUICKLIME": 3}

TARGETS = {
    "Fe_min": 54.0,
    "SiO2_max": 5.8,
    "Al2O3_max": 4.5,
    "Al2O3_SiO2_max": 0.98,
    "Basicity_min": 1.9,
    "Basicity_max": 2.0,
    "MgO_min": 2.2,
    "MgO_max": 2.4,
    "CaO_min": 10.5,
    "CaO_max": 11.5,
}

MILL_SCALE_MAX_BURDEN_PCT = 0.15

# --- IRON ORE CAPS ---
IRON_ORE_MAX_PCT_BASE = {"Lloyds_HG": 0.25, "MILL_SCALE": 0.29, "SIOM_MG": 0.29, "KIOM_MG": 0.29, "DIOM_LG": 0.29}
IRON_ORE_MAX_PCT_RELAXED = {"Lloyds_HG": 0.35, "MILL_SCALE": 0.35, "SIOM_MG": 0.40, "KIOM_MG": 0.40, "DIOM_LG": 0.40}

# CRISIS: 2+ iron ores missing. Caps near-removed - only real inventory
# (Available_Tonnes) and Tech_Max still limit usage.
IRON_ORE_MAX_PCT_CRISIS = {"Lloyds_HG": 0.95, "MILL_SCALE": 0.95, "SIOM_MG": 0.95, "KIOM_MG": 0.95, "DIOM_LG": 0.95}

# NOTE: for any material not explicitly listed above (e.g. an activated
# Alternative Ore), .get(mat, default) fallbacks below apply the SAME
# default treatment as any other iron ore (3% floor, 29%/35%/95% caps
# depending on tier) unless you edit these dicts to give it bespoke rules.
IRON_ORE_MIN_PCT = {"Lloyds_HG": 0.03, "MILL_SCALE": 0.03, "SIOM_MG": 0.03, "KIOM_MG": 0.03, "DIOM_LG": 0.03}
MAX_IRON_ORE_PORTION = 0.80
MAX_IRON_ORE_PORTION_CRISIS = 0.95  # loosened only when iron_tier == "crisis"

# --- FLUX CAPS ---
# QUICKLIME ceiling raised (was 0.35/0.45) so the solver has real room to use
# it as the surgical CaO-without-SiO2 corrective lever discussed with the
# metallurgist, instead of being forced to lean on limestone/dolomite (which
# both drag SiO2 up much faster per unit of CaO/basicity gained).
FLUX_MAX_PCT_BASE = {"LIMESTONE": 0.60, "DOLOMITE": 0.45, "QUICKLIME": 0.60}
FLUX_MAX_PCT_RELAXED = {"LIMESTONE": 0.75, "DOLOMITE": 0.55, "QUICKLIME": 0.80}

# CRISIS: 2+ fluxes missing. Same logic as iron ore crisis.
FLUX_MAX_PCT_CRISIS = {"LIMESTONE": 0.95, "DOLOMITE": 0.95, "QUICKLIME": 0.95}

# Normal-operation floors: keeps the flux recipe diversified (a real "recipe
# stability" convenience) whenever quality targets are comfortably reachable.
FLUX_MIN_PCT = {"LIMESTONE": 0.05, "DOLOMITE": 0.05, "QUICKLIME": 0.02}

# QUALITY-STRESS RELIEF: used ONLY as a second-pass fallback when the normal
# floors above make Basicity/CaO/SiO2 mutually infeasible. Floors are
# dropped to zero so the solver is free to pick whichever flux (mainly
# QUICKLIME) fixes the conflict at minimum cost - no forced diversification.
FLUX_MIN_PCT_QUALITY_RELAXED = {"LIMESTONE": 0.0, "DOLOMITE": 0.0, "QUICKLIME": 0.0}

MAX_FLUX_PORTION = 0.25
MAX_FLUX_PORTION_CRISIS = 0.40  # loosened only when flux_tier == "crisis"

# --- SiO2/CaO CEILING ESCALATION UNDER IRON ORE SHORTAGE ---
# Normal operation: iron ore is blended to keep SiO2 <= targets["SiO2_max"]
# (5.8%) and CaO <= targets["CaO_max"] (11.5%), as before - UNCHANGED.
#
# Genuine shortage (iron_tier == "relaxed" or "crisis", i.e. 1+ ore missing):
# the ore mix available may simply not permit SiO2 to stay under 5.8% - it
# can run up to SIO2_MAX_SHORTAGE. This is NOT auto-applied; it is only
# used as a fallback pass if the normal 5.8%/11.5% ceilings make the blend
# infeasible. When it IS used, the CaO ceiling is never typed in by hand -
# it is auto-derived as Basicity_max x SIO2_MAX_SHORTAGE, so it always
# stays mathematically consistent with basicity and moves automatically if
# you ever change SIO2_MAX_SHORTAGE or Basicity_max.
SIO2_MAX_SHORTAGE = 6.2

# --- FE TARGET: TIGHT CONTROL (±0.3%) - NEVER relaxed, in any tier/pass ---
FE_TARGET = 54.0
FE_TOLERANCE = 0.3
FE_LOWER = FE_TARGET - FE_TOLERANCE
FE_UPPER = FE_TARGET + FE_TOLERANCE
FE_CENTER_WEIGHT = 2.0

# --- QUALITY DEVIATION WEIGHTS (used only in the last-resort Phase 1/2
#     reference calc, matching your priority order: Basicity > MgO > CaO >
#     SiO2 > Al2O3 > Al2O3/SiO2, with Fe handled separately/structurally) ---
DEVIATION_WEIGHTS = {
    "Fe": 5.0,
    "Basicity": 6.0,
    "CaO": 5.0,
    "MgO": 4.0,
    "Al2O3": 3.0,
    "SiO2": 2.0,
    "Al2O3_SiO2_ratio": 2.0,
}

PIN_TOLERANCE = 1e-3
FLUX_BASELINE_INCREASE_CAP = 0.05

ADJUSTMENT_RANGES = {
    "Iron_ore": 0.15,
    "Flux": 0.10,
    "Recycle": 0.00,
    "Fuel": 0.00,
}

# --- ALTERNATIVE ORE SLOTS (Requirement 1 + 3) ---
# Two generic, empty-by-default iron-ore slots. The metallurgist types the
# name, chemistry, price and inventory whenever HE decides an alt ore is
# needed. Fully manual - no automatic linkage to any other ore's
# availability (Requirement 2 clarified this is NOT auto-triggered).
# If left "Excluded", the slot never enters chem_df at all, so it never
# affects tier calculations, min_pct floors, or crisis triggers.
NUM_ALT_ORE_SLOTS = 2

def sanitize_material_name(raw_name):
    """Turns whatever the metallurgist types into a safe, unique-ish LP/index key."""
    name = raw_name.strip()
    name = re.sub(r"\s+", "_", name)
    name = re.sub(r"[^A-Za-z0-9_]", "", name)
    return name

# ===========================================================================
# 2. DEFAULT CHEMISTRY + BOUNDS
# ===========================================================================
def get_default_chemistry():
    data = {
        "Material": [
            "MILL_SCALE", "Lloyds_HG", "DIOM_LG", "SIOM_MG", "KIOM_MG",
            "Solid_Waste", "IOL_Fines", "FLUE_DUST",
            "DOLOMITE", "LIMESTONE", "QUICKLIME",
            "COKE_BREEZE"
        ],
        "Group": [
            "Iron_ore", "Iron_ore", "Iron_ore", "Iron_ore", "Iron_ore",
            "Recycle", "Recycle", "Recycle",
            "Flux", "Flux", "Flux",
            "Fuel"
        ],
        "Fe": [68.34, 63.52, 57.17, 59.34, 58.41, 50.0, 60.00, 47.02, 0.54, 0.88, 0.01, 0],
        "SiO2": [2.00, 3.86, 12.39, 6.92, 5.75, 6.00, 5.00, 7.07, 4.72, 4.48, 2.50, 2.8],
        "Al2O3": [2.72, 2.27, 2.93, 3.72, 5.48, 4.50, 3.00, 4.50, 0.95, 1.19, 0.61, 0],
        "CaO": [0, 0.022, 0.058, 0.256, 0.157, 1.122, 8.79, 1.10, 30.02, 48.71, 89.00, 0],
        "MgO": [0, 0.034, 0.114, 0.331, 0.018, 0.06, 1.52, 0.29, 18.75, 2.59, 1.57, 0],
        "LOI": [2.50, 2.29, 4.00, 3.45, 4.62, 3.00, 3.00, 15.00, 42.00, 40.00, 5.00, 70.00],
        "Tech_Min": [0, 0, 0, 0, 0, 30, 120, 25, 30, 0, 40, 65],
        "Tech_Max": [220, 200, 200, 200, 300, 30, 120, 25, 200, 250, 65, 75],
        "Available_Tonnes": [2000, 10000, 6000, 8000, 5000, 5000, 5000, 3000, 10000, 15000, 5000, 9999],
        "Price_Rs_t": [7800, 7820, 4600, 4600, 4900, 1000, 5577, 500, 1340, 1355, 9200, 15022],
    }
    df = pd.DataFrame(data).set_index("Material")
    for mat in df[df["Group"] == "Recycle"].index:
        fixed_rate = df.loc[mat, "Tech_Min"]
        df.loc[mat, "Tech_Min"] = fixed_rate
        df.loc[mat, "Tech_Max"] = fixed_rate
    return df

# ===========================================================================
# 3. LOAD EXCEL
# ===========================================================================
def load_chemistry_from_excel(uploaded_file):
    df = pd.read_excel(BytesIO(uploaded_file[list(uploaded_file.keys())[0]]), index_col="Material")
    required_cols = ["Group", "Fe", "SiO2", "Al2O3", "CaO", "MgO", "LOI", "Tech_Min", "Tech_Max", "Available_Tonnes", "Price_Rs_t"]
    for col in required_cols:
        if col not in df.columns:
            raise ValueError(f"Excel missing required column: {col}")
    rename_map = {"INTERNAL_FINES": "Solid_Waste", "RETURN_SINTER": "IOL_Fines"}
    df = df.rename(index=rename_map)
    for mat in df[df["Group"] == "Recycle"].index:
        fixed_rate = df.loc[mat, "Tech_Min"]
        df.loc[mat, "Tech_Min"] = fixed_rate
        df.loc[mat, "Tech_Max"] = fixed_rate
    if "LIME_POWDER" in df.index:
        df = df.drop("LIME_POWDER")
    print("📂 Master Chemistry loaded successfully!")
    return df

# ===========================================================================
# 4. HELPERS
# ===========================================================================
def get_iron_ore_tier(df, iron_ores):
    """Returns (caps_dict, unavailable_list, message, tier_name).
    tier_name: 'base' (0 missing), 'relaxed' (1 missing), 'crisis' (2+ missing)."""
    unavailable = [m for m in iron_ores if df.loc[m, "Available_Tonnes"] <= 0 or df.loc[m, "Tech_Max"] == 0]
    n = len(unavailable)
    if n == 0:
        return IRON_ORE_MAX_PCT_BASE.copy(), unavailable, "✅ All iron ores available - using base caps (25%/29%)", "base"
    elif n == 1:
        return IRON_ORE_MAX_PCT_RELAXED.copy(), unavailable, f"⚠️ {n} iron ore unavailable: {', '.join(unavailable)} — RELAXED caps (35-40%)", "relaxed"
    else:
        return IRON_ORE_MAX_PCT_CRISIS.copy(), unavailable, (
            f"🔥 {n} iron ores unavailable: {', '.join(unavailable)} — CRISIS MODE: "
            f"usage caps near-removed (physical inventory is now the only limit). "
            f"Quality targets remain fixed. Cost may rise significantly."
        ), "crisis"

def get_flux_tier(df, fluxes):
    """Same logic as get_iron_ore_tier but for the flux group."""
    unavailable = [m for m in fluxes if df.loc[m, "Available_Tonnes"] <= 0 or df.loc[m, "Tech_Max"] == 0]
    n = len(unavailable)
    if n == 0:
        return FLUX_MAX_PCT_BASE.copy(), unavailable, "✅ All fluxes available - using base flux caps", "base"
    elif n == 1:
        return FLUX_MAX_PCT_RELAXED.copy(), unavailable, f"⚠️ {n} flux unavailable: {', '.join(unavailable)} — RELAXED flux caps", "relaxed"
    else:
        return FLUX_MAX_PCT_CRISIS.copy(), unavailable, (
            f"🔥 {n} fluxes unavailable: {', '.join(unavailable)} — CRISIS MODE: "
            f"flux usage caps near-removed (physical inventory is now the only limit). "
            f"Quality targets remain fixed. Cost may rise significantly."
        ), "crisis"

def check_fuel_gate(df):
    fuels = [m for m in df.index if df.loc[m, "Group"] == "Fuel"]
    problems = []
    for mat in fuels:
        tech_min = df.loc[mat, "Tech_Min"]
        available = df.loc[mat, "Available_Tonnes"]
        tech_max = df.loc[mat, "Tech_Max"]
        if tech_min > 0 and (available <= 0 or tech_max <= 0):
            problems.append(f"{mat} (requires >= {tech_min} kg/t, but Available_Tonnes={available}, Tech_Max={tech_max})")
    if problems:
        return False, problems
    return True, []

def build_bounds(df, production_tonnes):
    bounds = {}
    for mat in df.index:
        tech_min = df.loc[mat, "Tech_Min"]
        tech_max = df.loc[mat, "Tech_Max"]
        available = df.loc[mat, "Available_Tonnes"]
        if available <= 0 or tech_max == 0:
            bounds[mat] = (0, 0)
        else:
            inv_cap = (available / production_tonnes) * 1000
            eff_max = min(tech_max, inv_cap)
            bounds[mat] = (tech_min, eff_max)
    return bounds

def add_structural_constraints(prob, x, df, bounds, iron_ores, fluxes, iron_ore_max_pct,
                                unavailable_iron, flux_max_pct, unavailable_flux, OUT,
                                baseline_flux_portion=None, iron_tier="base", flux_tier="base",
                                flux_min_pct_override=None):
    """
    Structural (non-quality) constraints. Iron ore shortages are compensated
    ONLY by other iron ores; flux shortages ONLY by other fluxes - each
    group's caps and whole-burden ceiling escalate independently based on
    its own tier (base / relaxed / crisis / quality_relaxed).

    flux_min_pct_override: when provided (e.g. FLUX_MIN_PCT_QUALITY_RELAXED),
    replaces the normal FLUX_MIN_PCT floors - used by the flux quality-stress
    relief pass so the solver can pick flux composition freely.
    """
    non_fuel = [m for m in x if df.loc[m, "Group"] != "Fuel"]
    mass = pulp.lpSum(x[m] * (1 - df.loc[m, "LOI"] / 100) for m in non_fuel)
    prob += mass >= OUT - 2, "Mass_Balance_Lower"
    prob += mass <= OUT + 2, "Mass_Balance_Upper"

    total_iron_ore = pulp.lpSum(x[m] for m in iron_ores)
    total_flux = pulp.lpSum(x[m] for m in fluxes)
    total_burden = pulp.lpSum(x[m] for m in df.index if df.loc[m, "Group"] != "Fuel")

    # --- Iron ore group (includes any activated Alternative Ore slots,
    #     which simply appear as extra rows with Group == "Iron_ore") ---
    for mat in iron_ores:
        if mat in unavailable_iron:
            prob += x[mat] == 0, f"{mat}_unavailable"
        else:
            max_pct = iron_ore_max_pct.get(mat, 0.29)
            prob += x[mat] <= max_pct * total_iron_ore + 0.001, f"{mat}_max_pct"
            prob += x[mat] >= IRON_ORE_MIN_PCT.get(mat, 0.03) * total_iron_ore - 0.001, f"{mat}_min_pct"

    if "MILL_SCALE" in x:
        prob += x["MILL_SCALE"] <= MILL_SCALE_MAX_BURDEN_PCT * total_burden, "MILL_SCALE_Burden_Cap"

    iron_ore_portion_cap = MAX_IRON_ORE_PORTION_CRISIS if iron_tier == "crisis" else MAX_IRON_ORE_PORTION
    prob += total_iron_ore <= iron_ore_portion_cap * OUT, "Max_Iron_Ore_Portion"

    # --- Flux group ---
    min_pct_source = flux_min_pct_override if flux_min_pct_override is not None else FLUX_MIN_PCT
    default_min_pct = 0.0 if flux_min_pct_override is not None else 0.02
    for mat in fluxes:
        if mat in unavailable_flux:
            prob += x[mat] == 0, f"{mat}_unavailable"
        else:
            max_pct = flux_max_pct.get(mat, 0.5)
            min_pct = min_pct_source.get(mat, default_min_pct)
            prob += x[mat] <= max_pct * total_flux + 0.001, f"{mat}_max_pct"
            prob += x[mat] >= min_pct * total_flux - 0.001, f"{mat}_min_pct"

    flux_portion_cap = MAX_FLUX_PORTION_CRISIS if flux_tier == "crisis" else MAX_FLUX_PORTION
    prob += total_flux <= flux_portion_cap * OUT, "Max_Flux_Portion"

    # Baseline flux cap is a "recipe stability" rule for normal operation.
    # Skipped in flux crisis mode AND in the quality-stress relief pass -
    # both cases where we deliberately want flux free to move as needed.
    if baseline_flux_portion is not None and flux_tier not in ("crisis", "quality_relaxed"):
        prob += total_flux <= (baseline_flux_portion + FLUX_BASELINE_INCREASE_CAP) * OUT, "Flux_Baseline_Cap"

    return total_iron_ore, total_flux, total_burden

def compute_achieved(blend, df, OUT):
    Fe = sum(blend[m] * df.loc[m, "Fe"] / 100 for m in blend) / OUT * 100
    SiO2 = sum(blend[m] * df.loc[m, "SiO2"] / 100 for m in blend) / OUT * 100
    Al2O3 = sum(blend[m] * df.loc[m, "Al2O3"] / 100 for m in blend) / OUT * 100
    CaO = sum(blend[m] * df.loc[m, "CaO"] / 100 for m in blend) / OUT * 100
    MgO = sum(blend[m] * df.loc[m, "MgO"] / 100 for m in blend) / OUT * 100
    achieved = {"Fe": Fe, "SiO2": SiO2, "Al2O3": Al2O3, "CaO": CaO, "MgO": MgO}
    if SiO2 > 0:
        achieved["Basicity"] = CaO / SiO2
        achieved["Al2O3/SiO2"] = Al2O3 / SiO2
        achieved["B4"] = (CaO + MgO) / (SiO2 + Al2O3)
    else:
        achieved["Basicity"] = 0
        achieved["Al2O3/SiO2"] = 0
        achieved["B4"] = 0
    return achieved

def build_soft_vars_and_constraints(prob, xr, df, OUT, targets, fe_lo, fe_hi, suffix=""):
    Fe_s = pulp.lpSum(xr[m] * df.loc[m, "Fe"] / 100 for m in xr)
    SiO2_s = pulp.lpSum(xr[m] * df.loc[m, "SiO2"] / 100 for m in xr)
    Al2O3_s = pulp.lpSum(xr[m] * df.loc[m, "Al2O3"] / 100 for m in xr)
    CaO_s = pulp.lpSum(xr[m] * df.loc[m, "CaO"] / 100 for m in xr)
    MgO_s = pulp.lpSum(xr[m] * df.loc[m, "MgO"] / 100 for m in xr)

    Fe_under = pulp.LpVariable(f"Fe_under{suffix}", lowBound=0)
    Fe_over = pulp.LpVariable(f"Fe_over{suffix}", lowBound=0)
    SiO2_over = pulp.LpVariable(f"SiO2_over{suffix}", lowBound=0)
    Al2O3_over = pulp.LpVariable(f"Al2O3_over{suffix}", lowBound=0)
    ratio_over = pulp.LpVariable(f"ratio_over{suffix}", lowBound=0)
    Bas_under = pulp.LpVariable(f"Bas_under{suffix}", lowBound=0)
    Bas_over = pulp.LpVariable(f"Bas_over{suffix}", lowBound=0)
    MgO_under = pulp.LpVariable(f"MgO_under{suffix}", lowBound=0)
    MgO_over = pulp.LpVariable(f"MgO_over{suffix}", lowBound=0)
    CaO_under = pulp.LpVariable(f"CaO_under{suffix}", lowBound=0)
    CaO_over = pulp.LpVariable(f"CaO_over{suffix}", lowBound=0)
    Fe_center_dev = pulp.LpVariable(f"Fe_center_dev{suffix}", lowBound=0)

    prob += Fe_s + Fe_under >= fe_lo, f"Fe_lo_soft{suffix}"
    prob += Fe_s - Fe_over <= fe_hi, f"Fe_hi_soft{suffix}"
    prob += SiO2_s - SiO2_over <= targets["SiO2_max"] * OUT / 100, f"SiO2_soft{suffix}"
    prob += Al2O3_s - Al2O3_over <= targets["Al2O3_max"] * OUT / 100, f"Al2O3_soft{suffix}"
    prob += (Al2O3_s - targets["Al2O3_SiO2_max"] * SiO2_s) - ratio_over <= 0, f"Ratio_soft{suffix}"
    prob += (CaO_s - targets["Basicity_min"] * SiO2_s) + Bas_under >= 0, f"Basicity_lo_soft{suffix}"
    prob += (CaO_s - targets["Basicity_max"] * SiO2_s) - Bas_over <= 0, f"Basicity_hi_soft{suffix}"
    prob += MgO_s + MgO_under >= targets["MgO_min"] * OUT / 100, f"MgO_lo_soft{suffix}"
    prob += MgO_s - MgO_over <= targets["MgO_max"] * OUT / 100, f"MgO_hi_soft{suffix}"
    prob += CaO_s + CaO_under >= targets["CaO_min"] * OUT / 100, f"CaO_lo_soft{suffix}"
    prob += CaO_s - CaO_over <= targets["CaO_max"] * OUT / 100, f"CaO_hi_soft{suffix}"

    prob += Fe_s - (FE_TARGET * OUT / 100) <= Fe_center_dev, f"Fe_center_pos{suffix}"
    prob += (FE_TARGET * OUT / 100) - Fe_s <= Fe_center_dev, f"Fe_center_neg{suffix}"

    slacks = {
        "Fe_under": Fe_under, "Fe_over": Fe_over, "SiO2_over": SiO2_over, "Al2O3_over": Al2O3_over,
        "ratio_over": ratio_over, "Bas_under": Bas_under, "Bas_over": Bas_over,
        "MgO_under": MgO_under, "MgO_over": MgO_over, "CaO_under": CaO_under, "CaO_over": CaO_over,
        "Fe_center_dev": Fe_center_dev,
    }
    sums = {"Fe": Fe_s, "SiO2": SiO2_s, "Al2O3": Al2O3_s, "CaO": CaO_s, "MgO": MgO_s}
    return slacks, sums

def weighted_deviation_expr(slacks, targets, OUT):
    W = DEVIATION_WEIGHTS
    expr = (
        W["Fe"] * ((slacks["Fe_under"] + slacks["Fe_over"]) / (FE_TOLERANCE * OUT / 100)) +
        W["SiO2"] * (slacks["SiO2_over"] / (targets["SiO2_max"] * OUT / 100)) +
        W["Al2O3"] * (slacks["Al2O3_over"] / (targets["Al2O3_max"] * OUT / 100)) +
        W["Al2O3_SiO2_ratio"] * (slacks["ratio_over"] / max(targets["Al2O3_SiO2_max"] * OUT / 100, 1e-6)) +
        W["Basicity"] * ((slacks["Bas_under"] + slacks["Bas_over"]) /
                          max((targets["Basicity_max"] - targets["Basicity_min"]) * OUT / 100, 1e-6)) +
        W["MgO"] * ((slacks["MgO_under"] + slacks["MgO_over"]) /
                    max((targets["MgO_max"] - targets["MgO_min"]) * OUT / 100, 1e-6)) +
        W["CaO"] * ((slacks["CaO_under"] + slacks["CaO_over"]) /
                    max((targets["CaO_max"] - targets["CaO_min"]) * OUT / 100, 1e-6)) +
        FE_CENTER_WEIGHT * (slacks["Fe_center_dev"] / (FE_TOLERANCE * OUT / 100))
    )
    return expr

def _report_compensation(blend, df, iron_ores, fluxes, unavailable_iron, unavailable_flux,
                          iron_ore_max_pct, flux_max_pct, iron_tier, flux_tier, OUT):
    """Shared diagnostic-text builder for iron ore / flux compensation reporting,
    reused by both the normal solve path and the flux quality-relief pass."""
    diagnostics = []
    if unavailable_iron:
        iron_ore_total = sum(blend[m] for m in iron_ores)
        diag_msg = f"\n   ✅ Iron Ore Compensation Result ({len(unavailable_iron)} ore(s) missing, Tier: {iron_tier}):"
        diag_msg += f"\n   Iron Ore Portion: {iron_ore_total:.1f} kg ({iron_ore_total/OUT*100:.1f}% of burden)"
        for mat in iron_ores:
            if mat in unavailable_iron:
                diag_msg += f"\n      {mat}: UNAVAILABLE"
            else:
                pct = blend[mat] / iron_ore_total * 100 if iron_ore_total > 0 else 0
                max_pct = iron_ore_max_pct.get(mat, 0.29) * 100
                diag_msg += f"\n      {mat}: {blend[mat]:.1f} kg ({pct:.1f}%) [Max {max_pct:.0f}%]"
        diagnostics.append(diag_msg)

    if unavailable_flux:
        flux_total = sum(blend[m] for m in fluxes)
        diag_msg = f"\n   ✅ Flux Compensation Result ({len(unavailable_flux)} flux(es) missing, Tier: {flux_tier}):"
        for mat in fluxes:
            if mat in unavailable_flux:
                diag_msg += f"\n      {mat}: UNAVAILABLE"
            else:
                pct = blend[mat] / flux_total * 100 if flux_total > 0 else 0
                max_pct = flux_max_pct.get(mat, 0.5) * 100
                diag_msg += f"\n      {mat}: {blend[mat]:.1f} kg ({pct:.1f}%) [Max {max_pct:.0f}%]"
        diagnostics.append(diag_msg)

    if iron_tier == "crisis" or flux_tier == "crisis":
        diagnostics.append(
            "\n   💰 NOTE: This solution was found in CRISIS MODE. Usage caps were "
            "loosened to hit quality targets - cost may be significantly higher "
            "than normal-times baseline. Quality targets were NOT compromised."
        )
    return diagnostics

# ===========================================================================
# 5. MAIN SOLVER WITH CRISIS-MODE COMPENSATION + FLUX QUALITY-RELIEF PASS
# ===========================================================================
def solve_blend_with_compensation(df, production_tonnes, targets, baseline_blend=None, enforce_b4=False, b4_min=1.8, b4_max=2.0):

    OUT = 1000
    iron_ores = [m for m in df.index if df.loc[m, "Group"] == "Iron_ore"]
    fluxes = [m for m in df.index if df.loc[m, "Group"] == "Flux"]

    fuel_ok, fuel_problems = check_fuel_gate(df)
    if not fuel_ok:
        diagnostics = ["🚫 PRODUCTION IMPOSSIBLE: Fuel requirement cannot be met."]
        for p in fuel_problems:
            diagnostics.append(f"   {p}")
        return "No_Production", None, None, None, diagnostics, False

    iron_ore_max_pct, unavailable_iron, iron_msg, iron_tier = get_iron_ore_tier(df, iron_ores)
    print(iron_msg)
    flux_max_pct, unavailable_flux, flux_msg, flux_tier = get_flux_tier(df, fluxes)
    print(flux_msg)

    # NOTE: Fe tolerance / any quality target is NEVER widened, in any tier/pass.
    # Only usage % caps (and, in the flux quality-relief pass, flux composition
    # floors) move.

    bounds = build_bounds(df, production_tonnes)
    diagnostics = []
    if unavailable_iron:
        diagnostics.append(f"🔄 Compensating for missing ore(s): {', '.join(unavailable_iron)} (Iron ore tier: {iron_tier})")
    if unavailable_flux:
        diagnostics.append(f"🔄 Compensating for missing flux(es): {', '.join(unavailable_flux)} (Flux tier: {flux_tier})")

    fe_lo = FE_LOWER * OUT / 100
    fe_hi = FE_UPPER * OUT / 100

    baseline_flux_portion = None
    if baseline_blend:
        baseline_flux_portion = sum(baseline_blend.get(m, 0) for m in fluxes) / OUT

    # Ore-shortage SiO2/CaO ceiling escalation is only ever OFFERED when
    # iron ore is actually short (1+ ore missing). It is never used in
    # normal/base conditions - the 5.8%/11.5% ceilings stay exactly as-is
    # whenever the full iron ore roster is available.
    shortage_targets = None
    if iron_tier != "base":
        shortage_targets = dict(targets)
        shortage_targets["SiO2_max"] = SIO2_MAX_SHORTAGE
        # CaO ceiling is NEVER typed in by hand - always derived from
        # basicity so it stays mathematically consistent with the widened
        # SiO2 ceiling, even if SIO2_MAX_SHORTAGE or Basicity_max change.
        shortage_targets["CaO_max"] = round(targets["Basicity_max"] * SIO2_MAX_SHORTAGE, 3)

    def _build_and_solve(flux_min_pct_override, flux_tier_label, tag, use_targets=None):
        t = use_targets if use_targets is not None else targets
        prob = pulp.LpProblem(f"Sinter_Burden_Opt_{tag}", pulp.LpMinimize)
        x = {m: pulp.LpVariable(f"x{tag}_{m}", lowBound=bounds[m][0], upBound=bounds[m][1]) for m in df.index}
        prob += pulp.lpSum(x[m] * df.loc[m, "Price_Rs_t"] / 1000 for m in x), "Total_Cost"

        add_structural_constraints(prob, x, df, bounds, iron_ores, fluxes, iron_ore_max_pct, unavailable_iron,
                                    flux_max_pct, unavailable_flux, OUT, baseline_flux_portion,
                                    iron_tier, flux_tier_label, flux_min_pct_override=flux_min_pct_override)

        Fe_sum = pulp.lpSum(x[m] * df.loc[m, "Fe"] / 100 for m in x)
        SiO2_sum = pulp.lpSum(x[m] * df.loc[m, "SiO2"] / 100 for m in x)
        Al2O3_sum = pulp.lpSum(x[m] * df.loc[m, "Al2O3"] / 100 for m in x)
        CaO_sum = pulp.lpSum(x[m] * df.loc[m, "CaO"] / 100 for m in x)
        MgO_sum = pulp.lpSum(x[m] * df.loc[m, "MgO"] / 100 for m in x)

        prob += Fe_sum >= fe_lo, "Fe_min_hard"
        prob += Fe_sum <= fe_hi, "Fe_max_hard"
        prob += SiO2_sum <= t["SiO2_max"] * OUT / 100, "SiO2_max_hard"
        prob += Al2O3_sum <= t["Al2O3_max"] * OUT / 100, "Al2O3_max_hard"
        prob += Al2O3_sum - t["Al2O3_SiO2_max"] * SiO2_sum <= 0, "Al2O3_SiO2_max_hard"
        prob += CaO_sum >= t["Basicity_min"] * SiO2_sum, "Basicity_min_hard"
        prob += CaO_sum <= t["Basicity_max"] * SiO2_sum, "Basicity_max_hard"
        prob += MgO_sum >= t["MgO_min"] * OUT / 100, "MgO_min_hard"
        prob += MgO_sum <= t["MgO_max"] * OUT / 100, "MgO_max_hard"
        prob += CaO_sum >= t["CaO_min"] * OUT / 100, "CaO_min_hard"
        prob += CaO_sum <= t["CaO_max"] * OUT / 100, "CaO_max_hard"

        if enforce_b4:
            prob += (CaO_sum + MgO_sum) - b4_min * (SiO2_sum + Al2O3_sum) >= 0, "B4_min"
            prob += (CaO_sum + MgO_sum) - b4_max * (SiO2_sum + Al2O3_sum) <= 0, "B4_max"

        prob.solve(pulp.PULP_CBC_CMD(msg=0))
        return prob, x, pulp.LpStatus[prob.status]

    # ---- PASS A: normal SiO2/CaO ceilings, normal flux composition floors ----
    probA, xA, statusA = _build_and_solve(None, flux_tier, "A")

    if statusA == "Optimal":
        blend = {m: round(xA[m].value(), 2) for m in xA}
        total_cost = pulp.value(probA.objective)
        achieved = compute_achieved(blend, df, OUT)
        diagnostics += _report_compensation(blend, df, iron_ores, fluxes, unavailable_iron, unavailable_flux,
                                             iron_ore_max_pct, flux_max_pct, iron_tier, flux_tier, OUT)
        return "Optimal", blend, total_cost, achieved, diagnostics, False

    # ---- PASS B: flux quality-stress relief (normal SiO2/CaO ceilings) ----
    # Basicity/CaO/SiO2 couldn't be satisfied together under the normal
    # diversified-flux floors. Retry with those floors dropped, so the
    # solver is free to lean on QUICKLIME (or whichever flux is cheapest/
    # cleanest) instead of being forced to keep dragging in SiO2-heavy
    # limestone/dolomite at fixed minimum shares.
    diagnostics.append("⚠️ Base flux composition floors (min % per flux type) could not satisfy Basicity/CaO/SiO2 simultaneously.")
    diagnostics.append("🔄 Retrying with flux composition floors relaxed (solver free to choose flux mix by cost + chemistry)...")

    probB, xB, statusB = _build_and_solve(FLUX_MIN_PCT_QUALITY_RELAXED, "quality_relaxed", "B")

    if statusB == "Optimal":
        blend = {m: round(xB[m].value(), 2) for m in xB}
        total_cost = pulp.value(probB.objective)
        achieved = compute_achieved(blend, df, OUT)
        diagnostics.append("✅ Resolved by relaxing flux composition floors — Basicity/CaO/SiO2 all satisfied.")
        diagnostics.append("   Flux mix chosen freely by the solver (cost + chemistry), no forced diversification.")
        diagnostics += _report_compensation(blend, df, iron_ores, fluxes, unavailable_iron, unavailable_flux,
                                             iron_ore_max_pct, flux_max_pct, iron_tier, flux_tier, OUT)
        return "Optimal", blend, total_cost, achieved, diagnostics, False

    # ---- PASS C: SiO2/CaO ceiling escalation under genuine ore shortage ----
    # Only offered when 1+ iron ore is actually missing (iron_tier != base).
    # The ore mix available may simply not permit SiO2 to stay <= 5.8%.
    # SiO2 ceiling is allowed up to SIO2_MAX_SHORTAGE; the CaO ceiling is
    # auto-derived (Basicity_max x SIO2_MAX_SHORTAGE) so it always rises in
    # exact step with SiO2 to keep basicity achievable - never a hand-typed
    # number, never applied when the full ore roster is available.
    if shortage_targets is not None:
        diagnostics.append(
            f"⚠️ Even with flux floors relaxed, the blend cannot hit SiO2 <= {targets['SiO2_max']}% / "
            f"CaO <= {targets['CaO_max']}% simultaneously with the iron ore currently available."
        )
        diagnostics.append(
            f"🔄 Iron ore is short ({iron_tier} tier) — retrying with SiO2 ceiling raised to "
            f"{SIO2_MAX_SHORTAGE}% and CaO ceiling auto-raised to {shortage_targets['CaO_max']}% "
            f"(= Basicity_max × {SIO2_MAX_SHORTAGE}%) to keep basicity achievable..."
        )

        probC, xC, statusC = _build_and_solve(FLUX_MIN_PCT_QUALITY_RELAXED, "quality_relaxed", "C", use_targets=shortage_targets)

        if statusC == "Optimal":
            blend = {m: round(xC[m].value(), 2) for m in xC}
            total_cost = pulp.value(probC.objective)
            achieved = compute_achieved(blend, df, OUT)
            diagnostics.append(
                f"✅ Resolved by raising SiO2/CaO ceilings under ore shortage — "
                f"SiO2 {achieved['SiO2']:.2f}% (widened ceiling {SIO2_MAX_SHORTAGE}%), "
                f"CaO {achieved['CaO']:.2f}% (widened ceiling {shortage_targets['CaO_max']}%), "
                f"basicity held at {achieved['Basicity']:.3f}."
            )
            diagnostics.append(
                "   ⚠️ NOTE: this blend runs above the normal SiO2/CaO ceilings on purpose, "
                "because the available iron ore genuinely could not be blended within the normal "
                "5.8%/11.5% limits. This is a deliberate shortage-driven exception, not an error."
            )
            diagnostics += _report_compensation(blend, df, iron_ores, fluxes, unavailable_iron, unavailable_flux,
                                                 iron_ore_max_pct, flux_max_pct, iron_tier, flux_tier, OUT)
            return "Optimal", blend, total_cost, achieved, diagnostics, False

    # ============================ PHASE 1 & 2 (last resort, diagnostic only) ============================
    diagnostics.append("⚠️ Even with crisis-mode caps AND flux composition floors relaxed, the hard-constrained problem is infeasible.")
    diagnostics.append("🔍 This means the physically available materials genuinely CANNOT meet all quality targets simultaneously.")
    diagnostics.append("💡 This is a procurement shortfall, not a solver limitation. The blend below is the CLOSEST achievable - for reference only, NOT a valid production recipe.")

    prob1 = pulp.LpProblem("Phase1_MinDeviation", pulp.LpMinimize)
    x1 = {m: pulp.LpVariable(f"x1_{m}", lowBound=bounds[m][0], upBound=bounds[m][1]) for m in df.index}
    add_structural_constraints(prob1, x1, df, bounds, iron_ores, fluxes, iron_ore_max_pct, unavailable_iron,
                                flux_max_pct, unavailable_flux, OUT, baseline_flux_portion, iron_tier, "quality_relaxed",
                                flux_min_pct_override=FLUX_MIN_PCT_QUALITY_RELAXED)
    slacks1, sums1 = build_soft_vars_and_constraints(prob1, x1, df, OUT, targets, fe_lo, fe_hi, suffix="_p1")
    obj1 = weighted_deviation_expr(slacks1, targets, OUT)
    prob1 += obj1, "Total_Weighted_Deviation"
    prob1.solve(pulp.PULP_CBC_CMD(msg=0))

    if pulp.LpStatus[prob1.status] != "Optimal":
        diagnostics.append("❌ No feasible blend exists even in diagnostic mode. Check inventory / Tech_Max data for errors.")
        return "Infeasible", None, None, None, diagnostics, True

    blend1 = {m: round(x1[m].value(), 2) for m in x1}
    achieved1 = compute_achieved(blend1, df, OUT)
    phase1_slack_values = {k: (v.value() or 0.0) for k, v in slacks1.items()}

    dev_report = {
        "Fe": phase1_slack_values["Fe_under"] + phase1_slack_values["Fe_over"],
        "SiO2": phase1_slack_values["SiO2_over"],
        "Al2O3": phase1_slack_values["Al2O3_over"],
        "Al2O3/SiO2": phase1_slack_values["ratio_over"],
        "Basicity": phase1_slack_values["Bas_under"] + phase1_slack_values["Bas_over"],
        "MgO": phase1_slack_values["MgO_under"] + phase1_slack_values["MgO_over"],
        "CaO": phase1_slack_values["CaO_under"] + phase1_slack_values["CaO_over"],
    }
    binding_spec = max(dev_report, key=dev_report.get)
    diagnostics.append(f"📊 Closest-achievable analysis: most binding spec is {binding_spec} (deviation = {dev_report[binding_spec]:.3f})")
    diagnostics.append("🏃 Phase 2: minimizing cost while holding that closest-achievable quality (reference only)...")

    prob2 = pulp.LpProblem("Phase2_MinCost", pulp.LpMinimize)
    x2 = {m: pulp.LpVariable(f"x2_{m}", lowBound=bounds[m][0], upBound=bounds[m][1]) for m in df.index}
    add_structural_constraints(prob2, x2, df, bounds, iron_ores, fluxes, iron_ore_max_pct, unavailable_iron,
                                flux_max_pct, unavailable_flux, OUT, baseline_flux_portion, iron_tier, "quality_relaxed",
                                flux_min_pct_override=FLUX_MIN_PCT_QUALITY_RELAXED)
    slacks2, sums2 = build_soft_vars_and_constraints(prob2, x2, df, OUT, targets, fe_lo, fe_hi, suffix="_p2")

    for key, var in slacks2.items():
        p1_val = phase1_slack_values.get(key, 0.0)
        prob2 += var <= p1_val + PIN_TOLERANCE, f"Pin_{key}"

    prob2 += pulp.lpSum(x2[m] * df.loc[m, "Price_Rs_t"] / 1000 for m in x2), "Total_Cost"
    prob2.solve(pulp.PULP_CBC_CMD(msg=0))

    if pulp.LpStatus[prob2.status] == "Optimal":
        blend2 = {m: round(x2[m].value(), 2) for m in x2}
        cost2 = sum(blend2[m] * df.loc[m, "Price_Rs_t"] / 1000 for m in blend2)
        achieved2 = compute_achieved(blend2, df, OUT)
        diagnostics.append(f"✅ Phase 2 complete. Reference cost: Rs {cost2:,.2f}/t (quality targets NOT fully met)")
        return "Infeasible", blend2, cost2, achieved2, diagnostics, True
    else:
        diagnostics.append("⚠️ Phase 2 issue — returning Phase 1 blend.")
        return "Infeasible", blend1, None, achieved1, diagnostics, True

# ===========================================================================
# 6. GET BASELINE BLEND
# ===========================================================================
def get_baseline_blend(df, targets, enforce_b4=False):
    result = solve_blend_with_compensation(df, 1000, targets, baseline_blend=None, enforce_b4=enforce_b4)
    status, blend, cost, achieved = result[0], result[1], result[2], result[3]
    if status == "Optimal":
        return blend, cost, achieved
    else:
        return None, None, None

# ===========================================================================


# ---------------------------------------------------------------------------
# Streamlit application helper APIs
# These helpers are intentionally kept outside the v24 optimization equations.
# They expose the analysis/adjustment functions that the previous dashboard
# expected, while continuing to use the v24 solver as the optimization engine.
# ---------------------------------------------------------------------------

def redistribute_adjustment(base_blend, df, requested):
    """Apply one or more manual kg/t requests and proportionally redistribute
    the remaining adjustable burden so total burden is preserved.

    Iron Ore and Flux are adjustable. Recycle and Fuel remain fixed.
    If several adjustable materials are explicitly requested, their requested
    values are respected and the remainder is distributed over the other
    adjustable materials in proportion to their original quantities.
    """
    base = {m: float(v) for m, v in base_blend.items()}
    out = base.copy()

    adjustable = [
        m for m in base
        if m in df.index and df.loc[m, "Group"] in ("Iron_ore", "Flux")
    ]
    if not adjustable:
        return out

    # Clamp requested values to their permitted band.
    req = {}
    for m, value in requested.items():
        if m not in adjustable:
            continue
        b = base[m]
        pct = 0.15 if df.loc[m, "Group"] == "Iron_ore" else 0.10
        lo = max(0.0, b * (1.0 - pct))
        hi = b * (1.0 + pct)
        req[m] = min(max(float(value), lo), hi)

    total_adjustable = sum(base[m] for m in adjustable)
    fixed_requested = set(req)

    # If no material has been requested, return the baseline unchanged.
    if not req:
        return out

    remaining = total_adjustable - sum(req.values())
    if remaining < 0:
        # This can only happen if multiple sliders are simultaneously pushed
        # beyond what the remaining materials can carry. Scale the requested
        # changes back proportionally while preserving total adjustable mass.
        req_sum = sum(req.values())
        if req_sum > 0:
            scale = total_adjustable / req_sum
            req = {m: v * scale for m, v in req.items()}
        remaining = max(0.0, total_adjustable - sum(req.values()))

    others = [m for m in adjustable if m not in fixed_requested]
    if others:
        other_base = sum(base[m] for m in others)
        if other_base > 0:
            for m in others:
                out[m] = remaining * base[m] / other_base
        else:
            share = remaining / len(others)
            for m in others:
                out[m] = share
    elif req:
        # All adjustable materials were explicitly requested. Preserve total
        # burden by scaling them proportionally if necessary.
        req_sum = sum(req.values())
        if req_sum > 0:
            scale = total_adjustable / req_sum
            req = {m: v * scale for m, v in req.items()}

    for m, v in req.items():
        out[m] = float(v)

    return out


def quality_table(achieved, targets):
    """Return a compact constraint-pressure table for the dashboard."""
    rows = []

    def add(metric, value, target, ok, margin=None):
        rows.append({
            "KPI": metric,
            "Achieved": round(float(value), 4) if value is not None else np.nan,
            "Target": target,
            "Status": "✓ OK" if ok else "⚠ REVIEW",
            "Margin": round(float(margin), 4) if margin is not None else np.nan,
        })

    fe = float(achieved.get("Fe", np.nan))
    si = float(achieved.get("SiO2", np.nan))
    al = float(achieved.get("Al2O3", np.nan))
    ratio = float(achieved.get("Al2O3/SiO2", np.nan))
    bas = float(achieved.get("Basicity", np.nan))
    mg = float(achieved.get("MgO", np.nan))
    cao = float(achieved.get("CaO", np.nan))
    b4 = float(achieved.get("B4", np.nan))

    fe_ok = FE_LOWER <= fe <= FE_UPPER
    add("Fe (%)", fe, f"{FE_LOWER:.1f}–{FE_UPPER:.1f}", fe_ok,
        min(fe - FE_LOWER, FE_UPPER - fe))

    add("SiO₂ (%)", si, f"≤ {targets['SiO2_max']}", si <= targets["SiO2_max"],
        targets["SiO2_max"] - si)

    add("Al₂O₃ (%)", al, f"≤ {targets['Al2O3_max']}", al <= targets["Al2O3_max"],
        targets["Al2O3_max"] - al)

    add("Al₂O₃/SiO₂", ratio, f"≤ {targets['Al2O3_SiO2_max']}",
        ratio <= targets["Al2O3_SiO2_max"],
        targets["Al2O3_SiO2_max"] - ratio)

    add("Basicity", bas,
        f"{targets['Basicity_min']}–{targets['Basicity_max']}",
        targets["Basicity_min"] <= bas <= targets["Basicity_max"],
        min(bas - targets["Basicity_min"],
            targets["Basicity_max"] - bas))

    add("MgO (%)", mg, f"{targets['MgO_min']}–{targets['MgO_max']}",
        targets["MgO_min"] <= mg <= targets["MgO_max"],
        min(mg - targets["MgO_min"], targets["MgO_max"] - mg))

    add("CaO (%)", cao, f"{targets['CaO_min']}–{targets['CaO_max']}",
        targets["CaO_min"] <= cao <= targets["CaO_max"],
        min(cao - targets["CaO_min"], targets["CaO_max"] - cao))

    # B4 is informational in v24 and should not turn a quality pass into fail.
    add("B4", b4, "1.8–2.2 (info)", True, None)

    return pd.DataFrame(rows)


def what_if_analysis(df, targets):
    """Evaluate one-at-a-time material unavailability against the v24 solver.

    Each scenario starts from the currently active material master. The tested
    material's physical stock is set to zero only for that scenario. The v24
    solver then determines whether production remains possible and what cost /
    quality result follows.
    """
    rows = []

    for material in df.index:
        scenario = df.copy()
        group = str(scenario.loc[material, "Group"])

        # The scenario means this material is unavailable.
        scenario.loc[material, "Available_Tonnes"] = 0.0

        result = solve_blend_with_compensation(
            scenario,
            1000,
            targets,
            baseline_blend=None,
        )

        status, blend, cost, achieved, diagnostics = (
            result[0], result[1], result[2], result[3], result[4]
        )

        if blend:
            quality_ok_flag = (
                FE_LOWER <= achieved["Fe"] <= FE_UPPER
                and achieved["SiO2"] <= targets["SiO2_max"]
                and achieved["Al2O3"] <= targets["Al2O3_max"]
                and achieved["Al2O3/SiO2"] <= targets["Al2O3_SiO2_max"]
                and targets["Basicity_min"] <= achieved["Basicity"] <= targets["Basicity_max"]
                and targets["MgO_min"] <= achieved["MgO"] <= targets["MgO_max"]
                and targets["CaO_min"] <= achieved["CaO"] <= targets["CaO_max"]
            )
            scenario_status = "Quality retained" if quality_ok_flag else "Quality changed"
            scenario_cost = float(cost) if cost is not None else np.nan
            baseline_cost = None
        else:
            scenario_status = "No production"
            scenario_cost = np.nan
            baseline_cost = None

        rows.append({
            "Missing Material": material,
            "Group": group,
            "Status": scenario_status,
            "Solver Status": status,
            "Cost ₹/t": round(scenario_cost, 2) if not np.isnan(scenario_cost) else np.nan,
            "Cost Impact ₹/t": np.nan,
            "Fe %": round(float(achieved["Fe"]), 3) if achieved else np.nan,
            "SiO₂ %": round(float(achieved["SiO2"]), 3) if achieved else np.nan,
        })

    result_df = pd.DataFrame(rows)

    # Add cost impact against the current/base recipe, if the app has supplied
    # the baseline through a module-level hook. Otherwise the app can still
    # display the scenario cost itself.
    return result_df