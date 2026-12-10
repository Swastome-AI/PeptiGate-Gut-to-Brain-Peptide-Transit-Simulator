import re
from io import StringIO

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from Bio.SeqUtils.ProtParam import ProteinAnalysis

APP_NAME = "PeptiGate"
APP_TAGLINE = "Gut-to-Brain Peptide Transit Simulator"

st.set_page_config(page_title=f"{APP_NAME} | {APP_TAGLINE}", page_icon="🧬", layout="wide")

VALID_AA = set("ACDEFGHIKLMNPQRSTVWY")

SAMPLE_PEPTIDES = """TFFYGGSRGKRNNFKTEEY
SLKP
CAQK
CCAQK
SHAVS
YGGFL
YGGFM
YR
RGDYK
AG25_TEST_PFVYLI
"""


# -------------------- SEQUENCE CLEANING & SCORING --------------------
def clean_sequence(raw: str):
    """Return a cleaned canonical sequence, or None if it cannot be used."""
    seq = str(raw).strip().strip('"').strip("'")
    if not seq or seq.startswith(">"):
        return None
    # ID_SEQUENCE format, e.g. AG25_TEST_PFVYLI -> PFVYLI
    if "_" in seq and not any(c in seq for c in "()-[]"):
        last = seq.split("_")[-1]
        if set(last.upper()).issubset(VALID_AA):
            seq = last
    # Terminal tags
    core = re.sub(r"^(Ac|H)-", "", seq, flags=re.I)
    core = re.sub(r"-(NH\d*|OH|amide)$", "", core, flags=re.I)
    if re.search(r"[-()\[\]]", core):
        return None
    core = core.upper()
    return core if len(core) >= 2 and set(core).issubset(VALID_AA) else None


def sigmoid(x: float) -> float:
    return float(1.0 / (1.0 + np.exp(-np.clip(x, -20, 20))))


def score_peptide(raw_seq: str, cleaned: str) -> dict:
    L = len(cleaned)
    pa = ProteinAnalysis(cleaned)
    mw = round(pa.molecular_weight(), 2)
    pi = round(pa.isoelectric_point(), 3)
    gravy = round(pa.gravy(), 3)
    arom = round(pa.aromaticity(), 3)
    charge_74 = round(pa.charge_at_pH(7.4), 3)
    charge_65 = round(pa.charge_at_pH(6.5), 3)

    pepsin_cuts = len(re.findall(r"[FWYL](?!P)", cleaned))
    trypsin_cuts = len(re.findall(r"[KR](?!P)", cleaned))
    proline_ratio = cleaned.count("P") / L
    pos_ratio = (cleaned.count("R") + cleaned.count("K")) / L

    # Module 1: GI stability (pepsin / trypsin resistance)
    gi_logit = (
        1.4
        - 0.45 * pepsin_cuts
        - 0.40 * trypsin_cuts
        + 3.5 * proline_ratio
        - 0.04 * max(0, L - 15)
        + (0.5 if mw < 3000 else -1.0)
    )
    p_gi = round(sigmoid(gi_logit), 4)

    # Bridge 1: intestinal Caco-2 absorption (PepT1 bonus for di/tri-peptides)
    pept1_bonus = 1.4 if 2 <= L <= 3 else 0.0
    caco2_logit = (
        0.6
        + pept1_bonus
        - 0.09 * max(0, L - 6)
        + 0.35 * gravy
        + 1.2 * arom
        - 0.15 * abs(charge_65 - 0.5)
    )
    p_caco2 = round(sigmoid(caco2_logit), 4)

    # Module 2: BBB penetration
    bbb_logit = (
        0.8
        + 0.32 * (pi - 7.5)
        + 2.8 * pos_ratio
        - 0.085 * max(0, L - 10)
        + 0.25 * gravy
    )
    p_bbb = round(sigmoid(bbb_logit), 4)

    return {
        "Original_Input": raw_seq,
        "Cleaned_Sequence": cleaned,
        "Length": L,
        "MolWeight_Da": mw,
        "pI": pi,
        "GRAVY_Hydrophobicity": gravy,
        "NetCharge_pH7_4": charge_74,
        "Pepsin_Cut_Sites": pepsin_cuts,
        "Trypsin_Cut_Sites": trypsin_cuts,
        "GI_Stability_Score": p_gi,
        "Caco2_Absorption_Score": p_caco2,
        "BBB_Permeability_Score": p_bbb,
        "Joint_Gut_to_Brain_Score": round(p_gi * p_caco2 * p_bbb, 4),
    }


def classify(row, gi_t, caco_t, bbb_t):
    gi = row["GI_Stability_Score"] >= gi_t
    caco = row["Caco2_Absorption_Score"] >= caco_t
    bbb = row["BBB_Permeability_Score"] >= bbb_t
    if gi and caco and bbb:
        return "Dual-Pass Oral-to-Brain Candidate"
    if bbb:
        return "BBB+ / GI-Labile (needs protection)"
    if gi and caco:
        return "Gut-Stable / Low BBB"
    return "Low Overall Transit"


def parse_input_lines(raw_items):
    rows, skipped, seen = [], [], set()
    for item in raw_items:
        raw = str(item).strip()
        if not raw or raw.startswith(">"):
            continue
        cleaned = clean_sequence(raw)
        if cleaned:
            if cleaned not in seen:
                seen.add(cleaned)
                rows.append(score_peptide(raw, cleaned))
        else:
            skipped.append(raw)
    return pd.DataFrame(rows), skipped


# -------------------- UI --------------------
st.title(f"🧬 {APP_NAME}")
st.subheader(APP_TAGLINE)
st.markdown(
    "Screen peptides through three barriers: **GI Stability** → **Caco-2 Intestinal Absorption** → "
    "**Blood-Brain Barrier**. Explore the diagnostics and export ranked results as CSV."
)

with st.sidebar:
    st.header("1. Input peptides")
    input_mode = st.radio("Input method:", ["Upload file (.csv / .txt / .fasta)", "Paste sequences"])

    raw_sequences = []
    if input_mode.startswith("Upload"):
        uploaded = st.file_uploader("Peptide file", type=["csv", "txt", "fasta", "fa"])
        if uploaded is not None:
            if uploaded.name.lower().endswith(".csv"):
                df_in = pd.read_csv(uploaded)
                seq_col = next(
                    (c for c in df_in.columns if c.lower().strip() in ["sequence", "cleaned_sequence", "peptide", "seq"]),
                    df_in.columns[0],
                )
                raw_sequences = df_in[seq_col].dropna().tolist()
            else:
                text = StringIO(uploaded.getvalue().decode("utf-8", errors="ignore")).read()
                raw_sequences = text.splitlines()
    else:
        pasted = st.text_area("One sequence per line:", value=SAMPLE_PEPTIDES, height=220)
        raw_sequences = pasted.splitlines()

    st.header("2. Score cutoffs")
    gi_thresh = st.slider("GI stability cutoff", 0.1, 0.9, 0.50, 0.05)
    caco_thresh = st.slider("Caco-2 absorption cutoff", 0.1, 0.9, 0.50, 0.05)
    bbb_thresh = st.slider("BBB permeability cutoff", 0.1, 0.9, 0.50, 0.05)

    st.caption("Scores are heuristic biophysical estimates for screening and ranking, not experimental predictions.")

if not raw_sequences:
    st.info("Upload a file in the sidebar or switch to **Paste sequences** to start.")
    st.stop()

df_res, skipped_list = parse_input_lines(raw_sequences)
if df_res.empty:
    st.error("No valid canonical L-amino acid sequences found in the input.")
    st.stop()

df_res["Predicted_BBB_Class"] = np.where(df_res["BBB_Permeability_Score"] >= bbb_thresh, "BBB+", "BBB-")
df_res["Transit_Classification"] = df_res.apply(classify, axis=1, args=(gi_thresh, caco_thresh, bbb_thresh))
df_res = df_res.sort_values("Joint_Gut_to_Brain_Score", ascending=False).reset_index(drop=True)

pass_gi = df_res["GI_Stability_Score"] >= gi_thresh
pass_caco = df_res["Caco2_Absorption_Score"] >= caco_thresh
pass_bbb = df_res["BBB_Permeability_Score"] >= bbb_thresh

c1, c2, c3, c4 = st.columns(4)
c1.metric("Unique peptides", len(df_res))
c2.metric("GI-stable", int(pass_gi.sum()))
c3.metric("BBB+", int(pass_bbb.sum()))
c4.metric("Dual-pass candidates", int((pass_gi & pass_caco & pass_bbb).sum()))

if skipped_list:
    with st.expander(f"Skipped {len(skipped_list)} non-canonical / modified entries"):
        st.write(skipped_list)

# -------------------- PLOTS --------------------
st.subheader("📊 Visual diagnostics")
tab1, tab2, tab3, tab4 = st.tabs(
    ["Leaderboard", "Length vs pI map", "Barrier funnel", "Score distributions"]
)

with tab1:
    top_n = df_res.head(min(20, len(df_res)))
    fig = go.Figure()
    fig.add_bar(name="GI stability", x=top_n["Cleaned_Sequence"], y=top_n["GI_Stability_Score"], marker_color="#2b8cbe")
    fig.add_bar(name="Caco-2 absorption", x=top_n["Cleaned_Sequence"], y=top_n["Caco2_Absorption_Score"], marker_color="#fdae61")
    fig.add_bar(name="BBB permeability", x=top_n["Cleaned_Sequence"], y=top_n["BBB_Permeability_Score"], marker_color="#1b9e77")
    fig.update_layout(
        barmode="group",
        title="Stage-by-stage scores (top ranked by joint score)",
        xaxis_title="Peptide",
        yaxis_title="Probability",
        yaxis_range=[0, 1.05],
    )
    st.plotly_chart(fig, width="stretch")

with tab2:
    fig = px.scatter(
        df_res,
        x="Length",
        y="pI",
        color="BBB_Permeability_Score",
        size="Joint_Gut_to_Brain_Score",
        hover_data=["Cleaned_Sequence", "MolWeight_Da", "GI_Stability_Score", "Caco2_Absorption_Score", "Transit_Classification"],
        color_continuous_scale="Viridis",
        title="Length vs isoelectric point, coloured by BBB score",
        labels={"Length": "Length (aa)", "pI": "Isoelectric point"},
    )
    st.plotly_chart(fig, width="stretch")

with tab3:
    n_gi = int(pass_gi.sum())
    n_caco = int((pass_gi & pass_caco).sum())
    n_bbb = int((pass_gi & pass_caco & pass_bbb).sum())
    fig = go.Figure(
        go.Funnel(
            y=["All peptides", "Pass GI stability", "+ Pass Caco-2", "+ Pass BBB"],
            x=[len(df_res), n_gi, n_caco, n_bbb],
            textinfo="value+percent initial",
            marker={"color": ["#bdbdbd", "#2b8cbe", "#fdae61", "#1b9e77"]},
        )
    )
    fig.update_layout(title="Three-stage barrier funnel")
    st.plotly_chart(fig, width="stretch")

with tab4:
    melted = df_res.melt(
        id_vars=["Cleaned_Sequence"],
        value_vars=["GI_Stability_Score", "Caco2_Absorption_Score", "BBB_Permeability_Score", "Joint_Gut_to_Brain_Score"],
        var_name="Stage",
        value_name="Score",
    )
    fig = px.box(melted, x="Stage", y="Score", color="Stage", points="all", title="Score distributions per stage")
    st.plotly_chart(fig, width="stretch")

# -------------------- TABLE & EXPORT --------------------
st.subheader("📋 Ranked results")
st.dataframe(df_res, width="stretch")

st.download_button(
    "⬇️ Download results (.csv)",
    data=df_res.to_csv(index=False).encode("utf-8"),
    file_name="peptigate_results.csv",
    mime="text/csv",
    type="primary",
)
