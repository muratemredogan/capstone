"""Streamlit user interface: python -m streamlit run app.py"""
import json, os
import pandas as pd
import streamlit as st
from dss.config import DatasetConfig
from dss.pipeline import run_analysis, findings_table
from dss.validation import UnsupportedDataset
from dss.report import to_html, LABEL
from dss.decision import Issue, rank_lexicographic, DEFAULT_WEIGHTS

HERE = os.path.dirname(os.path.abspath(__file__))
EXAMPLES = {"SYNTHETIC water treatment example": ("examples/water_treatment_SYNTHETIC.csv", "configs/water_treatment_example.json")}

st.set_page_config(page_title="Process monitoring DSS", layout="wide")
st.title("Explainable process-monitoring decision support")
st.caption("Human-in-the-loop decision aid. It never changes setpoints, reagents or operating modes.")

src = st.sidebar.radio("Data source", ["Example dataset", "Upload file"], key="src")
df, cfg = None, None
if src == "Example dataset":
    name = st.sidebar.selectbox("Example", list(EXAMPLES), key="example")
    data_path, cfg_path = (os.path.join(HERE, p) for p in EXAMPLES[name])
    df = pd.read_csv(data_path)
    cfg_text = open(cfg_path, encoding="utf-8").read()
else:
    up = st.sidebar.file_uploader("CSV or XLSX", type=["csv", "xlsx"], key="upload")
    sheet = st.sidebar.text_input("Sheet name (XLSX)", value="", key="sheet")
    if up is not None:
        df = pd.read_excel(up, sheet_name=sheet or 0) if up.name.lower().endswith("xlsx") else pd.read_csv(up)
    cfg_text = open(os.path.join(HERE, "configs/oksut_tank_survey.json"), encoding="utf-8").read()
cfg_text = st.sidebar.text_area("Column mapping (JSON configuration)", value=cfg_text, height=260, key=f"cfg_{src}")

if df is not None:
    st.subheader("Data preview"); st.dataframe(df.head(20), width="stretch")
    try:
        cfg = DatasetConfig.from_dict(json.loads(cfg_text))
        res = run_analysis(df, cfg)
    except (UnsupportedDataset, ValueError, KeyError, TypeError) as exc:
        st.error(f"Analysis not possible: {exc}")
        res = None
    if res:
        c = res["counts"]
        cols = st.columns(4)
        for col, k in zip(cols, ["PROBABLE_PROBLEM", "INVESTIGATE", "DATA_QUALITY", "NORMAL"]):
            col.metric(LABEL[k], c.get(k, 0))
        tab = findings_table(res)
        st.subheader("Findings that need attention")
        st.dataframe(tab[tab.status != "NORMAL"], width="stretch")
        st.subheader("Explanations")
        for f in res["findings"]:
            if f["status"] == "NORMAL":
                continue
            with st.expander(f"{LABEL[f['status']]} · {f['variable']} · {f['group']} · {f['location']}"):
                st.write(f"**Reason:** {f['reason']}"); st.write(f"**Method:** {f['method']}")
                st.write(f"**Uncertainty:** {f['uncertainty']}"); st.write(f"**Conditions:** {f['conditions']}")
                st.write("**Required human checks:**"); [st.write(f"- {h}") for h in f["human_checks"]]
                if f.get("safety_note"):
                    st.warning(f["safety_note"])
        for var, m in res["profile_means"].items():
            st.subheader(f"Mean profile – {var}")
            pivot = m.pivot_table(index=cfg.stage_col, columns=cfg.group_cols or None, values=var, observed=True)
            st.line_chart(pivot)
        st.download_button("Download HTML report", to_html(res), file_name="dss_report.html", mime="text/html", key="dl")

st.header("Issue prioritisation (safety as a hard constraint)")
default_issues = pd.DataFrame([
    {"id": "I1", "title": "Slippery walkway next to tanks", "safety_critical": True, "time_to_impact_days": 0, "likelihood": 3,
     "impact": 5, "irreversibility": 5, "effort": 2, "trigger": "Stays Tier 1 until a physical control is in place"},
    {"id": "I2", "title": "Crusher hydraulic pressure loss", "safety_critical": False, "time_to_impact_days": 2, "likelihood": 4,
     "impact": 4, "irreversibility": 2, "effort": 3, "trigger": "Rises if spare parts are unavailable"},
    {"id": "I3", "title": "Cyanide delivery delay", "safety_critical": False, "time_to_impact_days": 30, "likelihood": 3,
     "impact": 4, "irreversibility": 2, "effort": 2, "trigger": "Rises if stock-days < delivery time + margin"}])
edited = st.data_editor(default_issues, num_rows="dynamic", width="stretch", key="issues")
issues = [Issue(**{k: r[k] for k in default_issues.columns}) for _, r in edited.iterrows()]
st.dataframe(pd.DataFrame(rank_lexicographic(issues, DEFAULT_WEIGHTS)), width="stretch")
