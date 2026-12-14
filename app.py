"""
app.py - PacketSense dashboard (Gradio).

Run on a laptop:   python app.py           -> open http://127.0.0.1:7860
Run in Colab:      !python app.py --share  -> open the public gradio.live link
(--share also gives a link you can open on a phone during the presentation.)

Tabs
  1. Detect     - upload a CSV of flows (or use the demo file) and classify every flow
  2. One flow   - inspect a single flow: prediction, confidence, key feature values
  3. Results    - test-set metrics and plots produced by the notebook
"""

import argparse
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import packetsense as ps  # noqa: E402

MODELS_DIR = os.path.join(HERE, "models")
RESULTS_DIR = os.path.join(HERE, "results")
DEMO_FILE = os.path.join(HERE, "demo", "sample_flows.csv")
AI_MODELS = ["RandomForest", "DecisionTree", "RuleBased", "Baseline"]

_models = {}
FEATURES = ps.load_features(MODELS_DIR)


def get_model(name):
    if name not in _models:
        _models[name] = ps.load_model(MODELS_DIR, name)
    return _models[name]


def _path_of(file):
    """Gradio passes either a path string or an object with .name."""
    if file is None:
        return DEMO_FILE
    return file if isinstance(file, str) else file.name


def load_flows(file):
    path = _path_of(file)
    return pd.read_csv(path, low_memory=False), os.path.basename(path)


def key_features(n=8):
    """Most important features of the Random Forest, for the one-flow view."""
    try:
        rf = get_model("RandomForest")
        order = np.argsort(rf.feature_importances_)[::-1][:n]
        return [FEATURES[i] for i in order]
    except Exception:
        return FEATURES[:n]


# --------------------------------------------------------------------------
# Tab 1: classify a whole file
# --------------------------------------------------------------------------
def analyze(file, model_name):
    flows, fname = load_flows(file)
    result, bad_rows = ps.predict_flows(get_model(model_name), flows, FEATURES)

    n = len(result)
    n_att = int((result["Prediction"] == "ATTACK").sum())
    lines = [f"### {model_name} on `{fname}`",
             f"**{n}** flows analysed → **{n_att} flagged as ATTACK**, {n - n_att} benign."]
    if bad_rows:
        lines.append(f"*{bad_rows} row(s) had missing/infinite values (replaced with 0).*")

    fig, ax = plt.subplots(figsize=(8, 4.5))
    if "True label" in result:
        y_true = (result["True label"] != ps.BENIGN).astype(int)
        y_pred = (result["Prediction"] == "ATTACK").astype(int)
        m = ps.evaluate_binary(y_true, y_pred)
        lines.append(f"Accuracy **{m['Accuracy']:.1%}** · Precision **{m['Precision']:.1%}** · "
                     f"Recall **{m['Recall']:.1%}** · F1 **{m['F1-Score']:.3f}**  \n"
                     f"Missed attacks: **{m['FN']}** · False alarms: **{m['FP']}**")
        tab = (result.assign(flagged=y_pred)
                     .groupby("True label")["flagged"].agg(["sum", "count"]))
        tab["not flagged"] = tab["count"] - tab["sum"]
        tab = tab.sort_values("count")
        ax.barh(tab.index, tab["sum"], color="#d62728", label="flagged as ATTACK")
        ax.barh(tab.index, tab["not flagged"], left=tab["sum"], color="#2ca02c", label="classified BENIGN")
        ax.set_xlabel("number of flows")
        ax.set_title("Prediction for each true traffic type")
        ax.legend(loc="lower right")
    else:
        counts = result["Prediction"].value_counts().reindex(["BENIGN", "ATTACK"], fill_value=0)
        ax.bar(counts.index, counts.values, color=["#2ca02c", "#d62728"])
        ax.set_ylabel("number of flows")
        ax.set_title("Predictions")
    fig.tight_layout()

    table = result.copy()
    table["Prediction"] = table["Prediction"].map({"ATTACK": "🚨 ATTACK", "BENIGN": "✅ BENIGN"})
    if "Correct" in table:
        table["Correct"] = table["Correct"].map({True: "✔", False: "✘ wrong"})
    return "\n\n".join(lines), fig, table


# --------------------------------------------------------------------------
# Tab 2: inspect one flow
# --------------------------------------------------------------------------
def inspect_flow(file, flow_no, model_name):
    flows, _ = load_flows(file)
    i = int(flow_no) - 1
    if not 0 <= i < len(flows):
        return f"Flow # must be between 1 and {len(flows)}.", None
    row = flows.iloc[[i]]
    result, _ = ps.predict_flows(get_model(model_name), row, FEATURES)
    r = result.iloc[0]
    verdict = "🚨 **ATTACK**" if r["Prediction"] == "ATTACK" else "✅ **BENIGN**"
    lines = [f"### Flow #{i + 1}: {verdict}"]
    if "Attack probability" in r:
        lines.append(f"Attack probability: **{r['Attack probability']:.1%}** "
                     f"({model_name})")
    if "True label" in r:
        lines.append(f"True label: **{r['True label']}** → prediction is "
                     f"{'correct ✔' if r['Correct'] else 'wrong ✘'}")
    X, _ = ps.prepare_input(row, FEATURES)
    feats = key_features()
    vals = pd.DataFrame({"Feature (most important first)": feats,
                         "Value": [f"{X.iloc[0][f]:,.2f}" for f in feats]})
    return "\n\n".join(lines), vals


# --------------------------------------------------------------------------
# Tab 3: saved test-set results
# --------------------------------------------------------------------------
def read_results():
    def csv(name, **kw):
        p = os.path.join(RESULTS_DIR, name)
        return pd.read_csv(p, **kw).round(4) if os.path.exists(p) else pd.DataFrame()

    summary = csv("performance_summary.csv")
    keep = ["Model", "Precision", "Recall", "F1-Score", "Accuracy", "FP per 1000 Benign",
            "Train time (s)", "Predict ms / 1000 flows"]
    summary = summary[[c for c in keep if c in summary.columns]]
    recall = csv("recall_by_attack.csv")

    def img(name):
        p = os.path.join(RESULTS_DIR, name)
        return p if os.path.exists(p) else None

    return (summary, recall, img("model_comparison.png"), img("confusion_matrices.png"),
            img("recall_by_attack.png"), img("feature_importance.png"))


# --------------------------------------------------------------------------
# UI
# --------------------------------------------------------------------------
def build_ui():
    import gradio as gr

    n_demo = len(pd.read_csv(DEMO_FILE)) if os.path.exists(DEMO_FILE) else 1
    with gr.Blocks(title="PacketSense") as ui:
        gr.Markdown("# 🛡️ PacketSense — ML Network Intrusion Detection\n"
                    "Classifies network flows (CIC-IDS2017 features) as **benign** or **attack**. "
                    "Leave the upload empty to use the built-in demo file of real test-set flows.")
        with gr.Row():
            file_in = gr.File(label="Flow CSV (optional)", file_types=[".csv"])
            model_in = gr.Dropdown(AI_MODELS, value="RandomForest", label="Model")

        with gr.Tab("Detect"):
            run_btn = gr.Button("Analyse flows", variant="primary")
            summary_md = gr.Markdown()
            chart = gr.Plot(label="Overview")
            table = gr.Dataframe(label="Per-flow results", wrap=True)
            run_btn.click(analyze, [file_in, model_in], [summary_md, chart, table])

        with gr.Tab("One flow"):
            flow_no = gr.Number(value=1, precision=0, minimum=1, label=f"Flow # (1–{n_demo} in the demo file)")
            one_btn = gr.Button("Inspect flow", variant="primary")
            one_md = gr.Markdown()
            one_tab = gr.Dataframe(label="Key feature values")
            one_btn.click(inspect_flow, [file_in, flow_no, model_in], [one_md, one_tab])

        with gr.Tab("Test-set results"):
            gr.Markdown("Results of all models on the full held-out test set (from the notebook).")
            res_summary = gr.Dataframe(label="Performance summary")
            with gr.Row():
                img_cmp = gr.Image(label="Model comparison", type="filepath")
                img_cm = gr.Image(label="Confusion matrices", type="filepath")
            res_recall = gr.Dataframe(label="Recall per attack type")
            with gr.Row():
                img_rec = gr.Image(label="Recall per attack type", type="filepath")
                img_fi = gr.Image(label="Feature importance", type="filepath")
            ui.load(read_results, None, [res_summary, res_recall, img_cmp, img_cm, img_rec, img_fi])
    return ui


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--share", action="store_true", help="create a public link (needed in Colab)")
    ap.add_argument("--port", type=int, default=7860)
    a = ap.parse_args()
    build_ui().launch(share=a.share or "google.colab" in sys.modules, server_port=a.port)
