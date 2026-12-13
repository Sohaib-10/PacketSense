"""
predict.py - command-line demo for PacketSense.

Classifies every flow in a CSV file as BENIGN or ATTACK with a saved model.
If the file has a 'Label' column, it also shows whether each prediction was
right and prints the overall metrics.

Examples
    python predict.py                                   # demo file, Random Forest
    python predict.py --input demo/sample_flows.csv --model DecisionTree
    python predict.py --input my_flows.csv --output predictions.csv --show 50
"""

import argparse
import os
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import packetsense as ps  # noqa: E402


def main():
    p = argparse.ArgumentParser(description="PacketSense: classify network flows as BENIGN or ATTACK.")
    p.add_argument("--input", default=os.path.join(HERE, "demo", "sample_flows.csv"),
                   help="CSV of flows with the CIC-IDS2017 feature columns (default: demo/sample_flows.csv)")
    p.add_argument("--model", default="RandomForest", choices=ps.MODEL_NAMES)
    p.add_argument("--models-dir", default=os.path.join(HERE, "models"))
    p.add_argument("--output", help="optional path to save all predictions as CSV")
    p.add_argument("--show", type=int, default=20, help="how many rows to print (default 20)")
    args = p.parse_args()

    features = ps.load_features(args.models_dir)
    model = ps.load_model(args.models_dir, args.model)
    flows = pd.read_csv(args.input, low_memory=False)

    try:
        result, bad_rows = ps.predict_flows(model, flows, features)
    except ValueError as e:
        sys.exit(f"error: {e}\nThe input must have the same feature columns as the CIC-IDS2017 CSVs.")

    n, n_att = len(result), int((result["Prediction"] == "ATTACK").sum())
    print(f"\nPacketSense - model: {args.model} - input: {args.input}")
    print(f"{n} flows classified: {n_att} ATTACK, {n - n_att} BENIGN")
    if bad_rows:
        print(f"note: {bad_rows} row(s) had missing/infinite values, replaced with 0")

    with pd.option_context("display.width", 140, "display.max_columns", 10):
        print("\n" + result.head(args.show).to_string(index=False))

    if "True label" in result:
        y_true = (result["True label"] != ps.BENIGN).astype(int)
        y_pred = (result["Prediction"] == "ATTACK").astype(int)
        m = ps.evaluate_binary(y_true, y_pred)
        print(f"\nAgainst the true labels: accuracy {m['Accuracy']:.3f} | precision {m['Precision']:.3f} | "
              f"recall {m['Recall']:.3f} | F1 {m['F1-Score']:.3f}")
        print(f"Missed attacks: {m['FN']} | False alarms: {m['FP']}")
        wrong = result.loc[~result["Correct"]]
        if len(wrong):
            print("\nMisclassified flows:")
            print(wrong.to_string(index=False))

    if args.output:
        result.to_csv(args.output, index=False)
        print(f"\nAll predictions saved to {args.output}")


if __name__ == "__main__":
    main()
