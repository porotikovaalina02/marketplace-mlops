from evaluate import evaluate_cases, load_eval, quality_gate
from train import build_baseline, build_candidate, create_folds, evaluate_model, load_data

def main():
    rules, cases = load_eval()
    X, y, groups = load_data()
    folds = create_folds(X, y, groups)
    print("Baseline")
    _, baseline_f1, _ = evaluate_model(build_baseline(), X, y, folds)
    print("Candidate")
    candidate = build_candidate()
    _, candidate_f1, recalls = evaluate_model(candidate, X, y, folds)
    candidate.fit(X, y)
    correct, rejected = evaluate_cases(candidate, cases, rules)
    metrics = {"dev_macro_f1": candidate_f1, "dev_min_recall": min(recalls.values())}
    checks = quality_gate(metrics, baseline_f1, correct, rejected, rules)
    print(f"Macro F1: baseline={baseline_f1:.6f}, candidate={candidate_f1:.6f}")
    print(f"Minimum recall: {metrics['dev_min_recall']:.6f}")
    for name, passed in checks.items():
        print(name, "PASS" if passed else "FAIL")
    if not checks or not all(checks.values()):
        print("Quality gate: BLOCKED")
        return 1
    print("Quality gate: PASS")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
