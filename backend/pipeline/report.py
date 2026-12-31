"""The report and the files of a run."""

import html
import math
import re
import zipfile
from datetime import datetime, timezone
from importlib import import_module
from pathlib import Path

import numpy as np
import pandas as pd

# Needed only to save pipeline.joblib. Some runtimes ship it on its own, others inside joblib.
try:
    import cloudpickle
except ImportError:
    try:
        from joblib.externals import cloudpickle
    except ImportError:
        cloudpickle = None

from .helpers import write_json
from .ranking import figure
from .splitting import blank_target_messages
from .values import used_values

if cloudpickle is not None:  # Saved models then open anywhere, also without these files.
    cloudpickle.register_pickle_by_value(import_module(__package__))


FINAL = {"train": "final_train.csv", "test": "final_test.csv"}
MAIN_FILES = (*FINAL.values(), "model.joblib", "test_predictions.csv", "report.html")
OTHER_FOLDER = "other files"


def best_version(result):
    """The version of the data that the best model learned from, linear or tree. None before step 3."""
    if not result.models:
        return None
    return next((k for k, v in result.ready["versions"].items() if v["pipeline"] is result.models["best"].pipeline), "tree")


def data_file(part, version, best):
    """The pair for the best model is the final one, so nobody has to know what linear and tree mean."""
    return FINAL[part] if version == best else f"{part}_{version}.csv"


def file_guide(best, task):
    """What each file is for. The results page has the same list, see FileGuide.tsx."""
    other = "tree" if best == "linear" else "linear"
    said = "The group that the model gives each test row." if task == "clustering" else "The real answer next to the model's answer, for each test row."
    return (
        (FINAL["train"], "Your data, cleaned and ready. A model learns from these rows.", "To train a model yourself"),
        (FINAL["test"], "Rows that were kept aside. The model has never learned from them.", "To check your model once, at the end"),
        ("model.joblib", "The best model, already trained.", "To make predictions in Python"),
        ("test_predictions.csv", said, "To see how good the model is"),
        ("report.html", "Everything that was done to your data, and why.", "To read or share the full story. It opens in your browser"),
    ), (
        (f"train_{other}.csv, test_{other}.csv", "The same rows, prepared for other types of model.", "To try another type of model"),
        ("train.csv, test.csv", "The same rows, cleaned but with blanks still empty.", "To prepare the data in your own way"),
        ("pipeline.joblib", "The saved preparation steps.", "To prepare new data in the same way"),
        ("schema.json", "The list of columns, in order.", "To check that new data fits"),
        ("ranking.csv, models.json", "The scores of the models that were compared.", "To compare the models"),
        ("plan.json, decisions.json", "The plan you approved, and every choice with its reason.", "To look up a choice"),
        ("quality.json", "The problems found in your file, such as blanks.", "To fix your original data"),
        ("split.csv", "Which row went into training and which into testing.", "To repeat the same split"),
        ("history.json", "What happened, with the time.", "To follow the steps"),
        ("report.md", "The same report, as plain text.", "To paste it somewhere"),
    )


def write_report(result):
    """A plain-language report of boxes 2 and 3 and of Gate C."""
    ready, manifest, review = result.ready, result.manifest, result.review
    seen = "AI, reviewed by the user" if review.get("confirmed") else "AI, please review"
    clean = lambda v: str(v).replace("|", "/").replace("\n", " ")
    lines = [
        "# Evindra report", "",
        f"- Goal: {clean(manifest['goal']['brief'])}",
        f"- Task: {manifest['goal']['task']}, target: {clean(manifest['goal']['target'])}, metric: {result.models.get('metric') or manifest['plan']['metric']}",
        f"- Rows: {manifest['train_rows']:,} train, {manifest['test_rows']:,} test",
        "- Everything below was learned from train only and then applied to test.",
    ]
    choice = next((h for h in reversed(manifest["history"]) if h["action"] == "metric choice"), None)
    if choice and choice.get("reason"):
        lines.append(f"- Metric advice: {clean(choice['metric'])}, {clean(choice['reason'])}")
    if manifest["goal"]["task"] == "classification":
        counts = result.y_train.astype(str).value_counts()
        lines.append("- Class balance in train: " + ", ".join(f"{clean(k)} {v:,} ({v / len(result.y_train):.1%})" for k, v in counts.head(10).items()) + (f" and {len(counts) - 10} more" if len(counts) > 10 else ""))
    if result.models:
        lines += [
            "", "## Which files should you use?", "",
            f"- To train: **{FINAL['train']}**",
            f"- To check at the end: **{FINAL['test']}**",
            f"- These two are made for your best model, {result.models['ranking'].model[0]}.",
            "- That model is already trained. It is in model.joblib.",
            "", "## What each file is for", "",
        ]
        head = ["| File | What it gives you | When to use it |", "| --- | --- | --- |"]
        main, others = file_guide(best_version(result), manifest["goal"]["task"])
        lines += [*head, *("| " + " | ".join(row) + " |" for row in main), ""]
        lines += [f"The folder \"{OTHER_FOLDER}\" is for checking or repeating the work. Most people never need it.", ""]
        lines += [*head, *("| " + " | ".join(row) + " |" for row in others)]
    marked = [d for d in ready["decisions"] + result.models.get("decisions", []) if d["review"]]
    lines += ["", "## Review", "", "- Status: " + ("confirmed by the user" if review.get("confirmed") else "**not confirmed yet**")]
    lines.append(f"- Decisions made by the AI: {len(marked)}. They are marked in the tables below, with the reason.")
    if not review.get("confirmed"):
        lines.append("- To change a decision, review the results and run again. The split and the seed stay the same.")
    if review.get("changes"):
        lines += ["", "| Changed | Step | Before | After | Cross-validation | Effect |", "| --- | --- | --- | --- | --- | --- |"]
        for c in review["changes"]:
            scores = f"{figure(c['score_before'])} → {figure(c['score_after'])}" if c.get("score_after") is not None and c.get("score_before") is not None else ""
            lines.append("| " + " | ".join(clean(v) for v in ("all" if c["column"] == "*" else c["column"], c["step"], c["before"], c["after"], scores, c.get("verdict", ""))) + " |")
    lines.append("")
    if result.models:
        m = result.models
        lines += ["## Models", "", f"{'Recommended' if m['beats_baseline'] else 'Best of the list, but not recommended'}: **{m['ranking'].model[0]}**", ""]
        lines += ["| Rank | Model | Cross-validation | Spread | Test | Tuned by | Settings |", "| --- | --- | --- | --- | --- | --- | --- |"]
        for r in m["ranking"].itertuples():
            lines.append(f"| {r.rank} | {r.model} | {figure(r.cv_mean)} | {figure(r.cv_spread)} | {figure(r.test)} | {r.tuned_by or 'start values'} | {clean(r.settings)} |")
        lines += ["", f"Simple guessing gets {figure(m['baseline_cv'])} in cross-validation. The order comes from {m['folds']} folds on {m['cv_rows']:,} train rows. " + ("The test set was used only at the end." if result.test_uses <= 1 else f"The test set was scored {result.test_uses} times because settings were changed, so its score may be slightly too good."), ""]
        for title, items in (("What this means", m["reading"]), ("Where it is wrong", m["errors"]), ("Not compared", [f"{k}: {v}" for k, v in m["skipped"].items()]), ("Model notes", m["notes"])):
            if items:
                lines += ["### " + title, "", *("- " + clean(v) for v in items), ""]
        lines += improve_lines(m["improve"], clean) if m.get("improve") else []  # Older runs have none.
        lines += ["### Model decisions", "", "| Step | Item | Chosen | Decided by | Reason |", "| --- | --- | --- | --- | --- |"]
        for d in m["decisions"]:
            lines.append("| " + " | ".join(clean(v) for v in (d["step"], d["item"], d["chosen"], seen if d["review"] else d["decided_by"], d["reason"])) + " |")
        lines.append("")
    for title, items in (
        (
            "Warnings",
            blank_target_messages(result.raw_quality.get("blank_target_groups", []), manifest["goal"]["target"])
            + ready["warnings"] + ready["notes"],
        ),
        ("Advice", ready["advice"]),
        ("Left out of the model files", [f"{n}: {why}" for n, why in ready["left_out"].items()]),
        ("Test report (information only)", ready["test_report"]),
    ):
        if items:
            lines += ["## " + title, "", *("- " + clean(v) for v in items), ""]
    lines += ["## Decisions", "", "| Step | Column | Chosen | Exact value | Decided by | Confidence | Reason |", "| --- | --- | --- | --- | --- | --- | --- |"]
    values = used_values(result)
    for d in ready["decisions"]:
        by = seen if d["review"] else d["decided_by"]
        sure = "" if d["confidence"] is None else f"{d['confidence']:.2f}"
        lines.append("| " + " | ".join(clean(v) for v in (d["step"], d["column"], d["chosen"], values.get((d["step"], d["column"]), ""), by, sure, d["reason"])) + " |")
    for name, v in ready["versions"].items():
        lines += ["", f"## What the {name}-ready version learned", ""]
        lines += ["- " + clean(text) for _, step in v["pipeline"].steps for text in step.describe()]
    return "\n".join(lines) + "\n"


def improve_lines(more, clean):
    """The ranges that a user can try next with the winning model."""
    return [
        "### Want to improve it further?", "",
        f"These are the settings of {more['model']}. If you want to change a value, try it inside the range below. It may improve the model, but the gain can be small.", "",
        "| Setting | What it does | Best so far | Recommended range |", "| --- | --- | --- | --- |",
        *(f"| {s['label']} | {clean(s['about'])} | {s['best']} | {s['next']}{'' if s['tested'] else ' (not tested yet)'} |" for s in more["settings"]), "",
        *("- " + clean(t) for t in more["tips"]),
        f"- Compare settings with {more['file']} only. Use the test file once, at the very end. Otherwise the score looks better than it is.", "",
    ]


def report_page(text):
    """The same report as a web page that opens in any browser."""
    def inline(s):
        return re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", html.escape(s))

    out, block = [], ""
    for line in text.splitlines():
        kind = "ul" if line.startswith("- ") else "table" if line.startswith("|") else ""
        if kind != block:
            if block:
                out.append("</table></div>" if block == "table" else "</ul>")
            if kind:
                out.append('<div class="wide"><table>' if kind == "table" else "<ul>")
            cell = "th"
        block = kind
        if kind == "ul":
            out.append(f"<li>{inline(line[2:])}</li>")
        elif kind == "table":
            if set(line) <= set("|- "):
                continue
            out.append("<tr>" + "".join(f"<{cell}>{inline(v)}</{cell}>" for v in line[2:-2].split(" | ")) + "</tr>")
            cell = "td"
        elif line.startswith("#"):
            level = len(line) - len(line.lstrip("#"))
            out.append(f"<h{level}>{inline(line[level + 1:])}</h{level}>")
        elif line:
            out.append(f"<p>{inline(line)}</p>")
    if block:
        out.append("</table></div>" if block == "table" else "</ul>")
    style = (
        "body{font:16px/1.55 system-ui,sans-serif;max-width:1000px;margin:40px auto;padding:0 20px;color:#1c1c1e;background:#fff}"
        "h2{margin-top:36px;border-bottom:1px solid #d8d8dc;padding-bottom:6px}.wide{overflow-x:auto}"
        "table{border-collapse:collapse;width:100%;font-size:14px}th,td{border:1px solid #d8d8dc;padding:7px 10px;text-align:left;vertical-align:top}th{background:#f2f2f4}"
    )
    return f'<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>Evindra report</title><style>{style}</style></head><body>' + "\n".join(out) + "</body></html>\n"


def save_ready(result, folder):
    """Write the model files of box 2 into the run folder."""
    ready, target = result.ready, result.manifest["goal"]["target"]
    codes = ready["target_codes"]
    best = best_version(result)
    schema = {"final_files": best, "target": target, "target_codes": codes, "input_columns": list(result.X_train), "versions": {}}
    for name, v in ready["versions"].items():
        builder = v["pipeline"].named_steps["features"]
        label = target
        while label is not None and label in v["train"].columns:
            label += "_target"
        for part, table, y in (("train", v["train"], result.y_train), ("test", v["test"], result.y_test)):
            table = table.copy()
            if y is not None:
                table[label] = y.astype(str).map(codes) if codes else pd.to_numeric(y)
            table.to_csv(folder / data_file(part, name, best), index=False)
        schema["versions"][name] = {
            "target_column": label,
            "columns": [
                {"name": c, "type": "number", "from": list(builder.source_.get(c, ("several columns",)))}
                for c in v["train"].columns
            ],
        }
    write_json(folder / "schema.json", schema)
    write_json(folder / "decisions.json", {"decisions": ready["decisions"], "overrides": ready["overrides"], "left_out": ready["left_out"], "gate_c": {"confirmed": False, "changes": [], **result.review}})
    text = write_report(result)
    (folder / "report.md").write_text(text, encoding="utf-8")
    (folder / "report.html").write_text(report_page(text), encoding="utf-8")
    if cloudpickle is None:
        print("pipeline.joblib was not saved. Run  pip install cloudpickle  and start again.")
        return
    with (folder / "pipeline.joblib").open("wb") as stream:
        cloudpickle.dump({"target_codes": codes, **{k: v["pipeline"] for k, v in ready["versions"].items()}}, stream)


def save_models(result, folder):
    """Write the ranking, the test predictions and the recommended model of box 3."""
    m = result.models
    m["ranking"].to_csv(folder / "ranking.csv", index=False)
    m["predictions"].to_csv(folder / "test_predictions.csv", index=False)
    plain = {k: m[k] for k in ("metric", "recommended_metric", "positive", "baseline_cv", "baseline_test", "beats_baseline", "reading", "errors", "notes", "skipped", "decisions", "test_scores", "folds", "cv_rows", "seconds")}
    plain["ranking"] = [{k: None if isinstance(v, float) and not math.isfinite(v) else v for k, v in r.items()} for r in m["ranking"].to_dict("records")]
    plain = {k: None if isinstance(v, float) and not math.isfinite(v) else v for k, v in plain.items()}
    write_json(folder / "models.json", plain)
    if cloudpickle is not None:
        with (folder / "model.joblib").open("wb") as stream:
            cloudpickle.dump(m["best"], stream)


EXPORTS = ("all", "linear", "tree", "report")


def in_export(name, include):
    """linear and tree leave out the files of the other version. report holds no data tables."""
    if include == "report":
        return name in {"report.html", "report.md", "decisions.json", "ranking.csv", "models.json"}
    return not name.endswith({"linear": "_tree.csv", "tree": "_linear.csv"}.get(include, "\0"))


def save_run(result, parent="evindra_runs", include="all"):
    if include not in EXPORTS:
        raise ValueError("Choose from " + ", ".join(EXPORTS) + ".")
    folder = Path(parent) / datetime.now(timezone.utc).strftime("run-%Y%m%dT%H%M%S-%fZ")
    folder.mkdir(parents=True, exist_ok=False)
    manifest = result.manifest
    header = manifest["goal"]["target"]
    indices = []
    for label, X, y in (
        ("train", result.X_train, result.y_train),
        ("test", result.X_test, result.y_test),
    ):
        table = X.copy(deep=False)
        if y is not None:
            table[header] = y
        table.to_csv(folder / f"{label}.csv", index=False)
        indices.append(
            pd.DataFrame(
                {
                    "record_index": X.index,
                    "partition": label,
                    "position_in_partition": np.arange(len(X)),
                }
            )
        )
    pd.concat(indices, ignore_index=True).to_csv(folder / "split.csv", index=False)
    write_json(folder / "plan.json", {k: v for k, v in manifest.items() if k != "history"})
    write_json(folder / "history.json", manifest["history"])
    write_json(
        folder / "quality.json", {"raw": result.raw_quality, "training": result.train_quality}
    )
    if result.ready:
        save_ready(result, folder)
    if result.models:
        save_models(result, folder)
    archive = folder.with_suffix(".zip")
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as bundle:
        for p in sorted(folder.iterdir()):
            if in_export(p.name, include):
                bundle.write(p, arcname=p.name if p.name in MAIN_FILES or not result.models else f"{OTHER_FOLDER}/{p.name}")
    return archive


def show_result(result):
    if result is None:
        print("No confirmed split to display.")
        return
    plan = result.manifest["plan"]
    print(
        f"\n{result.manifest['goal']['task']} • {plan['strategy']} • {result.manifest['actual_test_pct']}% test"
    )
    print("Train", result.X_train.shape, "  Test", result.X_test.shape)
    print("Target", result.manifest["goal"]["target"], "  Metric", plan["metric"])
    report = pd.DataFrame(result.train_quality["columns"]).set_index("column")
    report["storage"] = result.X_train.dtypes.astype(str)
    print(report[["kind", "storage", "missing_pct", "unique", "review"]].to_string())
    print("Training columns above 60% missing", result.train_quality["over_60_pct_missing"])
    if result.y_train is not None and result.manifest["goal"]["task"] == "classification":
        print("Training class counts")
        print(result.y_train.value_counts().head(20).to_string())
    print(
        "Access result.X_train, result.X_test, result.y_train, result.y_test and result.manifest."
    )
