"""Run real A5 UB rescue predictions, then verify a bounded independent sample."""
import argparse
import csv
import json
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(ROOT))

from third_party.ascend.costmodel.ub import adapter as ub  # noqa: E402


def write_csv(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def fields(options):
    cv = ub.cv_key(options)
    mode = dict(options.get(ub.MODE, ()))
    mb = "M" + "".join(str(mode[k]) for k in ub.LAYERS) if mode else "S" + str(options[ub.STAGES])
    return dict(cv="".join(str(int(x)) for x in cv[1:]) if cv[0] else "off", mb=mb, preload=int(options[ub.PRELOAD]),
                vf=options[ub.VF], options=json.dumps(options, separators=(",", ":")))


def select(rows, limit):
    """Select by model verdict only, never consult candidate references."""
    picked = {}
    # Always attempt a representative that passed. Sample a negative control
    # and another layout to expose false positives and routing errors.
    for test in (lambda r: r["action"] == "trial", lambda r: r["action"] == "over",
                 lambda r: r["cv"] != "off" and r["action"] == "trial", lambda r: r["action"] == "unknown"):
        if len(picked) >= limit:
            break
        for row in rows:
            if row["id"] not in picked and not row["same_as_original"] and test(row):
                picked[row["id"]] = row
                break
    for action in ("trial", "over", "unknown"):
        for row in rows:
            if len(picked) >= limit:
                break
            if row["action"] == action and not row["same_as_original"]:
                picked[row["id"]] = row
    return list(picked.values())


def compare(row, ref):
    """Separate validation controls from accepted, independently compiled rescues."""
    failed = ref.capacity is not None
    budget = row["capacity_B"]
    if (failed and (ref.capacity != budget or ref.size <= budget)) or (not failed and ref.size > budget):
        raise ValueError("reference does not match baseline capacity")
    pred = row["pred_B"]
    row.update(evidence=ref.evidence, compiler_B=ref.size, compile_ms=ref.ms,
               status="overflow" if failed else "success", actual_cv=ref.meta[ub.DYNAMIC])
    if pred is not None:
        err = pred - ref.size
        row.update(error_B=err, APE_pct=round(100 * abs(err) / ref.size, 6), lt20=5 * abs(err) < ref.size,
                   decision=("T" if (pred > budget) == failed else "F") + ("P" if pred > budget else "N"))
    row["rescued"] = row["action"] == "trial" and pred is not None and pred <= budget and not failed


def run_case(tag, spec, out, args):
    from offline_a5 import Kernel, OPT, TARGET, rescue
    from triton.runtime.autotuner import Config
    print(f"\n[{spec['suite']} / {tag}] {spec['kernel']}  |  A5 离线编译", flush=True)
    kernel = Kernel(args.workspace, spec)
    original = {
        ub.DYNAMIC: False, ub.STAGES: spec["stages"], ub.AUTO: spec["stages"] > 1, ub.PRELOAD:
        spec.get("preload", False), ub.VF: ub.VF_MODES[0]
    }
    if spec.get("cv"):
        vec, cross, gm, outer = spec["cv"]
        original.update({ub.DYNAMIC: True, **dict(zip(ub.SLOTS, (vec, cross, gm))), ub.OUTER: bool(outer)})
    b = kernel.compile(original)
    base = dict(suite=spec["suite"], case=tag, operator=spec["kernel"], tiling=json.dumps(spec["constants"]),
                warps=spec["warps"], original_B=b.size, capacity_B=b.capacity, original_ms=b.ms,
                original_evidence=b.evidence)
    write_csv(out / f"{tag}_baseline.csv",
              [{**base, **fields(original), "status": "overflow" if b.capacity else "success"}])
    if not b.capacity:
        print(f"[无需救援] 原始配置编译成功，UB {b.size:,} B")
        return dict(**base, result="baseline_success", requests=0, trials=0, checked=0, paired=0, lt20=0,
                    false_positive=0, false_negative=0, rescued=0, errors=0)
    if not b.pre or not b.size > b.capacity:
        raise RuntimeError("Missing original local PlanMemory snapshot or overflow evidence")
    print(f"[确认 UB 溢出] {b.size:,} B > {b.capacity:,} B，开始扩增", flush=True)
    effective = {k: b.meta[k] for k in ub.FIELDS if b.meta.get(k) is not None}
    failure = ub.Failure(b.size, b.capacity, b.text, effective, b.pre, None, TARGET, b.vf, str(OPT))
    stats = Counter()
    # Same production projection, budget and alias checks. No fake bench timings.
    trials, results, aliases = rescue.project_pool(Config({}, num_warps=spec["warps"],
                                                          num_stages=None), [failure], 0, ub, stats, kernel.lower,
                                                   verify_vector=not getattr(kernel.fn, "pre_run_hooks", True))
    pool = set(trials)
    rows, settings = [], {}
    for cfg, r in results.items():
        options = dict(cfg.kwargs)
        if cfg.num_stages is not None:
            options[ub.STAGES] = cfg.num_stages
        rid = f"J{r['candidate_id'][1]+1:04d}"
        settings[rid] = options
        pred = r["predicted_bytes"]
        action = "trial" if cfg in pool else "shared" if cfg in aliases else "unknown" if pred is None else "over"
        rows.append(
            dict(**base, id=rid, **fields(options), same_as_original=options == original, pred_B=pred, action=action,
                 shared_with=f"J{r['shared_with'][1]+1:04d}" if cfg in aliases else "", reason=r["reason"],
                 vf_status=r["vf_status"], binding=r["subblock_binding"],
                 **{k + "_ms": round(r[k + "_seconds"] * 1000, 6)
                    for k in ("adapter", "vf", "ub", "prediction")}, status="not_tested", evidence=None, actual_cv=None,
                 compiler_B=None, error_B=None, APE_pct=None, lt20=None, decision=None, compile_ms=None, rescued=False))
    # Prefer a single-axis switch for an interpretable A/B comparison.
    baseline = fields(original)

    def distance(row):
        return sum(row[key] != baseline[key] for key in ("cv", "mb", "preload", "vf"))

    selected = select(sorted(rows, key=distance), args.verify)
    # Freeze all predictions before any candidate runs. Never feed validation
    # results back into the model, and never credit a control as a rescue.
    write_csv(out / f"{tag}_frozen.csv", rows)
    print(
        f"[UB 筛选] {len(rows):,} 条，预算内 {stats['ub_eligible']:,}，去重后 {len(trials):,}，"
        f"超限 {stats['predicted_over']:,}，未知 {stats['unknown']:,}，实编抽查 {len(selected)}", flush=True)
    errors = []
    for row in selected:
        try:
            ref = kernel.compile(settings[row["id"]], validation=True)
            compare(row, ref)
        except Exception as exc:
            row["status"] = "unconfirmed"
            errors.append(f"{row['id']} {exc}")
            print(f"[未确认] {row['id']} {exc}", file=sys.stderr)
            continue
        label = "救援成功 · 离线编译" if row["rescued"] else "复核"
        ape = f"{row['APE_pct']:.3f}%" if row["APE_pct"] is not None else "未配对"
        predicted = f"{row['pred_B']} B" if row["pred_B"] is not None else "未知"
        print(
            f"[{label}] {row['id']} CV={row['cv']} MB={row['mb']} VF={row['vf']} preload={row['preload']} "
            f"预测 {predicted}，编译 {ref.size} B，误差 {ape}，{row['status']} {row['decision'] or ''}", flush=True)
    write_csv(out / f"{tag}_candidates.csv", rows)
    if selected:
        write_csv(out / f"{tag}_verified.csv", selected)
    if errors:
        (out / f"{tag}_errors.txt").write_text("\n".join(errors))
    count = sum(r["rescued"] for r in selected)
    if not count:
        print("[未确认救回] 本次抽查未发现放行且编译成功的候选，不能断言整个空间无解。")
    return dict(**base, result="rescued" if count else "not_confirmed", requests=len(rows), trials=len(trials),
                checked=len(selected), paired=sum(r["APE_pct"] is not None for r in selected),
                lt20=sum(r["lt20"] is True for r in selected), false_positive=sum(r["decision"] == "FP"
                                                                                  for r in selected),
                false_negative=sum(r["decision"] == "FN" for r in selected), rescued=count, errors=len(errors))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    choose = parser.add_mutually_exclusive_group()
    choose.add_argument("--case", help="Case ID or unique JIT name (default P09)")
    choose.add_argument("--suite", choices=("Q3", "Q4", "all"))
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--manifest", type=Path, default=HERE / "cases.json")
    parser.add_argument("--workspace", type=Path, default=ROOT.parent)
    parser.add_argument("--out", type=Path, help="Parent folder for timestamped reports")
    parser.add_argument("--verify", type=int, default=3, help="Max independent offline checks per case (1..99)")
    args = parser.parse_args()
    cases = json.loads(args.manifest.read_text(encoding="utf-8-sig"))
    if args.list:
        for key, case in cases.items():
            print(case["suite"], key, case["kernel"])
        return 0
    if not 1 <= args.verify <= 99:
        parser.error("--verify must be between 1 and 99")
    if args.suite:
        cases = {k: v for k, v in cases.items() if args.suite in (v["suite"], "all")}
    else:
        target = args.case or "P09"
        cases = {k: v for k, v in cases.items() if target in (k, v["kernel"])}
        if len(cases) != 1:
            parser.error("Unknown or ambiguous case. Use --list to check IDs.")
    if not cases or any(not k.replace("_", "").isalnum() for k in cases):
        parser.error("Empty suite or invalid case ID")
    output = (args.out or args.workspace / "reports") / datetime.now().strftime("demo-%Y%m%d-%H%M%S-%f")
    output.mkdir(parents=True)
    display = str(output)
    if display.startswith("/mnt/") and len(display) > 7:
        display = display[5].upper() + ":" + display[6:].replace("/", "\\")
    print(f"CSV → {display}", flush=True)
    summary = []
    verified = []
    failures = 0
    for tag, spec in cases.items():
        try:
            result = run_case(tag, spec, output, args)
            summary.append(result)
            write_csv(output / "summary.csv", summary)
            sample_path = output / f"{tag}_verified.csv"
            if sample_path.exists():
                with sample_path.open(encoding="utf-8-sig", newline="") as sample:
                    verified.extend(csv.DictReader(sample))
                write_csv(output / "verified_all.csv", verified)
            failures += result["errors"]
        except Exception as exc:
            import traceback
            (output / f"{tag}_errors.txt").write_text(traceback.format_exc())
            print(f"[执行失败] {tag}: {exc}", file=sys.stderr)
            failures += 1
    print(f"完成 {len(summary)}/{len(cases)}，救回 {sum(bool(i['rescued']) for i in summary)} 组，执行异常 {failures}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
