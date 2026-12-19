"""Per-seed pooled E3 operational metrics for Table operational_results."""
import json
import statistics as st


SEED_POOL = json.load(open("outputs/_seed_queue/seed_pool_table.json"))

RUNS = {
    "CADETS": {
        "days": ["06", "12", "13"],
        "run_dir": "outputs/cadets_attack{day}_15s_full",
        "metric_name": "cadets_seed{seed}_flashrt_rep",
    },
    "THEIA": {
        "days": ["firefox", "browser"],
        "run_dir": "outputs/theia_{day}_15s",
        "metric_name": "theia_seed{seed}_flashrt_rep",
    },
    "CLEARSCOPE": {
        "days": ["e3"],
        "run_dir": "outputs/clearscope_e3",
        "metric_name": "clearscope_seed{seed}_flashrt_rep",
    },
}


def main() -> None:
    for ds, spec in RUNS.items():
        print(f"== {ds} ==")
        for s in ["17", "29", "41"]:
            ent = SEED_POOL[ds]["per_seed"][s]
            fps = ent["fp"]
            alerts = ent["tp"] + ent["fp"]
            events = 0
            host_hours = 0.0
            medians = []
            p95s = []
            p99s = []
            detected = 0
            n_days = 0
            for day in spec["days"]:
                d = spec["run_dir"].format(day=day)
                m = json.load(open(f"{d}/{spec['metric_name'].format(seed=s)}/metrics.json"))
                al = m.get("n_alerts", 0)
                events += m["efficiency"]["test_events"]
                host_hours += al / max(1e-9, m.get("alerts_per_host_hour", 0))
                delay = m.get("delay", {})
                med = delay.get("median_delay")
                if med and med == med:
                    medians.append(med)
                p95 = delay.get("p95_delay")
                if p95 and p95 == p95:
                    p95s.append(p95)
                p99 = delay.get("p99_delay")
                if p99 and p99 == p99:
                    p99s.append(p99)
                detected += int(delay.get("detected_stages", 0) or 0)
                n_days += 1
            fp_m = fps / max(1e-9, events / 1e6)
            al_hh = alerts / max(1e-9, host_hours)
            med_v = st.median(medians) if medians else None
            p95_v = max(p95s) if p95s else None
            p99_v = max(p99s) if p99s else None
            med_s = f"{med_v:.0f}" if med_v else "--"
            p95_s = f"{p95_v:.0f}" if p95_v else "--"
            p99_s = f"{p99_v:.0f}" if p99_v else "--"
            print(
                f"  seed {s}: FP={fps} alerts={alerts} events={events/1e6:.3f}M "
                f"host_h={host_hours:.2f} FP/M={fp_m:.1f} alerts/hh={al_hh:.1f} "
                f"stage={detected}/{n_days} median={med_s} p95={p95_s} p99={p99_s}"
            )


if __name__ == "__main__":
    main()
