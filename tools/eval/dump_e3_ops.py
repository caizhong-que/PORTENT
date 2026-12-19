"""Dump per-seed E3 operational/delay/stage values for table auditing."""
import json


RUNS = {
    "cadets_06": "outputs/cadets_attack06_15s_full/cadets_seed%s_flashrt_rep",
    "cadets_12": "outputs/cadets_attack12_15s_full/cadets_seed%s_flashrt_rep",
    "cadets_13": "outputs/cadets_attack13_15s_full/cadets_seed%s_flashrt_rep",
    "theia_firefox": "outputs/theia_firefox_15s/theia_seed%s_flashrt_rep",
    "theia_browser": "outputs/theia_browser_15s/theia_seed%s_flashrt_rep",
    "clearscope": "outputs/clearscope_e3/clearscope_seed%s_flashrt_rep",
}


def main() -> None:
    for s in ["17", "29", "41"]:
        print(f"=== seed {s} ===")
        for name, t in RUNS.items():
            m = json.load(open((t % s) + "/metrics.json"))
            d = m.get("delay", {})
            print(
                f"  {name}: fp/M={m.get('fp_per_million_events', 0):.1f} "
                f"alerts/hh={m.get('alerts_per_host_hour', 0):.1f} "
                f"stage_recall={d.get('stage_recall')} "
                f"undetected={d.get('undetected_stages')} "
                f"median_delay={d.get('median_delay')} "
                f"p95_delay={d.get('p95_delay')}"
            )


if __name__ == "__main__":
    main()
