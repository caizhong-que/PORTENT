"""Dump the four E5 smoke metrics files."""
import json


RUNS = {
    "CADETS_0516": "outputs/_smoke_cadets_e5_0516/cadets_e5_seed17_flashrt_rep",
    "CADETS_0517": "outputs/_smoke_cadets_e5/cadets_e5_seed17_flashrt_rep",
    "THEIA": "outputs/_smoke_theia_e5/theia_e5_seed17_flashrt_rep",
    "CLEARSCOPE": "outputs/_smoke_clearscope_e5/clearscope_e5_seed17_flashrt_rep",
    "CADETS_0516_a10": "outputs/_smoke_cadets_e5_0516_a10/cadets_e5_seed17_flashrt_rep",
    "CADETS_0517_a10": "outputs/_smoke_cadets_e5_a10/cadets_e5_seed17_flashrt_rep",
    "THEIA_a10": "outputs/_smoke_theia_e5_a10/theia_e5_seed17_flashrt_rep",
    "CLEARSCOPE_a10": "outputs/_smoke_clearscope_e5_a10/clearscope_e5_seed17_flashrt_rep",
}


def main() -> None:
    for name, d in RUNS.items():
        m = json.load(open(d + "/metrics.json"))
        dl = m.get("delay", {})
        eff = m["efficiency"]
        print(f"== {name} ==")
        print(f"  auroc={m.get('auroc'):.4f} auprc={m.get('auprc'):.4f} "
              f"f1={m.get('f1'):.4f} p={m.get('precision'):.4f} "
              f"r={m.get('recall'):.4f}")
        print(f"  alerts={m.get('n_alerts')} fp={m.get('false_positives')} "
              f"n_inst={m.get('n_instances')} n_pos={m.get('n_positive')}")
        print(f"  fp/M={m.get('fp_per_million_events'):.1f} "
              f"alerts/hh={m.get('alerts_per_host_hour'):.1f}")
        print(f"  stage_recall={dl.get('stage_recall')} "
              f"detected={dl.get('detected_stages')} "
              f"undetected={dl.get('undetected_stages')}")
        print(f"  median_delay={dl.get('median_delay')} "
              f"p95={dl.get('p95_delay')}")
        print(f"  test_windows={eff['test_windows']} "
              f"test_events={eff['test_events']} "
              f"infer_s={eff['inference_seconds']:.0f} "
              f"thr={eff['throughput_events_per_s']:.0f}")
        print(f"  latency mean={eff['window_latency_ms']['mean']:.0f} "
              f"p95={eff['window_latency_ms']['p95']:.0f} ms "
              f"peakGPU={eff.get('peak_gpu_mb', 0):.0f} "
              f"peakCPU={eff.get('peak_cpu_mb', 0):.0f}")


if __name__ == "__main__":
    main()
