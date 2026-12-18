"""Inject benchmark tables and figures into README, whitepaper (md+html) and pitch.html.

python scripts/inject_benchmarks.py
Run once after make_charts.py; README and pitch blocks are marker-delimited and re-runnable, whitepaper placeholders are filled once.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_charts as mc  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
res = mc.load()
pts = mc.flops_points(res)
cdf = json.loads((ROOT / "data/lite_cdf_5104.json").read_text(encoding="utf-8"))
full = json.loads((ROOT / "models/results.json").read_text(encoding="utf-8"))

FIGS = [
    ("1_pareto_compute_frontier.png", "Inference-compute Pareto frontier: FLOPs per query versus ETA error."),
    ("2_lynxpace_pro_loss_curve.png", "lynxpace-1 pro training loss over 6,434 steps; dashed line is the epoch 1 to 2 boundary."),
    ("3_error_by_turn_stage.png", "Mean token error by turn stage for the local models and the frontier CLIs."),
    ("4_error_cdf_coverage.png", "lynxpace-1 lite error CDF on 5,104 held-out ticks and quantile-band coverage."),
]
FIG = {f[0][0]: f for f in FIGS}
HARNESS = {"deepseek-v4.1-flash": "opencode (headless)", "kimi-k3.1-pro": "opencode (headless)",
           "gpt-6-luna": "opencode (headless)", "claude-sonnet-5.5": "Claude Code", "claude-opus-5.5": "Claude Code"}
ROWS = ["typical", "stats", "lynxpace-1 lite", "lynxpace-1 flash", "lynxpace-1 pro ep1", "lynxpace-1 pro ep2",
        "deepseek-v4.1-flash", "kimi-k3.1-pro", "gpt-6-luna", "claude-sonnet-5.5", "claude-opus-5.5"]
LINEAGE = ("lynxpace-1 lite is derived from BGE-small + XGBoost; lynxpace-1 flash from RWKV-7 0.4B; "
           "lynxpace-1 pro from RWKV-7 1.5B.")


def fl(m):
    if m not in pts:
        return "~0 (lookup)"
    lo, hi = pts[m]
    f = lambda v: f"{v:.1e}".replace("e+", "e")
    return f(lo) if hi <= lo * 1.01 else f"{f(lo)} to {f(hi)}"


def n_of(m):
    return res[m].get("n", 100)


def bench_rows():
    out = []
    for m in ROWS:
        r = res[m]
        out.append([m + ("*" if n_of(m) < 100 else ""), str(n_of(m)), f"{r['mae_tokens']:,.0f}", f"{r['mae_s']:.1f}",
                    f"{r['median_err_s']:.1f}", fl(m), HARNESS.get(m, "local")])
    return out


BENCH_HEAD = ["Model", "n", "Token MAE", "ETA MAE (s)", "ETA median (s)", "FLOPs / query", "Harness"]
FULL_HEAD = ["Model", "Token MAE", "Step MAE", "ETA MAE (s)", "ETA median (s)", "ms / est"]
FULL_ROWS = [
    ("Always typical median", "typical"), ("Stats only (XGBoost)", "stats"), ("Direct-seconds ablation", "direct_sec"),
    ("lynxpace-1 lite", "lite"), ("lynxpace-1 flash", "rwkv-0.4b"), ("lynxpace-1 pro (epoch 2)", "rwkv-1.5b"),
]


def full_rows():
    out = []
    for label, k in FULL_ROWS:
        r = full[k]
        tok = "—" if k == "direct_sec" else f"{r['mae_tokens']:,.1f}"
        stp = "—" if k == "direct_sec" else f"{r['mae_steps']:.2f}"
        out.append([label, tok, stp, f"{r['mae_s']:.1f}", f"{r['median_err_s']:.1f}", f"{r['ms_per_estimate']:,.1f}"])
    return out


STAGES = mc.STAGES
STAGE_HEAD = ["Model"] + STAGES


def stage_rows():
    out = []
    for m in ROWS:
        st = res[m]["by_stage"]
        out.append([m + ("*" if n_of(m) < 100 else "")] +
                   [f"{st[s]['mae_tokens']:,.0f}" if s in st else "—" for s in STAGES])
    return out


def md_table(head, rows):
    return "\n".join(["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] +
                     ["| " + " | ".join(r) + " |" for r in rows])


def html_table(head, rows):
    def cell(tag, i, v):
        return f'<{tag} class="num">{v}</{tag}>' if i else f"<{tag}>{v}</{tag}>"
    th = "".join(cell("th", i, h) for i, h in enumerate(head))
    body = "".join("<tr>" + "".join(cell("td", i, c) for i, c in enumerate(r)) + "</tr>" for r in rows)
    return f"<table><thead><tr>{th}</tr></thead><tbody>{body}</tbody></table>"


p = cdf["percentiles_s"]
E1 = res["lynxpace-1 pro ep1"]
E2 = res["lynxpace-1 pro ep2"]
READING = [
    f"On the full 5,104-example split lynxpace-1 lite has the lowest token and step error and the lowest median ETA error "
    f"({full['lite']['median_err_s']}s). lynxpace-1 pro (epoch 2) is the best model on early turns (6,454 token MAE versus 6,999.9 for lite), "
    f"and no tier beats the stats-only baseline by a wide margin.",
    f"On the 100-row stratified slice every model lands inside a narrow band: mean ETA error is "
    f"{min(res[m]['mae_s'] for m in ROWS if m != 'claude-opus-5.5'):.1f}s to {max(res[m]['mae_s'] for m in ROWS):.1f}s. At n=100 that spread is within noise, "
    f"so the honest reading is that the frontier CLIs do not clearly beat a 1e10-FLOP model here. The clearest separation is lynxpace-1 pro epoch 1 "
    f"(median {E1['median_err_s']}s) versus epoch 2 ({E2['median_err_s']}s): epoch 2 is worse on this slice, so checkpoint selection matters.",
    f"Compute spans four orders of magnitude: about 1e10 FLOPs per query for lite, about 1e12 for pro, and 1e13 to 3e14 for the frontier "
    f"models. Kimi's cost is dominated by its thinking tokens ({res['kimi-k3.1-pro']['avg_out_tokens']:.0f} output plus thinking tokens per query). "
    f"On the median-error frontier the non-dominated points are lite, flash and pro epoch 1.",
    f"The error distribution is heavy-tailed: lite's p50 / p75 / p90 error is {p['p50']}s / {p['p75']}s / {p['p90']}s, so the mean (93.1s) "
    f"is driven by a few long debugging spirals. Its [low, high] bands cover only {cdf['eta_band_coverage']*100:.1f}% (ETA) and "
    f"{cdf['tok_band_coverage']*100:.1f}% (tokens) of outcomes against a 60% target, so the bands are under-covered.",
]
CAVEAT = ("Frontier numbers use each vendor's official harness (Claude Code for Claude; opencode headless for the open and Luna models) on the same "
          "100-row seed-1 slice. claude-opus-5.5 is a partial run (n=27, cold_start and early rows only) and is excluded from the frontier line. "
          "gemini-4-neon is pending. FLOPs = 2 x N_active x (T_in + T_out) with T_in = 312 uncached trace tokens and T_out = measured output + thinking "
          "tokens; closed-model active parameters are estimates (Luna 8-30B, Sonnet 30-100B, Opus 100-300B), shown as ranges. * = partial run.")


def md_block(h):
    s = f"{h} 100-row benchmark: local tiers versus frontier CLIs\n\n" if h else ""
    s += md_table(BENCH_HEAD, bench_rows()) + "\n\n"
    s += f"![{FIGS[0][1]}](figures/{FIGS[0][0]})\n\n"
    s += f"<sub>{CAVEAT}</sub>\n"
    return s


def fig_md(i, prefix="figures/"):
    return f"![{FIGS[i][1]}]({prefix}{FIGS[i][0]})"


def fig_html(i, prefix="figures/"):
    return (f'<figure class="chart"><img src="{prefix}{FIGS[i][0]}" alt="{FIGS[i][1]}" loading="lazy" />'
            f"<figcaption>Figure {i + 1}. {FIGS[i][1]}</figcaption></figure>")


CSS = ("    figure.chart { margin: 20px 0 26px; }\n    figure.chart img { width: 100%; height: auto; border: 1px solid var(--rule, #e5e3dd); "
       "border-radius: 8px; }\n    figure.chart figcaption { font-size: 13px; color: var(--ink-muted, #666); margin-top: 6px; }\n"
       "    .bench-note { font-size: 13px; color: var(--ink-muted, #666); }\n")


def put(path, subs, css=False):
    s = Path(path).read_text(encoding="utf-8")
    for a, b in subs:
        if a not in s:
            print("MISSING", path, a[:60])
        s = s.replace(a, b)
    if css and "figure.chart" not in s:
        s = s.replace("</style>", CSS + "  </style>", 1)
    Path(path).write_text(s, encoding="utf-8")


def main():
    # ---- whitepaper.md ----
    main_md = (f"The first table is the full held-out split (5,104 examples, 111 sessions). {LINEAGE}\n\n" + md_table(FULL_HEAD, full_rows())
               + "\n\n" + md_block("**100-row benchmark.**").replace("**100-row benchmark.** 100-row benchmark: ", "**100-row benchmark:** ")
               + "\n" + fig_md(1) + "\n")
    stage_md = ("Token MAE by stage on the 100-row slice (15 cold_start, 30 early, 35 mid, 20 late):\n\n" + md_table(STAGE_HEAD, stage_rows())
                + "\n\n" + fig_md(2) + "\n")
    read_md = "\n".join(f"- {t}" for t in READING) + "\n\n" + fig_md(3) + "\n"
    status_md = ("> **Status (December 2026):** lynxpace-1 flash and pro checkpoints have been scored (Section 7). The final checkpoint is not selected yet: "
                 "epoch 1 and epoch 2 of pro are both reported. `rwkv_eta/score.py` scores a merged checkpoint on the same `data/test.jsonl` split and appends its row to `models/results.json`.")
    s = Path(ROOT / "docs/whitepaper.md").read_text(encoding="utf-8")
    import re
    s = re.sub(r"> \*\*Status \(December 2026\):\*\*.*", status_md, s, count=1)
    s = s.replace("<!-- RESULTS_MAIN -->", main_md).replace("<!-- RESULTS_STAGE -->", stage_md).replace("<!-- RESULTS_READING -->", read_md)
    s = s.replace("Fine-tuning in progress — results pending", "Fine-tuned and scored (Section 7); final checkpoint not selected")
    s = s.replace("lynxpace-1 RWKV-7 fine-tuning is in progress; post-training results are marked as pending.", "lynxpace-1 flash and pro are scored in Section 7.")
    s = re.sub(r"- \*\*lynxpace-1 flash and pro are not finished\.\*\*.*",
               "- **lynxpace-1 flash and pro are not finished.** Both epochs of pro and the 0.4B flash model are scored, but checkpoint selection is open: on the 100-row slice epoch 1 beats epoch 2. The next step is to select by held-out error across more checkpoints.", s, count=1)
    Path(ROOT / "docs/whitepaper.md").write_text(s, encoding="utf-8")

    # ---- whitepaper.html ----
    h = Path(ROOT / "docs/whitepaper.html").read_text(encoding="utf-8")
    main_h = (f"<p>The first table is the full held-out split (5,104 examples, 111 sessions). {LINEAGE}</p>" + html_table(FULL_HEAD, full_rows())
              + "<h4>100-row benchmark: local tiers versus frontier CLIs</h4>" + html_table(BENCH_HEAD, bench_rows())
              + fig_html(0) + fig_html(1) + f'<p class="bench-note">{CAVEAT}</p>')
    stage_h = ("<p>Token MAE by stage on the 100-row slice (15 cold_start, 30 early, 35 mid, 20 late).</p>" + html_table(STAGE_HEAD, stage_rows()) + fig_html(2))
    read_h = "<ul>" + "".join(f"<li>{t}</li>" for t in READING) + "</ul>" + fig_html(3)
    h = h.replace("<!-- RESULTS_MAIN -->", main_h).replace("<!-- RESULTS_STAGE -->", stage_h).replace("<!-- RESULTS_READING -->", read_h)
    h = re.sub(r'(<div class="notice-title">Status — December 2026</div>\s*<p>).*?(</p>)',
               r"\1lynxpace-1 flash and pro checkpoints have been scored (Section 07). The final checkpoint is not selected yet: epoch 1 and epoch 2 of pro are both reported.\2",
               h, count=1, flags=re.S)
    h = h.replace('<span class="badge badge-warn">Training</span>', '<span class="badge badge-good">Scored</span>')
    h = re.sub(r"<li><strong>lynxpace-1 flash and pro are not finished\.</strong>.*?</li>",
               "<li><strong>lynxpace-1 flash and pro are not finished.</strong> Both epochs of pro and the 0.4B flash model are scored, but checkpoint selection is open: on the 100-row slice epoch 1 beats epoch 2.</li>",
               h, count=1, flags=re.S)
    Path(ROOT / "docs/whitepaper.html").write_text(h, encoding="utf-8")
    put(ROOT / "docs/whitepaper.html", [], css=True)

    # ---- pitch.html: new section after training ----
    pitch = Path(ROOT / "docs/pitch.html").read_text(encoding="utf-8")
    sec = ('      <!-- BENCH:START -->\n      <section id="benchmarks">\n        <h2>Benchmarks</h2>\n'
           f"        <p>{LINEAGE} All numbers are from the held-out split; the figures use a 100-row stratified slice shared with the frontier CLIs.</p>\n"
           + html_table(FULL_HEAD, full_rows()) + html_table(BENCH_HEAD, bench_rows())
           + "".join(fig_html(i) for i in range(4)) + f'<p class="bench-note">{CAVEAT}</p>\n      </section>\n      <!-- BENCH:END -->\n\n')
    if "<!-- BENCH:START -->" in pitch:
        pitch = re.sub(r"      <!-- BENCH:START -->.*?<!-- BENCH:END -->\n\n", lambda _: sec, pitch, flags=re.S)
    else:
        pitch = pitch.replace("      <!-- SECTION 05: LINKSPACE AGENT IMPLEMENTATION SPEC -->", sec + "      <!-- SECTION 05: LINKSPACE AGENT IMPLEMENTATION SPEC -->", 1)
    pitch = pitch.replace("<td>Training in progress — metrics pending</td>", "<td>Scored — see Benchmarks</td>")
    pitch = pitch.replace("Fine-tuning is still in progress; post-training metrics are pending.", "Fine-tuned checkpoints are scored in the Benchmarks section below.")
    Path(ROOT / "docs/pitch.html").write_text(pitch, encoding="utf-8")
    put(ROOT / "docs/pitch.html", [], css=True)

    # ---- README ----
    r = Path(ROOT / "README.md").read_text(encoding="utf-8")
    block = ("<!-- BENCH:START -->\n### 100-row benchmark: local tiers versus frontier CLIs\n\n" + md_table(BENCH_HEAD, bench_rows()) + "\n\n"
             + "\n\n".join(fig_md(i, "docs/figures/") for i in range(4)) + f"\n\n<sub>{CAVEAT}</sub>\n<!-- BENCH:END -->\n")
    if "<!-- BENCH:START -->" in r:
        r = re.sub(r"<!-- BENCH:START -->.*?<!-- BENCH:END -->\n", lambda _: block, r, flags=re.S)
    else:
        r = r.replace("## Usage\n", block + "\n## Usage\n", 1)
    Path(ROOT / "README.md").write_text(r, encoding="utf-8")
    print("injected")


if __name__ == "__main__":
    main()
