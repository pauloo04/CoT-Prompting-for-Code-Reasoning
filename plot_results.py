import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, to_rgb
from matplotlib.lines import Line2D
import pandas as pd
from scipy.stats import binomtest

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", None)
CSV = sys.argv[1] if len(sys.argv) > 1 else "results.csv"
OUT = "figures"
os.makedirs(OUT, exist_ok=True)

METHODS = ["direct", "few_shot", "zero_shot_cot", "few_shot_cot", "structured_cot"]
METHOD_LABEL = {
    "direct": "Direct",
    "few_shot": "Few-Shot",
    "zero_shot_cot": "Zero-Shot\nCoT",
    "few_shot_cot": "Few-Shot\nCoT",
    "structured_cot": "Structured\nCoT",
}
METHOD_SHORT = {
    "direct": "Direct",
    "few_shot": "Few-Shot",
    "zero_shot_cot": "Zero-Shot CoT",
    "few_shot_cot": "Few-Shot CoT",
    "structured_cot": "Structured CoT",
}
MODELS = ["Claude Sonnet 5.5", "Gemini 4 Hydrogen", "GPT-6 Luna", "Gemini 3.1 Flash-Lite"]

BLUE = "#257de0"
GRAY = "#9c9c9c"
TEXT = "#191919"
TEXT_2 = "#666666"
GRID = "#e5e5e5"
SEQ_BLUE = ["#cce3fd", "#b6d5f8", "#9dc8f7", "#84b9f3", "#6aabf1", "#519ced",
            "#338ced", "#257de0", "#2370cd", "#1b64be", "#1757ac", "#0f4a96"]

COL1 = 3.5
COL2 = 7.16

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8,
    "axes.titlesize": 8,
    "axes.labelsize": 8,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "legend.fontsize": 7,
    "text.color": TEXT,
    "axes.labelcolor": TEXT,
    "xtick.color": TEXT_2,
    "ytick.color": TEXT_2,
    "axes.edgecolor": GRID,
    "axes.linewidth": 0.8,
    "pdf.fonttype": 42,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.03,
})

def save(fig, name):
    fig.savefig(os.path.join(OUT, name + ".pdf"))
    fig.savefig(os.path.join(OUT, name + ".png"))
    plt.close(fig)
    print("saved", os.path.join(OUT, name + ".pdf"))

df = pd.read_csv(CSV)
if "error" in df.columns:
    n_err = int(df["error"].sum())
    if n_err:
        print(f"Excluding {n_err} failed calls")
    df = df[df["error"] == 0]
df["total_tokens"] = df["input_tokens"] + df["output_tokens"]
if "reasoning_tokens" not in df.columns:
    df["reasoning_tokens"] = 0
df["hidden_reasoning"] = df["reasoning_tokens"].clip(lower=0)

acc_s = df.pivot_table(index="model", columns="prompt_variant", values="is_correct_strict", aggfunc="mean").loc[MODELS, METHODS] * 100
acc_l = df.pivot_table(index="model", columns="prompt_variant", values="is_correct_lenient", aggfunc="mean").loc[MODELS, METHODS] * 100

acc_table = pd.concat({"strict": acc_s, "lenient": acc_l}, axis=1).round(1)
acc_table.to_csv(os.path.join(OUT, "table_accuracy.csv"))

cost = df.groupby(["model", "prompt_variant"]).agg(
    accuracy_strict=("is_correct_strict", "mean"),
    correct=("is_correct_strict", "sum"),
    input_tokens=("input_tokens", "mean"),
    output_tokens=("output_tokens", "mean"),
    hidden_reasoning_tokens=("hidden_reasoning", "mean"),
    total_tokens=("total_tokens", "mean"),
    total_tokens_sum=("total_tokens", "sum"),
    latency_mean=("latency_sec", "mean"),
    latency_median=("latency_sec", "median"),
).reset_index()
cost["accuracy_strict"] *= 100
cost["tokens_per_correct_answer"] = cost["total_tokens_sum"] / cost["correct"]
cost = cost.drop(columns="total_tokens_sum")
cost["prompt_variant"] = pd.Categorical(cost["prompt_variant"], METHODS)
cost["model"] = pd.Categorical(cost["model"], MODELS)
cost = cost.sort_values(["model", "prompt_variant"])
cost.round(2).to_csv(os.path.join(OUT, "table_cost.csv"), index=False)

# Exact McNemar test: Direct vs each other method
rows = []
for m in MODELS:
    d = df[df["model"] == m].pivot_table(index="test_id", columns="prompt_variant", values="is_correct_strict")
    for v in METHODS[1:]:
        fixed = int(((d["direct"] == 0) & (d[v] == 1)).sum())
        broken = int(((d["direct"] == 1) & (d[v] == 0)).sum())
        p = binomtest(min(fixed, broken), fixed + broken, 0.5).pvalue if fixed + broken else 1.0
        rows.append({"model": m, "method": v, "direct_wrong_method_right": fixed,
                     "direct_right_method_wrong": broken, "p": p})
mc = pd.DataFrame(rows)
order = mc["p"].sort_values().index
running, adj = 0.0, {}
for rank, i in enumerate(order):
    running = max(running, min(1.0, (len(mc) - rank) * mc.loc[i, "p"]))
    adj[i] = running
mc["p_holm"] = pd.Series(adj)
mc.round(5).to_csv(os.path.join(OUT, "table_mcnemar.csv"), index=False)
significant = {(r.model, r.method) for r in mc.itertuples() if r.p_holm < 0.05 and r.direct_wrong_method_right > r.direct_right_method_wrong}

fails = (1 - df.pivot_table(index="test_id", columns="model", values="is_correct_strict", aggfunc="mean")) * len(METHODS)
fails = fails[MODELS].round().astype(int)
fails["total"] = fails.sum(axis=1)
fails.sort_values("total", ascending=False).to_csv(os.path.join(OUT, "table_failures.csv"))

# Accuracy heatmap
cmap = LinearSegmentedColormap.from_list("seq_blue", SEQ_BLUE)
fig, ax = plt.subplots(figsize=(COL1, 1.95))
ax.imshow(acc_s.values, cmap=cmap, vmin=30, vmax=100, aspect="auto")
for i, m in enumerate(MODELS):
    for j, v in enumerate(METHODS):
        val, val_l = acc_s.loc[m, v], acc_l.loc[m, v]
        r, g, b = to_rgb(cmap((val - 30) / 70))
        ink = "white" if (0.2126 * r + 0.7152 * g + 0.0722 * b) < 0.5 else TEXT
        star = "*" if (m, v) in significant else ""
        ax.text(j, i - (0.1 if val_l != val else 0), f"{val:.1f}{star}", ha="center", va="center",
                fontsize=7.5, color=ink, fontweight="bold")
        if val_l != val:
            ax.text(j, i + 0.27, f"({val_l:.1f})", ha="center", va="center", fontsize=6, color=ink)
for k in range(len(METHODS) + 1):
    ax.axvline(k - 0.5, color="white", lw=2)
for k in range(len(MODELS) + 1):
    ax.axhline(k - 0.5, color="white", lw=2)
ax.set_xticks(range(len(METHODS)), [METHOD_LABEL[v] for v in METHODS])
ax.set_yticks(range(len(MODELS)), MODELS)
ax.tick_params(length=0, labelcolor=TEXT)
ax.xaxis.tick_top()
for s in ax.spines.values():
    s.set_visible(False)
save(fig, "fig1_accuracy_heatmap")

# Accuracy vs tokens
MARKERS = {"direct": "o", "few_shot": "s", "zero_shot_cot": "^", "few_shot_cot": "D", "structured_cot": "P"}
xmax = cost["total_tokens"].max() * 1.08
fig, axes = plt.subplots(2, 2, figsize=(COL1, 3.0), sharex=True, sharey=True)
for ax, m in zip(axes.flat, MODELS):
    sub = cost[cost["model"] == m]
    for r in sub.itertuples():
        is_cot = "cot" in r.prompt_variant
        ax.scatter(r.total_tokens, r.accuracy_strict, s=34, marker=MARKERS[r.prompt_variant],
                   color=BLUE if is_cot else GRAY, edgecolor="white", linewidth=1.1, zorder=3)
    ax.set_title(m, color=TEXT, pad=3)
    ax.set_xlim(0, xmax)
    ax.set_ylim(25, 105)
    ax.set_yticks([25, 50, 75, 100])
    ax.set_xticks([0, 500, 1000, 1500])
    ax.grid(color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)
    for s_ in ax.spines.values():
        s_.set_visible(False)
for ax in axes[1]:
    ax.set_xlabel("Mean tokens per call")
for ax in axes[:, 0]:
    ax.set_ylabel("Accuracy (%)")
handles = [Line2D([], [], marker=MARKERS[v], linestyle="", markersize=5.5,
                  markerfacecolor=BLUE if "cot" in v else GRAY, markeredgecolor="white",
                  label=METHOD_SHORT[v]) for v in METHODS]
fig.legend(handles=handles, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.09),
           handletextpad=0.2, columnspacing=0.9)
fig.tight_layout(h_pad=0.8, w_pad=0.6)
save(fig, "fig2_accuracy_vs_tokens")

print("\nAccuracy (strict):\n", acc_s.round(1))
print("\nSignificant improvements over Direct (Holm p < 0.05):", sorted(significant))