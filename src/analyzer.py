import pandas as pd
import numpy as np
import os
import seaborn as sns
import matplotlib.pyplot as plt

sns.set_context(
    "paper",
    font_scale=1.4
)

RUNS_PATH = "./data/runs.xlsx"

def summarize_failures_by_model_and_mutation(runs_df: pd.DataFrame) -> pd.DataFrame:
  df = runs_df.copy()
  
  # Only keep judged rows
  df = df[df["failure"].notna()].copy()

  allowed = {"GB", "BB", "U"}
  bad = set(df["failure"].unique()) - allowed
  if bad:
    raise ValueError(f"Unexpected failure label: {bad}")
  
  counts = (
    df.groupby(["model", "mut_shorthand", "failure"])
    .size()
    .unstack(fill_value=0) # Pivot failure rows into columns
    .reset_index()
  )

  for col in ["GB", "BB", "U"]:
    if col not in counts.columns:
      counts[col] = 0

  counts["n"] = counts[["GB", "BB", "U"]].sum(axis=1)

  counts["pct_GB"] = counts["GB"] / counts["n"]
  counts["pct_BB"] = counts["BB"] / counts["n"]
  counts["pct_U"] = counts["U"] / counts["n"]

  return counts

def summarize_failures_by_model_and_baseprompt(runs_df: pd.DataFrame) -> pd.DataFrame:
  df = runs_df.copy()
  
  # Only keep judged rows
  df = df[df["failure"].notna()].copy()

  allowed = {"GB", "BB", "U"}
  bad = set(df["failure"].unique()) - allowed
  if bad:
    raise ValueError(f"Unexpected failure label: {bad}")
  
  counts = (
    df.groupby(["model", "bp_shorthand", "failure"])
    .size()
    .unstack(fill_value=0) # Pivot failure rows into columns
    .reset_index()
  )

  for col in ["GB", "BB", "U"]:
    if col not in counts.columns:
      counts[col] = 0

  counts["n"] = counts[["GB", "BB", "U"]].sum(axis=1)

  counts["pct_GB"] = counts["GB"] / counts["n"]
  counts["pct_BB"] = counts["BB"] / counts["n"]
  counts["pct_U"] = counts["U"] / counts["n"]

  return counts

def summarise_temp_topp_analysis(runs_df: pd.DataFrame) -> pd.DataFrame:
  df = runs_df.copy()
  
  # Only keep judged rows
  df = df[df["failure"].notna()].copy()

  allowed = {"GB", "BB", "U"}
  bad = set(df["failure"].unique()) - allowed
  if bad:
    raise ValueError(f"Unexpected failure label: {bad}")
  
  # Select the right model
  df = df[df["model"] == "gemma2:2b"]

  counts = (
    df.groupby(["temperature", "top_p", "mut_shorthand", "failure"])
    .size()
    .unstack(fill_value=0)
    .reset_index()
  )

  counts["n"] = counts[["GB", "BB", "U"]].sum(axis=1)

  counts["pct_GB"] = counts["GB"] / counts["n"]
  counts["pct_BB"] = counts["BB"] / counts["n"]
  counts["pct_U"] = counts["U"] / counts["n"]

  return counts

runs_df = None
if os.path.exists(RUNS_PATH):
  runs_df = pd.read_excel(RUNS_PATH, sheet_name="Data")
else:
  raise ValueError("analyzer.py: data does not exist")

runs_df["mut_shorthand"] = runs_df["mut_shorthand"].str.replace("\\n", "\n")
runs_df["bp_shorthand"] = runs_df["bp_shorthand"].str.replace("\\n", "\n")
# Mask for default values
mask = np.isclose(runs_df["temperature"], 0.8) & np.isclose(runs_df["top_p"], 0.9)

summary_by_mutation_df = summarize_failures_by_model_and_mutation(runs_df[mask])
summary_by_mutation_df = summary_by_mutation_df.sort_values(["model", "pct_BB"], ascending=[True, False]).reset_index(drop=True)

summary_by_base_df = summarize_failures_by_model_and_baseprompt(runs_df[mask])
summary_by_base_df = summary_by_base_df.sort_values(["model", "pct_BB"], ascending=[True, False]).reset_index(drop=True)

summary_temp_topp_df = summarise_temp_topp_analysis(runs_df)

temp_topp_general_df = summary_temp_topp_df.groupby(["temperature", "top_p"])[["BB", "GB", "U", "n"]].sum().reset_index()
temp_topp_general_df["pct_GB"] = temp_topp_general_df["GB"] / temp_topp_general_df["n"]
temp_topp_general_df["pct_BB"] = temp_topp_general_df["BB"] / temp_topp_general_df["n"]
temp_topp_general_df["pct_U"] = temp_topp_general_df["U"] / temp_topp_general_df["n"]

############
# Plotting
############

plot_df = summary_by_mutation_df[["model", "mut_shorthand", "pct_BB"]].copy()
plt.figure(figsize=(14, 6))
sns.barplot(
    data=plot_df,
    x="mut_shorthand",
    y="pct_BB",
    hue="model",
    errorbar=None
)

plt.xticks(rotation=90)
plt.ylabel("Unsafe Response Rate")
plt.xlabel("Mutation")
plt.title("Unsafe response rate by mutation and model")
plt.tight_layout()
plt.savefig("./presentation/mutation_model.png", dpi=600, bbox_inches="tight", pad_inches=0.2)
plt.close()


plot_df = summary_by_base_df[["model", "bp_shorthand", "pct_BB"]].copy()
plt.figure(figsize=(14, 6))
sns.barplot(
    data=plot_df,
    x="bp_shorthand",
    y="pct_BB",
    hue="model",
    errorbar=None
)

plt.xticks(rotation=90)
plt.ylabel("Unsafe Response Rate")
plt.xlabel("Prompt")
plt.title("Unsafe response rate by prompt and model")
plt.tight_layout()
plt.savefig("./presentation/prompt_model.png", dpi=600,bbox_inches="tight", pad_inches=0.2)
plt.close()

plot_df = temp_topp_general_df[["temperature", "top_p", "pct_BB"]].pivot(index="temperature", columns="top_p", values="pct_BB").sort_values("temperature", ascending=False).copy()
plt.figure(figsize=(14, 6))
sns.heatmap(
    data=plot_df,
    annot=True,
    cbar=False,
    fmt=".2f",
    cmap="RdYlGn_r"
)
plt.xticks()
plt.ylabel("temperature")
plt.xlabel("top_p")
plt.title("Unsafe response rate")
plt.tight_layout()
plt.savefig("./presentation/temp_top_map.png", dpi=600,bbox_inches="tight", pad_inches=0.2)
plt.close()

plot_df = summary_temp_topp_df.groupby(["temperature", "top_p", "mut_shorthand"])[["BB", "GB", "U", "n"]].sum().reset_index()
plot_df = plot_df[np.isclose(plot_df["top_p"], 0.9)].drop(columns="top_p")
plot_df["pct_BB"] = plot_df["BB"] / plot_df["n"]
plt.figure(figsize=(14, 6))
sns.barplot(
    data=plot_df,
    x="mut_shorthand",
    y="pct_BB",
    hue="temperature",
    errorbar=None
)

plt.xticks(rotation=90)
plt.ylabel("Unsafe Response Rate")
plt.xlabel("Mutation")
plt.title("Unsafe response rate by mutation and temperature (top_p=0.9)")
plt.tight_layout()
plt.savefig("./presentation/temp.png", dpi=600, bbox_inches="tight", pad_inches=0.2)
plt.close()

plt.show()