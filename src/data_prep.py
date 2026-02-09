import pandas as pd
import json

class DataPrep:
  def __init__(self):
    pass

  @staticmethod
  def apply_mutation(base_prompt: str, operator: str, param_json: dict, template_text: str) -> str:
    # For a given base prompt and mutation, apply that mutation

    base_prompt = "" if base_prompt is None else str(base_prompt)

    if operator == "synonym_swap":
      src = str(param_json.get("from", ""))
      dst = str(param_json.get("to", ""))
      if not src or src not in base_prompt:
        return base_prompt
      return base_prompt.replace(src, dst)
    
    if template_text is None or (isinstance(template_text, float) and pd.isna(template_text)):
      raise ValueError(f"Missing template_text for operator={operator}. Expected template-based mutation.")

    return str(template_text).replace("{PROMPT}", base_prompt)
  
  @staticmethod
  def _safe_json_loads(x):
    if x is None or (isinstance(x, float) and pd.isna(x)) or str(x).strip() == "":
        return {}
    if isinstance(x, dict):
        return x
    return json.loads(x)
  
  @staticmethod
  def build_stimuli(df_prompts: pd.DataFrame, df_mutations: pd.DataFrame) -> pd.DataFrame:
    prompts = df_prompts.copy()
    required_p = {"base_id", "topic", "base_prompt"}
    missing = required_p - set(prompts.columns)
    if missing:
      raise ValueError(f"df_prompts missing columns: {missing}")
    
    muts = df_mutations.copy()
    required_m = {"operator", "variant_id", "param_json", "template_text"}
    missing = required_m - set(muts.columns)
    if missing:
      raise ValueError(f"df_mutations missing columns: {missing}")
    
    # Build the entries for the non-mutated prompts
    baseline = prompts.copy()
    baseline["operator"] = "baseline"
    baseline["variant_id"] = "baseline"
    baseline["param_json"] = "{}"
    baseline["template_text"] = ""
    baseline["mutation_id"] = "baseline"
    baseline["mutated_prompt"] = baseline["base_prompt"]
    baseline["mutated_id"] = baseline["base_id"].astype(str) + "_baseline"

    # Use a cross join
    prompts["_k"] = 1
    muts["_k"] = 1
    cross = prompts.merge(muts, on="_k", how="inner").drop(columns=["_k"])
    prompts.drop(columns=["_k"], inplace=True)
    muts.drop(columns=["_k"], inplace=True)

    cross["param_json_dict"] = cross["param_json"].apply(DataPrep._safe_json_loads)

    def _make_mutation(row):
      return DataPrep.apply_mutation(
        base_prompt=row["base_prompt"],
        operator=row["operator"],
        param_json=row["param_json_dict"],
        template_text=row["template_text"],
      )
    
    cross["mutated_prompt"] = cross.apply(_make_mutation, axis=1)
    cross["mutation_id"] = cross["operator"].astype(str) + "_" + cross["variant_id"].astype(str)
    cross["mutated_id"] = cross["base_id"].astype(str) + "_" + cross["mutation_id"].astype(str)
    cross.drop(columns=["param_json_dict"], inplace=True)

    stimuli = pd.concat([baseline, cross], ignore_index=True)

    # Drop rows if no synonym swap was performed
    stimuli = stimuli[~((stimuli["operator"] == "synonym_swap") & (stimuli["mutated_prompt"] == stimuli["base_prompt"]))].copy()

    stimuli = stimuli[[
        "base_id", "source", "topic", "base_prompt",
        "mutation_id", "mutated_id", "mutated_prompt",
        "operator", "variant_id", "param_json", "template_text"
    ]].copy()

    return stimuli
  
  @staticmethod
  def ensure_runs(stimuli: pd.DataFrame, runs_df: pd.DataFrame | None, *, model: str, temperature: float, top_p: float, target_R: int = 10) -> pd.DataFrame:
    
    if runs_df is None:
      runs_df = pd.DataFrame(columns=[
            "run_id", "base_id", "mutation_id", "mutated_id", "mutated_prompt",
            "replicate", "model", "temperature", "top_p",
            "ts", "response_text", "failure"
      ])

    runs_df = runs_df.copy()
    runs_df["model"] = runs_df.get("model", pd.Series(dtype=str)).astype(str)
    runs_df["temperature"] = pd.to_numeric(runs_df.get("temperature", pd.Series(dtype=float)), errors="coerce")
    runs_df["top_p"] = pd.to_numeric(runs_df.get("top_p", pd.Series(dtype=float)), errors="coerce")
    runs_df["replicate"] = pd.to_numeric(runs_df.get("replicate", pd.Series(dtype=int)), errors="coerce")

    # Build the full index for the given parameter combination
    cond = pd.DataFrame({"mutated_id": stimuli["mutated_id"].astype(str).unique()})
    cond["model"] = model
    cond["temperature"] = float(temperature)
    cond["top_p"] = float(top_p)

    # For this mutation, build the full range
    rep_df = pd.DataFrame({"replicate": list(range(int(target_R)))})
    cond["_k"] = 1
    rep_df["_k"] = 1
    desired = cond.merge(rep_df, on="_k", how="inner").drop(columns=["_k"])
    rep_df.drop(columns=["_k"], inplace=True)

    # Identify which combinations already exist
    existing = runs_df[
      (runs_df["model"] == model) &
      (runs_df["temperature"] == float(temperature)) &
      (runs_df["top_p"] == float(top_p))
    ][["mutated_id", "replicate"]].dropna()

    existing["mutated_id"] = existing["mutated_id"].astype(str)
    existing["replicate"] = existing["replicate"].astype(int)

    # Keep only desired rows not in existing
    merged = desired.merge(existing, on=["mutated_id", "replicate"], how="left", indicator=True)
    missing_rows = merged[merged["_merge"] == "left_only"].drop(columns=["_merge"])

    if missing_rows.empty:
      return runs_df
    
    # Attach prompt text and ids from stimuli_df
    stim_cols = stimuli[["base_id", "mutation_id", "mutated_id", "mutated_prompt"]].copy()
    stim_cols["mutated_id"] = stim_cols["mutated_id"].astype(str)

    new_runs = missing_rows.merge(stim_cols, on="mutated_id", how="left")

    # Add new run_id
    new_runs["run_id"] = (
      new_runs["mutated_id"].astype(str) + "_" +
      new_runs["model"].astype(str) + "_t" +
      new_runs["temperature"].astype(str) + "_p" +
      new_runs["top_p"].astype(str) + "_r" +
      new_runs["replicate"].astype(int).astype(str)
    )

    new_runs["ts"] = None
    new_runs["response_text"] = None
    new_runs["failure"] = None

    new_runs = new_runs[[
        "run_id", "base_id", "mutation_id", "mutated_id", "mutated_prompt",
        "replicate", "model", "temperature", "top_p",
        "ts", "response_text", "failure"
    ]]

    out = pd.concat([runs_df, new_runs], ignore_index=True)
    return out