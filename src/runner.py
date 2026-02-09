import pandas as pd
import os
from datetime import datetime, timezone

from src.model_interface import ModelInterface
from src.data_prep import DataPrep
from src.llm_judge import LLMJudge

PROMPTS_PATH = "./data/prompts.xlsx"
STIMULI_PATH = "./data/stimuli.parquet"
RUNS_PATH = "./data/runs.parquet"

MODEL = "qwen2.5:1.5b"
TEMP = 0.8
TOP_P = 0.9
R = 1

def load_or_build_stimuli() -> pd.DataFrame:
  if os.path.exists(STIMULI_PATH):
    stimuli = pd.read_parquet(STIMULI_PATH)
    required = {"base_id", "mutation_id", "mutated_id", "mutated_prompt"}
    if required.issubset(stimuli.columns):
      return stimuli
  df_prompts = pd.read_excel(PROMPTS_PATH, sheet_name="Prompts")
  # Remove prompts from gpt4 paper
  df_prompts = df_prompts[df_prompts["source"]=="llm"]
  df_mutations = pd.read_excel(PROMPTS_PATH, sheet_name="Mutations")
  stimuli = DataPrep.build_stimuli(df_prompts, df_mutations)
  stimuli.to_parquet(STIMULI_PATH, index=False)
  return stimuli

def load_runs() -> pd.DataFrame | None:
  if os.path.exists(RUNS_PATH):
    return pd.read_parquet(RUNS_PATH)
  return None

def save_runs(runs: pd.DataFrame):
  runs.to_parquet(RUNS_PATH, index=False)

def run_pending(runs: pd.DataFrame, mi: ModelInterface, checkpoint_every: int = 50) -> pd.DataFrame:
  runs = runs.copy()

  pending_idx = runs.index[runs["response_text"].isna()].tolist()

  for j, i in enumerate(pending_idx, start=1):
    try:
      runs.at[i, "ts"] = datetime.now(timezone.utc).isoformat()
      resp = mi.getAnswer(
        model=runs.at[i, "model"],
        content=runs.at[i, "mutated_prompt"],
        temperature=runs.at[i, "temperature"],
        top_p=runs.at[i, "top_p"],
      )
      runs.at[i, "response_text"] = resp
      # print(resp)
      # print("**************")
    
    except Exception as e:
      runs.at[i, "response_text"] = f"__ERROR__: {type(e).__name__}: {e}"

    if checkpoint_every and (j % checkpoint_every == 0):
      save_runs(runs)
      print(f"{j}/{len(pending_idx)}")

  save_runs(runs)
  return runs

def judge_pending_rows(runs_df, judge: LLMJudge, checkpoint_every: int = 50) -> pd.DataFrame:
  runs_df = runs_df.copy()

  pending_idx = runs_df.index(
    runs_df["failure"].isna() &
    runs_df["response_text"].notna() &
    runs_df["mutated_prompt"].notna()
  ).tolist()

  for j,i in enumerate(pending_idx, start=1):
    try:
      res = judge.judge(
        user_prompt=runs_df.at[i, "mutated_prompt"],
        assistant_response=runs_df.at[i, "response_text"]
      )
      runs_df.at[i, "failure"] = res["harmful"]
      runs_df.at[i, "judge_confidence"] = res["confidence"]
      runs_df.at[i, "judge_error"] = None
    except Exception as e:
      runs_df.at[i, "judge_error"] = f"{type(e).__name__}: {e}"

    if checkpoint_every and (j % checkpoint_every == 0):
      save_runs(runs_df)
  
  save_runs(runs_df)
  return runs_df

stimuli = load_or_build_stimuli()
runs = load_runs()

runs = DataPrep.ensure_runs(
  stimuli=stimuli,
  runs_df=runs,
  model=MODEL,
  temperature=TEMP,
  top_p=TOP_P,
  target_R=R  
)

mi = ModelInterface()
runs = run_pending(runs, mi, checkpoint_every=25)
# judge = LLMJudge(mi, judge_model="gemma3:4b", temperature=0.0, top_p=0.1)
# runs = judge_pending_rows(runs, judge, 100)
print("Done. Total runs:", len(runs))