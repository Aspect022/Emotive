"""
src/digital_twin/data.py
Loads every source the Cognitive Digital Twin needs and aligns them in time.

Sources
-------
Data/processed/dl_dataset/      X_raw.npy (2908,14,512) + window_meta.csv  (one row per 4-s trial)
Data/processed/preprocessed/    *.npz artifact masks  (used only to recover trial onsets)
results/sync_manifest.csv       EEG <-> platform alignment per activity
Data/Emotive/Csv data/activity_results_rows.csv   per-question answers (correct, difficulty, time)

The dataset builder (run_full_pipeline.phase5_build_dataset) cut each activity into
back-to-back 4-s blocks and dropped blocks with >10% bad samples, but it did not store
when each kept block started. `trial_onsets()` replays that exact loop to recover the
onsets, and checks that it reproduces the stored dataset row-for-row.

`question_table()` expands each activity into its 10 questions with an estimated time
span inside the activity, using the platform's timing rules:
  arithmetic, pattern      answer time only
  memory, attention        a study card (~5.4 s) before every question
  comprehension            two passages, each read before a block of five questions
The spans are rescaled so they add up to the recorded activity duration.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

TASKS = ["arithmetic", "pattern", "memory", "comprehension", "attention"]
TASK_LABELS = {
    "arithmetic": "Mental arithmetic",
    "pattern": "Pattern matching",
    "memory": "Memory retention",
    "comprehension": "Reading comprehension",
    "attention": "Sustained attention",
}
LEVELS = ["easy", "medium", "hard"]
EEG_CH = ["AF3", "F7", "F3", "FC5", "T7", "P7", "O1", "O2",
          "P8", "T8", "FC6", "F4", "F8", "AF4"]
FS = 128.0
TRIAL_SAMPLES = 512


@dataclass
class Paths:
    root: Path = ROOT

    @property
    def dl(self) -> Path: return self.root / "Data" / "processed" / "dl_dataset"
    @property
    def preproc(self) -> Path: return self.root / "Data" / "processed" / "preprocessed"
    @property
    def sync(self) -> Path: return self.root / "results" / "sync_manifest.csv"
    @property
    def activities(self) -> Path:
        return self.root / "Data" / "Emotive" / "Csv data" / "activity_results_rows.csv"
    @property
    def scalogram_dir(self) -> Path: return self.root / "Data" / "processed" / "scalograms"


# ─────────────────────────────────────────────────────────────────────────────
# Trial onsets
# ─────────────────────────────────────────────────────────────────────────────
def trial_onsets(paths: Paths, meta: pd.DataFrame) -> np.ndarray:
    """Seconds from activity start to the start of each stored 4-s trial."""
    sync = pd.read_csv(paths.sync, dtype=str).fillna("")
    index = {f.stem: f for f in paths.preproc.glob("*.npz")}
    onsets, sessions = [], []

    for _, row in sync.iterrows():
        if row.sync_confidence not in ("HIGH", "MODERATE") or not row.matched_eeg_file:
            continue
        src = Path(row.matched_eeg_file).stem
        npz = index.get(src.replace(".", "_"))
        if npz is None:
            npz = next((v for k, v in index.items() if src in k or k in src), None)
        if npz is None:
            continue
        d = np.load(npz)
        bad = d["interpolated_mask"].astype(bool) | d["amplitude_artifact_mask"].astype(bool)
        n = len(d["timestamps"])
        fs = float(d["sampling_rate"][0])
        if fs == 256.0:
            bad, n, fs = bad[::2], len(bad[::2]), 128.0

        rs = max(float(row.eeg_relative_start_s or 0), 0.0)
        re_ = float(row.eeg_relative_end_s or 0)
        if re_ <= rs:
            re_ = rs + float(row.time_taken_s or 0)
        i0, i1 = max(0, int(rs * fs)), min(n - 1, int(re_ * fs))
        if i1 - i0 < TRIAL_SAMPLES:
            continue
        i = i0
        while i + TRIAL_SAMPLES <= i1:
            if bad[i:i + TRIAL_SAMPLES].mean() <= 0.10:
                onsets.append((i - i0) / fs)
                sessions.append(row.session_id)
            i += TRIAL_SAMPLES

    if len(onsets) != len(meta) or not np.array_equal(np.array(sessions), meta.session_id.values):
        raise RuntimeError(
            "Could not reproduce the stored trial order from the sync manifest "
            f"({len(onsets)} replayed vs {len(meta)} stored). Was the dataset rebuilt?")
    return np.asarray(onsets, dtype=np.float64)


# ─────────────────────────────────────────────────────────────────────────────
# Questions
# ─────────────────────────────────────────────────────────────────────────────
def _question_spans(task: str, answers: list[dict], duration: float) -> list[tuple]:
    """Return (study_start, answer_start, end) per question, in seconds from activity start."""
    rt = [max(float(a.get("timeTaken", 0) or 0), 0.5) for a in answers]
    gap = max(duration - sum(rt), 0.0)
    pieces = []          # (kind, question_index or None, length)
    if task in ("memory", "attention"):
        study = gap / len(rt)
        for qi, r in enumerate(rt):
            pieces += [("study", qi, study), ("answer", qi, r)]
    elif task == "comprehension":
        half = len(rt) // 2
        for qi, r in enumerate(rt):
            if qi in (0, half):
                pieces.append(("read", qi, gap / 2))
            pieces.append(("answer", qi, r))
    else:
        pieces = [("answer", qi, r) for qi, r in enumerate(rt)]

    scale = duration / max(sum(p[2] for p in pieces), 1e-6)
    t, spans = 0.0, {qi: [None, None, None] for qi in range(len(rt))}
    for kind, qi, length in pieces:
        length *= scale
        if kind in ("study", "read"):
            spans[qi][0] = t
        else:
            spans[qi][1] = t
            spans[qi][2] = t + length
            if spans[qi][0] is None:
                spans[qi][0] = t
        t += length
    # For comprehension, the reading phase belongs to the whole 5-question block;
    # questions after the first in a block start their "study" at the answer onset.
    return [tuple(spans[qi]) for qi in range(len(rt))]


def question_table(paths: Paths, sessions: set[str]) -> pd.DataFrame:
    act = pd.read_csv(paths.activities)
    act = act[act.id.isin(sessions)].copy()
    act["started_at"] = pd.to_datetime(act.started_at, format="mixed", utc=True)

    rows = []
    for _, a in act.iterrows():
        answers = json.loads(a.answers)
        spans = _question_spans(a.activity_type, answers, float(a.time_taken_seconds))
        for qi, (q, (s0, s1, s2)) in enumerate(zip(answers, spans)):
            selected = q.get("selected")
            rows.append({
                "participant_id": a.participant_id,
                "session_id": a.id,
                "task": a.activity_type,
                "activity_start": a.started_at,
                "q_index": qi,
                "difficulty": q.get("difficulty", "medium"),
                "category": q.get("category", ""),
                "correct": int(selected is not None and selected == q.get("correct")),
                "timed_out": int(bool(q.get("timedOut", False)) or selected is None),
                "rt": float(q.get("timeTaken", 0) or 0),
                "t_study": s0, "t_answer": s1, "t_end": s2,
            })
    qt = pd.DataFrame(rows)
    # chronological order inside each participant's visit
    t0 = qt.groupby("participant_id").activity_start.transform("min")
    qt["visit_time"] = (qt.activity_start - t0).dt.total_seconds() + qt.t_answer
    qt = qt.sort_values(["participant_id", "visit_time"]).reset_index(drop=True)
    qt["order"] = qt.groupby("participant_id").cumcount()
    qt["n_in_visit"] = qt.groupby("participant_id").order.transform("size")
    return qt


# ─────────────────────────────────────────────────────────────────────────────
# Everything together
# ─────────────────────────────────────────────────────────────────────────────
@dataclass
class TwinData:
    X: np.ndarray               # (n_trials, 14, 512) z-scored EEG trials
    trials: pd.DataFrame        # one row per trial (aligned with X)
    questions: pd.DataFrame     # one row per answered question
    participants: list[str]     # stable order
    codes: dict[str, str]       # participant_id -> "P01".. (anonymised display code)


def load_twin_data(root: Path | None = None) -> TwinData:
    paths = Paths(root or ROOT)
    meta = pd.read_csv(paths.dl / "window_meta.csv")
    X = np.load(paths.dl / "X_raw.npy", mmap_mode="r")

    trials = meta[["session_id", "participant_id", "activity_type", "task_label", "score"]].copy()
    trials = trials.rename(columns={"activity_type": "task"})
    trials["trial_id"] = np.arange(len(trials))
    trials["onset"] = trial_onsets(paths, meta)

    questions = question_table(paths, set(trials.session_id))

    # Visit clock for trials, and the question each trial falls in (by trial midpoint)
    starts = questions.groupby("session_id").agg(
        activity_start=("activity_start", "first"))
    t0 = questions.groupby("participant_id").activity_start.min()
    trials = trials.join(starts, on="session_id")
    trials["visit_time"] = ((trials.activity_start - trials.participant_id.map(t0))
                            .dt.total_seconds() + trials.onset)
    trials["q_index"] = -1
    trials["phase"] = "answer"
    for sid, qs in questions.groupby("session_id"):
        sel = trials.session_id == sid
        mid = trials.loc[sel, "onset"].values + 2.0
        qi = np.full(len(mid), -1)
        phase = np.array(["answer"] * len(mid), dtype=object)
        for _, q in qs.iterrows():
            in_answer = (mid >= q.t_answer) & (mid < q.t_end)
            in_study = (mid >= q.t_study) & (mid < q.t_answer)
            qi[in_answer | in_study] = q.q_index
            phase[in_study] = "read" if q.task == "comprehension" else "study"
        trials.loc[sel, "q_index"] = qi
        trials.loc[sel, "phase"] = phase
    trials = trials.drop(columns=["activity_start"])

    participants = sorted(trials.participant_id.unique(),
                          key=lambda p: questions.loc[questions.participant_id == p,
                                                      "activity_start"].min())
    codes = {p: f"P{i + 1:02d}" for i, p in enumerate(participants)}
    return TwinData(X=X, trials=trials, questions=questions,
                    participants=participants, codes=codes)
