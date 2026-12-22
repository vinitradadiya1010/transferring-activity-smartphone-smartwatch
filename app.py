"""Backend: run with  uvicorn app:app --reload"""
import csv
import io
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import torch
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from torch import nn

HERE = Path(__file__).parent
RESULTS = HERE / "results"          # unzip har_results.zip here
LETTERS = "ABCDEFGHIJKLMOPQRS"
NAMES = ["Walking", "Jogging", "Stairs", "Sitting", "Standing", "Typing",
         "Brushing teeth", "Eating soup", "Eating chips", "Eating pasta",
         "Drinking", "Eating sandwich", "Kicking", "Catch", "Dribbling",
         "Writing", "Clapping", "Folding clothes"]
MODELS = {  # name: (weights file, normalisation statistics)
    "watch_scratch": ("watch_scratch.pt", "watch_accel"),
    "transfer_finetune": ("transfer_finetune.pt", "watch_accel"),
    "coral_adapted": ("coral_adapted.pt", "watch_accel"),
    "phone_cnn": ("cnn_phone_accel_v2.pt", "phone_accel"),
}


def block(c_in, c_out):
    return nn.Sequential(nn.Conv1d(c_in, c_out, 7, padding=3),
                         nn.BatchNorm1d(c_out), nn.ReLU(), nn.MaxPool1d(2))


def load_model(file):
    m = nn.Sequential(block(3, 32), block(32, 64), block(64, 128),
                      nn.AdaptiveAvgPool1d(1), nn.Flatten(),
                      nn.Dropout(0.5), nn.Linear(128, 18))
    m.load_state_dict(torch.load(RESULTS / file, map_location="cpu"))
    return m.eval()


app = FastAPI()


@app.get("/")
def home():
    return FileResponse(HERE / "index.html")


@app.get("/api/results")
def results():
    path = RESULTS / "final_comparison.csv"
    if not path.exists():
        raise HTTPException(404, "Unzip har_results.zip into the results folder.")
    with open(path) as f:
        return list(csv.reader(f))


@app.post("/api/predict")
async def predict(file: UploadFile = File(...), model: str = Form(...),
                  activity: str = Form(""), seconds: Optional[int] = Form(None)):
    if model not in MODELS:
        raise HTTPException(400, "Unknown model.")
    if activity and activity not in list(LETTERS):
        raise HTTPException(400, "Unknown activity.")
    if seconds is not None and seconds < 10:
        raise HTTPException(400, "Seconds must be at least 10.")
    if "gyro" in (file.filename or "").lower():
        raise HTTPException(400, "These models need accelerometer files, not gyroscope.")
    weights, source = MODELS[model]
    try:
        text = (await file.read()).decode().replace(";", "")
        df = pd.read_csv(io.StringIO(text), header=None, on_bad_lines="skip",
                         names=["subject", "activity", "time", "x", "y", "z"])
        for col in ["time", "x", "y", "z"]:
            df[col] = pd.to_numeric(df[col], errors="coerce")
        df = df.dropna().drop_duplicates()
    except (UnicodeDecodeError, ValueError):
        raise HTTPException(400, "Could not read this file. Upload a raw WISDM .txt file.")

    if activity:
        df = df[df["activity"] == activity]
        if df.empty:
            raise HTTPException(400, "This file has no readings for that activity.")

    windows, truth = [], []
    for activity, part in df.groupby("activity", sort=True):
        values = part.sort_values("time")[["x", "y", "z"]].to_numpy("float32")
        for start in range(0, len(values) - 199, 200):
            windows.append(values[start:start + 200].T)
            truth.append(str(activity))
    if not windows:
        raise HTTPException(400, "The file needs at least 200 readings (10 seconds).")
    if seconds is not None:  # one window is 10 seconds
        windows, truth = windows[:seconds // 10], truth[:seconds // 10]

    stats = np.load(RESULTS / "wisdm_raw" / "normalisation_stats.npz")
    x = (np.stack(windows) - stats[f"{source}_mean"]) / stats[f"{source}_std"]
    with torch.no_grad():
        probs = load_model(weights)(torch.tensor(x, dtype=torch.float32)).softmax(1)
    conf, pred = probs.max(1)

    rows = [{"predicted": NAMES[p], "confidence": c,
             "actual": NAMES[LETTERS.index(t)] if t in LETTERS else None}
            for p, c, t in zip(pred.tolist(), conf.tolist(), truth)]
    known = [r for r in rows if r["actual"]]
    accuracy = (sum(r["actual"] == r["predicted"] for r in known) / len(known)
                if known else None)
    return {"windows": rows, "accuracy": accuracy}


RESULTS.mkdir(exist_ok=True)
app.mount("/results", StaticFiles(directory=RESULTS), name="results")
