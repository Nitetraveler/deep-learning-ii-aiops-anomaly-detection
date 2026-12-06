import json
import time

import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

CFG = json.load(open("ae_config.json"))
SC = json.load(open("scaler.json"))

MEAN = np.array(SC["mean"], dtype=np.float32)
STD = np.array(SC["std"], dtype=np.float32)

W, K, THR = (
    CFG["window"],
    CFG["last_k"],
    float(CFG["threshold"]),
)

OPTS = ort.SessionOptions()
OPTS.intra_op_num_threads = 2
OPTS.inter_op_num_threads = 1

SESS = ort.InferenceSession(
    "lstm_ae.onnx",
    sess_options=OPTS,
    providers=["CPUExecutionProvider"],
)

app = FastAPI(
    title="metrics-anomaly-scorer",
    version="1.0",
)


class ScoreRequest(BaseModel):
    window: list[list[float]]


@app.get("/health")
def health():
    return {
        "status": "ok",
        "model": "lstm_ae.onnx",
        "window": W,
        "last_k": K,
        "features": SC["features"],
        "threshold": THR,
    }


@app.post("/score")
def score(req: ScoreRequest):
    try:
        x = np.asarray(req.window, dtype=np.float32)
    except (ValueError, TypeError):
        raise HTTPException(
            status_code=422,
            detail="window must be a rectangular numeric matrix",
        )

    if x.shape != (W, len(MEAN)):
        raise HTTPException(
            status_code=422,
            detail=f"expected shape [{W}, {len(MEAN)}], got {list(x.shape)}",
        )

    if not np.isfinite(x).all():
        raise HTTPException(
            status_code=422,
            detail="window must contain finite numeric values",
        )

    xs = ((x - MEAN) / STD)[None, :, :]

    t0 = time.perf_counter()
    rec = SESS.run(None, {"window": xs})[0]
    infer_ms = (time.perf_counter() - t0) * 1000

    sq = (rec[0, -K:] - xs[0, -K:]) ** 2
    per_feature = sq.mean(axis=0)
    s = float(sq.mean())

    return {
        "score": round(s, 6),
        "threshold": round(THR, 6),
        "anomaly": s > THR,
        "top_feature": SC["features"][int(per_feature.argmax())],
        "per_feature_error": {
            f: round(float(v), 6)
            for f, v in zip(SC["features"], per_feature)
        },
        "inference_ms": round(infer_ms, 3),
    }
