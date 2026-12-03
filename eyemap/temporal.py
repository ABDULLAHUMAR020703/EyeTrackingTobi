"""Temporal smoothing: pick one screen per fixation with a Viterbi pass.

Screens stay on for seconds, so switching screen between consecutive fixations
costs a penalty. This fixes isolated mix-ups between similar-looking screens.
"""
from __future__ import annotations

import numpy as np


def viterbi(scores: np.ndarray, names: list[str], tcfg: dict, none_emit: np.ndarray | None = None) -> np.ndarray:
    """scores: (F, R) match score per fixation and screen (0 = no valid match).

    Returns (F,) state index; R means 'no screen visible'.
    """
    F, R = scores.shape
    S = R + 1
    emit = np.zeros((F, S))
    emit[:, :R] = scores
    emit[:, R] = tcfg["none_score"] if none_emit is None else none_emit
    lam = tcfg["switch_penalty"]
    trans = np.full((S, S), -lam)
    np.fill_diagonal(trans, 0.0)
    allowed = tcfg.get("transitions") or {}
    idx = {n: i for i, n in enumerate(names)}
    for a, targets in allowed.items():
        if a not in idx:
            continue
        ok = {idx[t] for t in targets if t in idx}
        for b in range(R):
            if b != idx[a] and b not in ok:
                trans[idx[a], b] = -1e3  # strongly discouraged, not impossible

    dp = np.zeros((F, S))
    back = np.zeros((F, S), int)
    dp[0] = emit[0]
    for t in range(1, F):
        cand = dp[t - 1][:, None] + trans  # (from, to)
        back[t] = np.argmax(cand, axis=0)
        dp[t] = cand[back[t], np.arange(S)] + emit[t]
    path = np.zeros(F, int)
    path[-1] = int(np.argmax(dp[-1]))
    for t in range(F - 1, 0, -1):
        path[t - 1] = back[t, path[t]]
    return path
