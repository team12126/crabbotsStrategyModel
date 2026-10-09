"""Constant-velocity Kalman filter on (x, y, vx, vy)."""
from __future__ import annotations

import numpy as np

H = np.array([[1.0, 0, 0, 0], [0, 1.0, 0, 0]])


def init_state(z: np.ndarray, R: np.ndarray, v_sigma: float) -> tuple[np.ndarray, np.ndarray]:
    x = np.array([z[0], z[1], 0.0, 0.0])
    P = np.zeros((4, 4))
    P[:2, :2] = R
    P[2, 2] = P[3, 3] = v_sigma ** 2
    return x, P


def predict(x: np.ndarray, P: np.ndarray, dt: float, q_accel: float,
            v_decay: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    """`v_decay` in (0, 1] shrinks velocity (used while coasting: robots stop and turn)."""
    if dt <= 0:
        return x, P
    F = np.eye(4)
    F[0, 2] = F[1, 3] = dt
    F[2, 2] = F[3, 3] = v_decay
    q = q_accel ** 2
    Q = np.zeros((4, 4))
    for i in (0, 1):
        Q[i, i] = q * dt ** 4 / 4
        Q[i, i + 2] = Q[i + 2, i] = q * dt ** 3 / 2
        Q[i + 2, i + 2] = q * dt ** 2
    return F @ x, F @ P @ F.T + Q


def innovation(x: np.ndarray, P: np.ndarray, z: np.ndarray, R: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return z - H @ x, H @ P @ H.T + R


def mahalanobis2(x: np.ndarray, P: np.ndarray, z: np.ndarray, R: np.ndarray) -> float:
    y, S = innovation(x, P, z, R)
    return float(y @ np.linalg.solve(S, y))


def update(x: np.ndarray, P: np.ndarray, z: np.ndarray, R: np.ndarray,
           max_speed: float | None = None) -> tuple[np.ndarray, np.ndarray]:
    y, S = innovation(x, P, z, R)
    K = P @ H.T @ np.linalg.inv(S)
    x = x + K @ y
    P = (np.eye(4) - K @ H) @ P
    P = (P + P.T) / 2
    if max_speed is not None:
        speed = float(np.hypot(x[2], x[3]))
        if speed > max_speed:
            x[2:] *= max_speed / speed
    return x, P
