"""Visit-level astrometry and transit templates shared by the experiment notebooks."""
import numpy as np
import pandas as pd
from scipy.optimize import brentq

MJ_PER_MSUN = 1047.35


def read_table(path, columns):
    table = pd.read_csv(path)
    missing = set(columns) - set(table)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")
    if table.empty or table[list(columns)].isna().any().any():
        raise ValueError("Expected nonempty, complete input rows")
    for name in columns:
        if name.endswith("_err") and (table[name] <= 0).any():
            raise ValueError(f"{name} must be positive")
    return table


def visits(path, rng, n=90):
    cols = ["day", "psi_rad", "parallax_factor", "al_mas", "al_err"]
    if path is not None:
        return read_table(path, cols).sort_values("day").reset_index(drop=True)
    day = np.sort(rng.uniform(0, 1950, n))
    psi = rng.uniform(0, 2*np.pi, n)
    annual = 2*np.pi*day/365.25
    factor = np.cos(annual)*np.sin(psi) + 0.4*np.sin(annual)*np.cos(psi)
    err = rng.uniform(0.07, 0.13, n)
    frame = pd.DataFrame(dict(day=day, psi_rad=psi, parallax_factor=factor, al_err=err))
    frame["al_mas"] = baseline(frame) @ [2, -3, 12, 8, 20] + rng.normal(0, err)
    return frame


def baseline(v):
    s, c = np.sin(v.psi_rad), np.cos(v.psi_rad)
    yrs = (v.day-v.day.mean())/365.25
    return np.column_stack([s, c, yrs*s, yrs*c, v.parallax_factor])


def orbit(v, period, peri_day, ecc=0):
    mean = 2*np.pi*(v.day.to_numpy()-peri_day)/period
    E = mean.copy()
    for _ in range(16):
        step = (E-ecc*np.sin(E)-mean)/(1-ecc*np.cos(E))
        E -= step
        if np.max(np.abs(step)) < 1e-12:
            break
    x, y = np.cos(E)-ecc, np.sqrt(1-ecc**2)*np.sin(E)
    s, c = np.sin(v.psi_rad), np.cos(v.psi_rad)
    return np.column_stack([x*s, x*c, y*s, y*c])


def fit(X, y, err):
    y, err = np.asarray(y), np.asarray(err)
    wX = X / err[:, None]
    beta, _, rank, _ = np.linalg.lstsq(wX, np.asarray(y)/err, rcond=None)
    if rank < X.shape[1]:
        raise ValueError("Insufficient independent observations for this model")
    chi = np.sum(((y-X@beta)/err)**2)
    return beta, chi


def angular_size(mj, period, star, parallax):
    mass = mj/MJ_PER_MSUN
    axis = ((star+mass)*(period/365.25)**2)**(1/3)
    return parallax*axis*mass/(star+mass)


def mass_from_axis(alpha, period, star, parallax):
    return brentq(lambda m: angular_size(m, period, star, parallax)-alpha, 0, 1e5)


def transit_shape(day, period, epoch, duration):
    """Unit-depth trapezoid with ingress and egress each lasting 15% of duration."""
    offset = (np.asarray(day)-epoch+period/2)%period-period/2
    return np.clip((duration/2-np.abs(offset))/(0.15*duration), 0, 1)
