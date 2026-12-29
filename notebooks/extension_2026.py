"""Historical forecasts with three December origins and a later NOAA outcome vintage."""
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

from origin_checks import airline

DATA = Path(__file__).resolve().parents[1] / "data"
SOURCE = "8e8d277356c7f1e9204e127f52123a77d0bc9db222a994f4adcf4bf3788ef415"
EXTENSION = "1546f76eff4a7df7b0e5ea912015a30185f764af047af088ca40371100842938"


def load(series, extension):
    for file, ref in ((series, SOURCE), (extension, EXTENSION)):
        if hashlib.sha256(file.read_bytes()).hexdigest() != ref:
            raise ValueError("Expected the original data vintage: " + file.name)
    frame = pd.read_csv(series, comment="#").query("year >= 1976")
    if not np.array_equal((frame.year-1976)*12+frame.month, np.arange(1, 607)):
        raise ValueError("Incorrect training calendar")
    updated = pd.read_csv(extension)
    if updated.month.tolist() != [f"2026-{m:02}" for m in range(1, 12)]:
        raise ValueError("Incorrect evaluation calendar")
    return frame.average.to_numpy(), updated.average_ppm.to_numpy()


def score(label, actual, pred, se):
    err = actual-pred
    print(label, "months", len(err), "RMSE", round(np.sqrt(np.mean(err**2)), 6),
          "signed error", round(err.mean(), 6), "negative", int((err < 0).sum()),
          "inside 80/95", *(int((np.abs(err) <= norm.ppf(q)*se).sum()) for q in (.9, .975)))


def matched_origins(history, actual):
    """Forecast January through November from each preceding December."""
    rows = []
    for year, end in ((2023, 576), (2024, 588), (2025, 600)):
        train = history[:end]
        observed = history[end:end+11] if year < 2025 else actual
        if len(train) != end or len(observed) != 11:
            raise ValueError("Incomplete origin or target")
        pred, se = airline(train)
        err = observed - pred[:11]
        radius = norm.ppf(.90) * se[:11]
        if (not np.isfinite(err).all() or not np.isfinite(radius).all() or
                (radius <= 0).any()):
            raise ValueError("Check matched forecast or interval")
        rows.append((year, err.mean(), np.sqrt(np.mean(err**2)),
                     int((err < 0).sum()), int((np.abs(err) <= radius).sum())))
    print("December origin | mean error | RMSE | overpredicted | inside 80%")
    for year, bias, rmse, over, covered in rows:
        print(f"{year} {bias:+.6f} {rmse:.6f} {over}/11 {covered}/11")
    return rows


def run(data=DATA):
    history, actual = load(data/"raw/co2_mm_mlo.csv", data/"mlo_2026_12_16.csv")
    first, se1 = airline(history[:576])
    forecast, se2 = airline(history[:600])
    score("2024-25 holdout", history[576:600], first, se1)
    score("Jan-Jun, July file", history[600:], forecast[:6], se2[:6])
    score("Jan-Jun, December file", actual[:6], forecast[:6], se2[:6])
    score("Jul-Nov, December file", actual[6:], forecast[6:11], se2[6:11])
    score("Jan-Nov, December file", actual, forecast[:11], se2[:11])
    print("Months with revisions:", 1+np.flatnonzero(history[600:] != actual[:6]))
    for i, y in enumerate(actual):
        print(f"2026-{i+1:02} observed {y:.2f} predicted {forecast[i]:.4f} error {y-forecast[i]:+.4f}")
    matched_origins(history, actual)
    return history[576:600]-first, actual-forecast[:11]


if __name__ == "__main__":
    run()
