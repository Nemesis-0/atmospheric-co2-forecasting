"""Post-selection diagnostics for the 23 original origins and the locked holdout."""
import argparse
import hashlib
from pathlib import Path
import sys
import warnings

import numpy as np
import pandas as pd
import scipy
from scipy.linalg import cholesky_banded, cho_solve_banded, toeplitz
from scipy.optimize import minimize
from scipy.stats import norm


def airline(y, h=24):
    """Independent Gaussian likelihood on (1-B)(1-B^12)y, without drift."""
    if not isinstance(h, (int, np.integer)) or h <= 0:
        raise ValueError("Expected a positive integer horizon")
    z = np.diff(y[12:]-y[:-12])
    n = len(z)
    def likelihood(params, components=False):
        a, b = params
        g = np.zeros(14)
        g[0] = (1+a*a)*(1+b*b)
        g[1] = a*(1+b*b)
        g[11] = g[13] = a*b
        g[12] = b*(1+a*a)
        factor = cholesky_banded(np.broadcast_to(g[:,None], (14,n)), lower=True)
        weights = cho_solve_banded((factor,True), z)
        variance = (weights @ z)/n
        if components:
            return g, factor, weights, variance
        return n*np.log(variance)+2*np.log(factor[0]).sum()
    fit = minimize(likelihood, [-.3,-.7], method="L-BFGS-B",
                   bounds=[(-.99999,.99999)]*2, options={"ftol":1e-13})
    if not fit.success:
        raise RuntimeError(fit.message)
    g, factor, weights, variance = likelihood(fit.x, True)
    g = np.pad(g, (0,n+h))
    cov = g[np.arange(n,n+h)[:,None]-np.arange(n)[None,:]]
    future = cov @ weights
    errors = variance*(toeplitz(g[:h])-cov @ cho_solve_banded((factor,True),cov.T))
    undo = np.tril(np.ones((h,h)))
    for j in range(12, h):
        undo[j] += undo[j - 12]
    level = list(y[-13:])
    for v in future:
        level.append(v+level[-1]+level[-12]-level[-13])
    return np.array(level[-h:]), np.sqrt(np.diag(undo @ errors @ undo.T))


def additive_profile(y):
    """Additive ETS with least-squares initial states at fixed smoothing parameters.

    The regressors are an initial level and slope and 12 seasonal indicators
    with one seasonal indicator dropped for identifiability. Innovations follow
    the same linear filter for the observations and each column of this design.
    """
    from scipy.signal import lfilter
    t = np.arange(1,len(y)+1)
    design = np.column_stack([np.ones(len(y)),t,np.eye(12)[(t-1)%12,:11]])
    both = np.column_stack([y-y[0],design])
    numerator = np.zeros(15)
    numerator[:3] = [1,-2,1]
    numerator[12:] = [-1,2,-1]
    def objective(p,details=False):
        a,b,g = p[0], p[0]*p[1], (1-p[0])*p[2]
        denom = numerator.copy()
        denom[1:3] += [a+b,-a]
        denom[13:15] -= [a+b,-a]
        denom[12:] += g*np.array([1,-2,1])
        z = lfilter(numerator,denom,both,axis=0)
        init = np.linalg.lstsq(z[:,1:],z[:,0],rcond=None)[0]
        err = z[:,0]-z[:,1:]@init
        if details:
            return a,b,g,init,err
        # The normal equations eliminate the initial-state derivative.
        # Differentiate the denominator polynomial through the filter.
        da = np.zeros(15)
        da[[1,2,13,14]] = [1,-1,-1,1]
        db = np.zeros(15)
        db[[1,13]] = [1,-1]
        dg = np.zeros(15)
        dg[12:] = [1,-2,1]
        poly = [da+p[1]*db-p[2]*dg,a*db,(1-a)*dg]
        grad = [-2*(err @ lfilter(dx,denom,err))/(err @ err) for dx in poly]
        return np.log(np.mean(err**2)), np.array(grad)
    trials = [minimize(objective,x,jac=True,method="L-BFGS-B",bounds=[(.0001,.9999)]*3,
                       options={"ftol":1e-11,"maxiter":1000,"maxls":40})
              for x in [(.6,.0001,.0001),(.6,.005,.0001),(.65,.015,.001),(.9,.5,.8)]]
    success = [v for v in trials if v.success and np.isfinite(v.fun)]
    if not success:
        raise RuntimeError("No converged additive fit")
    best = min(success,key=lambda v:v.fun)
    if min(v.fun for v in trials) < best.fun-1e-7:
        raise RuntimeError("A nonconverged solution beats the converged fits")
    a,b,g,init,err = objective(best.x,True)
    level,trend = init[:2]
    level += y[0]
    season = np.r_[init[2:],0.]
    for i,obs in enumerate(y):
        e = obs-(level+trend+season[i%12])
        if abs(e-err[i])>2e-5:
            raise ValueError("Innovation recursion mismatch")
        level += trend+a*e
        trend += b*e
        season[i%12] += g*e
    h = np.arange(1,25)
    return level+trend*h+season[(len(y)+h-1)%12],len(success),best.fun



def ets_check(y, actual, year):
    """Compare initialization paths at fixed model form. Selection uses training only."""
    from statsmodels.tsa.exponential_smoothing.ets import ETSModel
    series = pd.Series(y, index=pd.date_range("1976-01-01",periods=len(y),freq="MS"))
    candidates = []
    default = None
    for i, start in enumerate([None, (.2,.02,.05), (.6,.1,.2), (.9,.15,.02)]):
        model = ETSModel(series, error="add", trend="add", damped_trend=False,
                         seasonal="add", seasonal_periods=12, initialization_method="estimated")
        opts = {}
        if start:
            params = np.array(model.start_params,copy=True)
            params[:3] = start
            opts["start_params"] = params
        with warnings.catch_warnings(record=True) as issues:
            warnings.simplefilter("always")
            fit = model.fit(maxiter=1000,disp=False,**opts)
        ok = bool(fit.mle_retvals.get("converged",False))
        pred = np.asarray(fit.forecast(24))
        if i==0:
            default = pred
        if ok and np.isfinite(fit.llf) and np.isfinite(pred).all():
            candidates.append((fit.llf,i,pred))
        print("ETS", year, start, "llf", fit.llf, "converged",ok,
              "warnings", [str(w.message) for w in issues])
    if not candidates:
        raise RuntimeError("No converged ETS fit at origin %d" % year)
    _, idx, best = max(candidates,key=lambda x:x[0])
    print("Training likelihood choice",year,idx)
    return {"ETS_default":actual-default, "ETS_multiple":actual-best}


def compare_origins(cv):
    """Pair the two refits at each December origin, excluding the holdout."""
    if (len(cv) != 23 * 24 or cv.duplicated(["origin", "h"]).any()
            or set(cv.origin) != set(range(1999, 2022))
            or set(cv.h) != set(range(1, 25))):
        raise ValueError("Expected 23 complete origins with 24 monthly errors each")
    err = cv[["SARIMA", "ETS_profile"]]
    if not np.isfinite(err.to_numpy()).all():
        raise ValueError("Missing validation errors")
    sq = err ** 2
    rmse = np.sqrt(sq.groupby(cv.origin).mean())
    gap = rmse["SARIMA"] - rmse["ETS_profile"]
    wins = {"SARIMA": (gap < 0).sum(), "ETS_profile": (gap > 0).sum()}
    bands = np.sqrt(sq.groupby(1 + 6 * ((cv.h - 1) // 6)).mean())
    bands.index = [f"{h}-{h+5}" for h in bands.index]
    stats = pd.DataFrame({"MAE": err.abs().mean(), "pooled RMSE": np.sqrt(sq.mean()),
                          "mean RMSE": rmse.mean(), "median RMSE": rmse.median(),
                          "paired wins": wins})
    print("Paired comparison in ppm, 23 origins")
    print(stats.round(6).to_string())
    print("RMSE in ppm by forecast month")
    print(bands.round(6).to_string())
    return stats, bands


def run(path, ets=False):
    if hashlib.sha256(path.read_bytes()).hexdigest() != (
            "8e8d277356c7f1e9204e127f52123a77d0bc9db222a994f4adcf4bf3788ef415"):
        raise ValueError("Use the archived monthly series")
    data = pd.read_csv(path,comment="#").query("1976 <= year <= 2025")
    y = data.average.to_numpy()
    if len(y)!=600 or not (y>250).all() or not np.array_equal(
            12*(data.year-1976)+data.month, np.arange(1,601)):
        raise ValueError("Monthly index or levels invalid")
    print("Python, NumPy, SciPy, pandas",sys.version.split()[0],np.__version__,
          scipy.__version__,pd.__version__)
    if ets:
        import statsmodels
        print("statsmodels",statsmodels.__version__)
    folds = []
    for year in [*range(1999,2022),2023]:
        end = 12*(year-1975)
        train, actual = y[:end], y[end:end+24]
        forecast, se = airline(train)
        e = actual-forecast
        subset = {"origin":year, "h":np.arange(1,25), "month":np.tile(np.arange(1,13),2),
                  "bias":e, "SARIMA":e, "cover80":abs(e)<=norm.ppf(.9)*se,
                  "cover95":abs(e)<=norm.ppf(.975)*se}
        for k in (1,5,10):
            growth = (train[-12:].mean()-train[-12*(k+1):-12*k].mean())/k
            subset["growth_%d"%k] = actual-(np.tile(train[-12:],2)+np.repeat([growth,2*growth],12))
        if year<2023:
            aaa,count,objective = additive_profile(train)
            subset["ETS_profile"] = actual-aaa
            print("Additive profile", year, count, "of 4 converged, log training MSE",objective)
        if ets and year<2023:
            subset.update(ets_check(train,actual,year))
        folds.append(pd.DataFrame(subset))
    df = pd.concat(folds, ignore_index=True)
    cv, final = df[df.origin<2023],df[df.origin==2023]
    def summary(group):
        cols = [col for col in group if col.startswith(("growth","SARIMA","ETS"))]
        return pd.concat([np.sqrt((group[cols]**2).mean()),
                          group[["bias","cover80","cover95"]].mean()])
    compare_origins(cv)
    print("Rolling RMSE and diagnostics",summary(cv))
    print("Holdout",summary(final).dropna())
    per_origin = pd.DataFrame({k:summary(v) for k,v in df.groupby("origin")}).T
    print(per_origin.round(5).to_string())
    print("Positive mean errors in validation:",(per_origin.loc[:2021,"bias"]>0).sum())
    for col in ["month","h"]:
        print(cv.groupby(col)[["bias","cover80","cover95"]].mean().round(4))
    # Additional months already in this vintage were outside the original study.
    future = pd.read_csv(path,comment="#").query("year==2026").sort_values("month")
    if len(future) and np.array_equal(future.month,np.arange(1,len(future)+1)):
        estimate,_ = airline(y)
        err = future.average.to_numpy()-estimate[:len(future)]
        print("Retrospective 2026 extension",len(err),"months, mean error",
              err.mean(),"RMSE",np.sqrt((err**2).mean()),"positive",sum(err>0))
    return df


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ets",action="store_true",help="also run 4 ETS starts per validation origin")
    parser.add_argument("--series",type=Path,default=Path(__file__).resolve().parents[1] / "data/raw/co2_mm_mlo.csv")
    params = parser.parse_args()
    run(params.series,params.ets)
