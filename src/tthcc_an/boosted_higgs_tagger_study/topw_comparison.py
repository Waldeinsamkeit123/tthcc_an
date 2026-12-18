"""Bounded additive statistics for the two-pass Top/W denominator comparison."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from .definitions import (
    GLOBALPART3_CONTOUR_CATEGORIES, GLOBALPART3_CONTOUR_HIST_BINS,
    PROCESS_DISPLAY_ORDER, TRUTH_LABEL_ORDER, TRUTH_LABEL_TO_CODE,
)

RAW_NAMES = ("Xbb", "Xcc", "QCD", "Xcs", "Xqq", "TopbWqq", "TopbWq", "TopbWev", "TopbWmv", "TopbWtauhv")
BRANCHES = {name: "FatJet_globalParT3_" + name for name in RAW_NAMES}
FORMULAS = {
    "D0": "H/(H+Q)", "D_Tqq": "H/(H+Q+Tqq)",
    "D_Thad": "H/(H+Q+Tqq+Tq)", "D_W": "H/(H+Q+W)",
    "D_ThadW": "H/(H+Q+Tqq+Tq+W)",
    "D_TallW": "H/(H+Q+Tqq+Tq+Tlep+W)",
}
SCORES = tuple(FORMULAS)
SCORE_INPUTS = {
    "D0": ("Xbb","Xcc","QCD"),
    "D_Tqq": ("Xbb","Xcc","QCD","TopbWqq"),
    "D_Thad": ("Xbb","Xcc","QCD","TopbWqq","TopbWq"),
    "D_W": ("Xbb","Xcc","QCD","Xcs","Xqq"),
    "D_ThadW": ("Xbb","Xcc","QCD","TopbWqq","TopbWq","Xcs","Xqq"),
    "D_TallW": RAW_NAMES,
}
TRUTHS = tuple(TRUTH_LABEL_ORDER)
PROCESSES = tuple(PROCESS_DISPLAY_ORDER)
GROUPS = tuple("truth:" + t for t in TRUTHS) + tuple("process:" + p for p in PROCESSES)
PURE = [TRUTHS.index("hcc_pure"), TRUTHS.index("hbb_pure")]
NONHIGGS = [i for i in range(len(TRUTHS)) if i not in PURE]
FIELDS = ("raw", "sumw", "sumw2", "signed")


def score_values(raw):
    missing = [BRANCHES[n] for n in RAW_NAMES if n not in raw]
    if missing:
        raise KeyError("Missing required Top/W branches (no substitution): " + ", ".join(missing))
    p = {n: np.asarray(raw[n], dtype=np.float32) for n in RAW_NAMES}
    failures = {}
    valid = np.ones(p["Xbb"].shape, dtype=bool)
    for name, value in p.items():
        for reason, mask in {"nonfinite": ~np.isfinite(value), "negative": value < 0, "above_one": value > 1}.items():
            failures[name + ":" + reason] = mask
            valid &= ~mask
    h = p["Xbb"] + p["Xcc"]
    q, w = p["QCD"], p["Xcs"] + p["Xqq"]
    thad = p["TopbWqq"] + p["TopbWq"]
    tlep = p["TopbWev"] + p["TopbWmv"] + p["TopbWtauhv"]
    den = [h+q, h+q+p["TopbWqq"], h+q+thad, h+q+w, h+q+thad+w, h+q+thad+tlep+w]
    failures["H_plus_Q_undefined"] = ~np.isfinite(den[0]) | (den[0] <= 0)
    valid &= ~failures["H_plus_Q_undefined"]
    scores = {}
    for name, denominator in zip(SCORES, den):
        out = np.full(h.shape, np.nan, dtype=np.float32)
        np.divide(h, denominator, out=out, where=np.isfinite(denominator) & (denominator > 0))
        scores[name] = out
    y = np.full(h.shape, np.nan, dtype=np.float32)
    np.divide(p["Xbb"], h, out=y, where=np.isfinite(h) & (h > 0))
    failures["y_undefined"] = ~np.isfinite(y)
    # H=0 and Q>0 has valid D=0, but is excluded from the common region population.
    score_valid = valid.copy()
    valid &= ~failures["y_undefined"]
    return scores, y, valid, failures, score_valid


def measures(weight, signed):
    return np.stack([np.ones(weight.shape), weight, weight ** 2, signed], axis=-1).astype(np.float64)


def stats(values, low_neff=10):
    n, w, w2, signed = map(float, values)
    neff = w*w/w2 if w2 > 0 else None
    return {"raw_N": int(round(n)), "sumw": w, "sumw2": w2, "signed_sumw": signed,
            "N_eff": neff, "low_statistics": neff is None or neff < low_neff,
            "zero_pass_is_not_proof_of_zero_efficiency": n == 0}


def fraction(a, b):
    return float(a/b) if b > 0 else None


def group_masks(truth, process):
    return [truth == i for i in range(len(TRUTHS))] + [np.full(truth.shape, process == p, dtype=bool) for p in PROCESSES]


def add_hist(target, index, values):
    for j in range(4):
        target[:, j] += np.bincount(index, weights=values[:, j], minlength=target.shape[0])


def tqq_contour_cut(cuts):
    return next(cut for cut in cuts if cut["score"] == "D_Tqq"
                and cut["mode"] == "fixed_mistag" and cut["target"] == 0.02)


def new_arrays(settings, phase, cuts):
    if phase == "contour-tqq":
        bins = GLOBALPART3_CONTOUR_HIST_BINS
        groups = len(GLOBALPART3_CONTOUR_CATEGORIES)
        return {"tqq_xy": np.zeros((groups, bins, bins)),
                "tqq_regions": np.zeros((groups, 3))}  # rejected, Hcc, Hbb
    g, n = len(GROUPS), int(settings["grid_points"])
    arrays = {"population": np.zeros((g, 4)), "historical": np.zeros((g, 3, 4)),
              "legacy_baseline": np.zeros((g, 3, 4)), "legacy_population": np.zeros((g, 4)),
              "audit": np.zeros((len(RAW_NAMES)*3+5, 4))}
    if phase == "calibrate":
        arrays["score_hist"] = np.zeros((6, g, 3, n, 4))
        return arrays
    arrays["correlation_tqq"] = np.zeros((3, int(settings["score_bins"]), int(settings["score_bins"]), 4))
    if phase == "correlate-tqq":
        return arrays
    c = len(cuts)
    arrays.update({
        "jet": np.zeros((c, g, 3, 4)), "event": np.zeros((c, len(PROCESSES), 4, 4)),
        "event_baseline": np.zeros((len(PROCESSES), 4)),
        "migration": np.zeros((c, g, 4, 4)),
        "term_migration": np.zeros((5, g, 4, 4)),
        "shape": np.zeros((c+1, g, 3, len(settings["mass_edges"])-1, 4)),
        "pt": np.zeros((c+1, g, 3, len(settings["pt_edges"])+1, 4)),
        "correlation": np.zeros((3, int(settings["score_bins"]), int(settings["score_bins"]), 4)),
        "plane": np.zeros((2, 3, int(settings["score_bins"]), int(settings["score_bins"]), 4)),
    })
    return arrays


AUDIT_NAMES = tuple(n+":"+r for n in RAW_NAMES for r in ("nonfinite", "negative", "above_one")) + (
    "H_plus_Q_undefined", "y_undefined", "baseline_candidates", "common_valid", "score_valid_y_undefined")


def accumulate(arrays, settings, phase, cuts, data):
    scores, y, common, failures, score_valid = score_values(data["raw"])
    if phase == "contour-tqq":
        x = scores["D_Tqq"].astype(float)
        cut = tqq_contour_cut(cuts)
        passed = x >= cut["threshold"]
        ycc = y <= settings["y_split"]
        edges = np.linspace(0, 1, GLOBALPART3_CONTOUR_HIST_BINS + 1)
        for i, category in enumerate(GLOBALPART3_CONTOUR_CATEGORIES):
            keep = common & np.isin(data["truth"], category["truth_codes"])
            w = data["weight"]
            arrays["tqq_xy"][i] += np.histogram2d(x[keep], y[keep], bins=(edges, edges), weights=w[keep])[0]
            for j, region in enumerate((~passed, passed & ycc, passed & ~ycc)):
                arrays["tqq_regions"][i, j] += w[keep & region].sum(dtype=np.float64)
        return
    m = measures(data["weight"], data["signed"])
    gm = group_masks(data["truth"], data["process"])
    for i, name in enumerate(AUDIT_NAMES):
        mask = (np.ones(common.shape, dtype=bool) if name == "baseline_candidates" else common if name == "common_valid"
                else score_valid & ~np.isfinite(y) if name == "score_valid_y_undefined" else failures[name])
        arrays["audit"][i] += m[mask].sum(axis=0)
    ycc = np.isfinite(y) & (y <= settings["y_split"])
    ybb = np.isfinite(y) & (y > settings["y_split"])
    historical = common & (scores["D0"].astype(float) >= settings["historical_threshold"])
    legacy_valid = np.isfinite(scores["D0"]) & np.isfinite(y)
    for name in ("Xbb", "Xcc", "QCD"):
        legacy_valid &= np.isfinite(data["raw"][name]) & (data["raw"][name] >= 0) & (data["raw"][name] <= 1)
    legacy = legacy_valid & (scores["D0"].astype(float) >= settings["historical_threshold"])
    for i, group in enumerate(gm):
        arrays["population"][i] += m[group & common].sum(axis=0)
        arrays["legacy_population"][i] += m[group & legacy_valid].sum(axis=0)
        for r, region in enumerate((np.ones(common.shape, dtype=bool), ycc, ybb)):
            arrays["historical"][i,r] += m[group & historical & region].sum(axis=0)
            arrays["legacy_baseline"][i,r] += m[group & legacy & region].sum(axis=0)
    if phase == "calibrate":
        grid = np.linspace(0, 1, int(settings["grid_points"]))
        for j, score in enumerate(scores.values()):
            for i, group in enumerate(gm):
                for r, region in enumerate((np.ones(common.shape, dtype=bool), ycc, ybb)):
                    keep = common & group & region
                    idx = np.searchsorted(grid, score[keep].astype(float), side="right")-1
                    add_hist(arrays["score_hist"][j,i,r], idx, m[keep])
        return
    nb = int(settings["score_bins"])
    categories = [data["truth"]==PURE[0],data["truth"]==PURE[1],np.isin(data["truth"],NONHIGGS)]
    for name,key in (("D_Tqq","correlation_tqq"),("D_ThadW","correlation")):
        if key not in arrays:continue
        for i,group in enumerate(categories):
            keep = common & group
            for k in range(4):
                arrays[key][i,:,:,k] += np.histogram2d(scores["D0"][keep],scores[name][keep],bins=nb,range=[[0,1],[0,1]],weights=m[keep,k])[0]
    if phase == "correlate-tqq":
        return
    # Event IDs are local indices of complete tree batches, never stored event numbers.
    event = data["event"]
    n_events = len(data["event_weight"])
    em = measures(data["event_weight"], data["event_signed"])
    event_base = np.bincount(event[common], minlength=n_events) > 0
    pi = PROCESSES.index(data["process"])
    arrays["event_baseline"][pi] += em[event_base].sum(axis=0)
    cc = {}
    for ci, cut in enumerate(cuts):
        passed = common & (scores[cut["score"]].astype(float) >= cut["threshold"])
        cc[ci] = passed
        ec = np.bincount(event[passed & ycc], minlength=n_events) > 0
        eb = np.bincount(event[passed & ybb], minlength=n_events) > 0
        for state, mask in enumerate((ec & ~eb, eb & ~ec, ec & eb, ~ec & ~eb & event_base)):
            arrays["event"][ci,pi,state] += em[mask].sum(axis=0)
        for i, group in enumerate(gm):
            for r, region in enumerate((np.ones(common.shape,dtype=bool), ycc, ybb)):
                arrays["jet"][ci,i,r] += m[passed & group & region].sum(axis=0)
    for ci, cut in enumerate(cuts):
        ref = next((k for k,c in enumerate(cuts) if c["score"]=="D0" and c["mode"]==cut["mode"] and c["target"]==cut["target"] and c["envelope"]==cut["envelope"]), 0)
        for i,group in enumerate(gm):
            for state,mask in enumerate((cc[ref]&cc[ci],cc[ref]&~cc[ci],~cc[ref]&cc[ci],~cc[ref]&~cc[ci])):
                arrays["migration"][ci,i,state] += m[common & group & mask].sum(axis=0)
    comparisons = [("D0","D_Tqq"),("D_Tqq","D_Thad"),("D0","D_W"),("D_Thad","D_ThadW"),("D_ThadW","D_TallW")]
    for pair,(a,b) in enumerate(comparisons):
        pa, pb = scores[a].astype(float)>=settings["historical_threshold"],scores[b].astype(float)>=settings["historical_threshold"]
        for i,group in enumerate(gm):
            for state,mask in enumerate((pa&pb,pa&~pb,~pa&pb,~pa&~pb)):
                arrays["term_migration"][pair,i,state] += m[common & group & mask].sum(axis=0)
    for ci, passed in [(-1,common), *cc.items()]:
        for i,group in enumerate(gm):
            for r,region in enumerate((np.ones(common.shape,dtype=bool), ycc, ybb)):
                keep = common & passed & group & region
                for field in range(4):
                    arrays["shape"][ci+1,i,r,:,field] += np.histogram(data["mass"][keep], bins=settings["mass_edges"], weights=m[keep,field])[0]
                pt_idx = np.searchsorted(settings["pt_edges"],data["pt"][keep],side="right")
                add_hist(arrays["pt"][ci+1,i,r],pt_idx,m[keep])
    for i,group in enumerate(categories):
        keep = common & group
        for k in range(4):
            for j,name in enumerate(("D0","D_ThadW")):
                arrays["plane"][j,i,:,:,k] += np.histogram2d(scores[name][keep],y[keep],bins=nb,range=[[0,1],[0,1]],weights=m[keep,k])[0]


def select_cuts(arrays, settings):
    hist = arrays["score_hist"]
    cumulative = np.cumsum(hist[...,::-1,:],axis=-2)[...,::-1,:]
    grid = np.linspace(0,1,int(settings["grid_points"]))
    total_b = arrays["population"][NONHIGGS,1].sum()
    hc = PURE[0]
    htotal = arrays["population"][hc,1]
    if total_b<=0 or htotal<=0:
        raise ValueError("Calibration needs positive non-Higgs and hcc_pure weights.")
    achieved = arrays["historical"][NONHIGGS,0,1].sum()/total_b
    hc_target = arrays["historical"][hc,1,1]/htotal
    cuts=[]
    for si,name in enumerate(SCORES):
        efficiency = cumulative[si,NONHIGGS,0,:,1].sum(axis=0)/total_b
        hcc = cumulative[si,hc,1,:,1]/htotal
        for mode,targets in (("fixed_mistag",settings["targets"]),("matched_achieved",[achieved]),("fixed_hcc",[hc_target])):
            values = hcc if mode=="fixed_hcc" else efficiency
            for target in targets:
                lower=np.flatnonzero(values<=target)
                if lower.size==0:
                    cuts.append({"score":name,"mode":mode,"target":float(target),"threshold":float(np.nextafter(1.,2.)),"achieved":0.,"residual":-float(target),"envelope":"lower","status":"reject_all_required"})
                    continue
                idx=int(lower[0])
                choices=[("lower",idx)]
                if mode!="fixed_mistag" and idx>0 and values[idx]!=target:
                    choices.append(("upper",idx-1))
                for envelope,k in choices:
                    cuts.append({"score":name,"mode":mode,"target":float(target),"threshold":float(grid[k]),"achieved":float(values[k]),"residual":float(values[k]-target),"envelope":envelope,"status":"executable_grid_cut"})
    cuts.insert(0,{"score":"D0","mode":"historical","target":float(achieved),"threshold":settings["historical_threshold"],"achieved":float(achieved),"residual":0.,"envelope":"exact","status":"fixed_historical"})
    return cuts


def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,allow_nan=False).encode()).hexdigest()


def save_payload(path, metadata, arrays):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix(".tmp.npz")
    np.savez_compressed(temp, metadata=np.asarray(json.dumps(metadata,sort_keys=True,allow_nan=False)), **arrays)
    temp.replace(path)


def load_payloads(paths):
    result=None; meta=None; sources={}; audits=[];samples={}
    for path in paths:
        with np.load(path,allow_pickle=False) as source:
            if "metadata" not in source:
                raise ValueError("Top/W comparison needs topw_v1 raw-branch-derived statistics; legacy NPZ cannot reconstruct probabilities")
            current=json.loads(str(source["metadata"]))
            if current.get("format")!="topw_v1":
                raise ValueError("Top/W comparison requires topw_v1; old score histograms cannot recover raw probabilities.")
            if meta is None:
                meta=current; result={k:np.array(source[k],copy=True) for k in source.files if k!="metadata"}
            else:
                for key in ("format","phase","definition_hash","calibration_hash","cuts"):
                    if current.get(key)!=meta.get(key):raise ValueError("Incompatible Top/W chunks: "+key)
                if set(source.files)-{"metadata"}!=set(result):raise ValueError("Incompatible Top/W arrays")
                for k in result:
                    if result[k].shape!=source[k].shape:raise ValueError("Incompatible Top/W array shape")
                    result[k]+=source[k]
            for file,info in current["files"].items():
                if file in sources:raise ValueError("Duplicate input file in merged chunks: "+file)
                sources[file]=info
            audits.extend(current.get("branch_audit",[]))
            for sample in current.get("samples",[]):
                key=sample["name"]
                if key in samples and samples[key]!=sample:raise ValueError("Incompatible sample normalization: "+key)
                samples[key]=sample
    if meta is None:raise ValueError("No Top/W payloads found")
    meta={**meta,"files":sources,"branch_audit":audits,"samples":[samples[k] for k in sorted(samples)]}
    return meta,result
