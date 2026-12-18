from __future__ import annotations

import glob
import hashlib
import json
from pathlib import Path

import awkward as ak
import numpy as np
import uproot

from .config import load_boosted_config_payload
from .dataset import select_candidates
from .definitions import COUNT_FIELDS, TRUTH_LABEL_ORDER
from .scans import candidate_selection_metadata
from .reporting import write_json
from .topw_comparison import (
    BRANCHES, FORMULAS, RAW_NAMES, SCORE_INPUTS, PROCESSES, accumulate, digest,
    load_payloads, new_arrays, save_payload, select_cuts,
)


def options(payload):
    settings=dict(payload["study"]["topw_comparison"])
    if settings["y_split"]!=.8 or settings["historical_threshold"]!=.843:
        raise ValueError("This comparison freezes historical D0>=0.843 and y_split=0.80.")
    if int(settings["grid_points"])<1001 or (int(settings["grid_points"])-1)%1000:
        raise ValueError("grid_points must refine the v3 0.001 grid (e.g. 10001).")
    if any(not 0<t<1 for t in settings["targets"]) or settings["low_neff"]<=0:
        raise ValueError("Invalid mistag targets or low-statistics threshold")
    for key in ("mass_edges","pt_edges"):
        edges=np.asarray(settings[key],float)
        if not np.all(np.isfinite(edges)) or np.any(np.diff(edges)<=0):raise ValueError("Invalid "+key)
    if settings["mass_edges"][0]!=50 or settings["mass_edges"][-1]!=200 or int(settings["score_bins"])<2:
        raise ValueError("Expected 50-200 GeV mass range and >=2 score bins")
    return settings


def input_definition(payload,args,settings):
    files={}
    for key in ("gen_sumw_file","xsec_file"):
        path=Path(payload["normalization"][key])
        files[key]={"path":str(path),"sha256":hashlib.sha256(path.read_bytes()).hexdigest()}
    return {"formulas":FORMULAS,"branches":BRANCHES,"settings":settings,
            "selection":candidate_selection_metadata(args),"normalization":payload["normalization"],
            "normalization_sources":files,"weight":"sample_norm * abs(raw); signed bookkeeping sample_norm * raw",
            "validity":"All ten inputs finite in [0,1], H+Q>0, H>0; undefined y excluded; no subset sum-to-one requirement",
            "score_precision":"float32, as v3 D0; comparisons promote stored scores to float64",
            "weight_precision":"v3 float32 normalized weights; float64 accumulation and moments",
            "max_events_per_file":args.topw_max_events_per_file,"max_files_per_sample":args.max_files_per_sample,
            "truth_codes":list(TRUTH_LABEL_ORDER)}


def process_root(args,raw_payload,settings,calibration):
    from .cli import apply_config_defaults_to_args, add_truth_and_scores, get_sample_normalization, load_normalization_metadata
    from .config import load_study_config
    # Explicit file manifests and the ordinary inherited config use the same loader.
    study=load_study_config(args.config,args.max_files_per_sample,str(args.repo_root/"crosssections_run3.json"))
    effective=apply_config_defaults_to_args(args,study)
    if (effective.pt_min!=300 or effective.eta_max!=2.4 or effective.candidate_strategy!="mass_window_all_jets"
            or effective.msd_window_low!=50 or effective.msd_window_high!=200 or effective.msd_window_inclusive):
        raise ValueError("Top/W comparison requires the unchanged v3 candidate selection.")
    if args.disable_event_weights or args.gen_sumw_file or args.xsec_file or args.lumi_fb is not None:
        raise ValueError("Keep inherited normalization for the comparison; change the independent config explicitly if needed.")
    definition=input_definition(raw_payload,effective,settings)
    definition_hash=digest(definition)
    phase=args.topw_phase
    cuts=[]
    calibration_hash=None
    if phase in ("evaluate","correlate-tqq","contour-tqq"):
        if calibration is None or calibration["phase"]!="calibrate":raise ValueError("Evaluate requires --topw-calibration from the first pass")
        if calibration["definition_hash"]!=definition_hash:raise ValueError("Calibration definition differs from evaluation")
        cuts=calibration["cuts"]
        calibration_hash=calibration["calibration_hash"]
    arrays=new_arrays(settings,phase,cuts)
    meta={"format":"topw_v1","phase":phase,"definition":definition,"definition_hash":definition_hash,
          "calibration_hash":calibration_hash,"cuts":cuts,"files":{},"branch_audit":[],"samples":[]}
    sums,xsecs=load_normalization_metadata(study.gen_sumw_file,study.xsec_file)
    for sample in study.samples:
        if sample.process not in PROCESSES:raise ValueError("Unknown inherited process "+sample.process)
        if sample.dataset not in sums or sample.dataset not in xsecs:raise ValueError("Missing physical normalization for "+sample.name)
        norm,gen,xsec=get_sample_normalization(sample,sums,xsecs,study.lumi_fb)
        if not np.isfinite(norm) or norm<=0:raise ValueError("Nonpositive/nonfinite sample normalization")
        meta["samples"].append({"name":sample.name,"dataset":sample.dataset,"process":sample.process,
                                "sample_norm":norm,"xsec_fb":xsec,"gen_sumw":gen,"lumi_fb":study.lumi_fb})
        for filename in sample.files:
            path=Path(filename).resolve(); info=path.stat()
            fingerprint={"sample":sample.name,"dataset":sample.dataset,"process":sample.process,
                         "size":info.st_size,"mtime_ns":info.st_mtime_ns,"sample_norm":norm}
            if str(path) in meta["files"]:raise ValueError("Duplicate source file")
            if calibration is not None and calibration["files"].get(str(path))!=fingerprint:
                raise ValueError("Evaluate file differs from calibration: "+str(path))
            meta["files"][str(path)]=fingerprint
            print(f"{phase}: {sample.name}: {path.name}",flush=True)
            with uproot.open(path) as source:
                record={"file":str(path),"sample":sample.name,"cuts":str(source["Cutnames"]) if "Cutnames" in source else None}
                if effective.tree_name not in source:
                    record["status"]="missing_Events_tree; no events";meta["branch_audit"].append(record);continue
                tree=source[effective.tree_name]
                required=[*BRANCHES.values(), *["FatJet_"+f for f in COUNT_FIELDS], "FatJet_pt","FatJet_eta","FatJet_msoftdrop",effective.weight_branch]
                missing=sorted(set(required)-set(tree.keys()))
                record.update({"missing":missing,"entries":tree.num_entries,"status":"available" if not missing else "missing_required_branches"})
                meta["branch_audit"].append(record)
                if missing:
                    directory=Path(args.outdir)/"summaries"
                    directory.mkdir(parents=True,exist_ok=True)
                    affected=[name for name,inputs in SCORE_INPUTS.items() if set(missing)&{BRANCHES[n] for n in inputs}]
                    write_json(directory/"x_discriminator_branch_audit.json",{
                        "files":meta["branch_audit"],"directly_affected_scores":affected,
                        "common_valid_comparison_blocked":True,"error":"Missing required fields; no zero filling"})
                    raise KeyError(f"Missing branches in {path}: {missing}")
                start=0
                for batch in tree.iterate(required,entry_stop=args.topw_max_events_per_file,step_size=effective.uproot_step_size,library="ak"):
                    jets=ak.zip({f.removeprefix("FatJet_"):batch[f] for f in required if f.startswith("FatJet_")})
                    jets=select_candidates(jets,effective)
                    count=ak.to_numpy(ak.num(jets))
                    event=np.repeat(np.arange(len(batch)),count)
                    ew=np.asarray(ak.to_numpy(batch[effective.weight_branch]),dtype=float)
                    if not np.all(np.isfinite(ew)):raise ValueError("Nonfinite event weights")
                    weighted=np.asarray(norm*np.abs(ew),dtype=np.float32).astype(float)
                    signed=np.asarray(norm*ew,dtype=np.float32).astype(float)
                    if not np.all(np.isfinite(weighted)) or not np.all(np.isfinite(signed)):
                        raise ValueError("Nonfinite normalized event weights")
                    data={f:np.asarray(ak.to_numpy(ak.flatten(jets[f]))) for f in jets.fields}
                    # Reuse the frozen jet-truth implementation and v3 float32 score arithmetic.
                    add_truth_and_scores(data)
                    raw={n:data["globalParT3_"+n] for n in RAW_NAMES}
                    accumulate(arrays,settings,phase,cuts,{
                        "raw":raw,"truth":data["truth_code"],"process":sample.process,"event":event,
                        "weight":weighted[event],"signed":signed[event],
                        "event_weight":weighted,"event_signed":signed,
                        "mass":data["msoftdrop"],"pt":data["pt"],
                    })
                    # A batch spans distinct entry offsets within one (sample,file); events are never split.
                    start+=len(batch)
                record["processed_entries"]=start
    return meta,arrays


def run_topw(args):
    from .cli import REPO_ROOT
    from .topw_reporting import finalize
    args.repo_root=REPO_ROOT
    payload=load_boosted_config_payload(args.config)
    settings=options(payload)
    if args.chunk_payload_mode!="histogram":
        raise ValueError("Top/W uses independent aggregated topw_v1 payloads; raw payload mode is not supported")
    old_out=(REPO_ROOT/settings["reference_summary"]).parents[1].resolve()
    if Path(args.outdir).resolve()==old_out or old_out in Path(args.outdir).resolve().parents:
        raise ValueError("Top/W output must be independent of historical v3 output")
    if args.topw_max_events_per_file is not None and args.topw_max_events_per_file<=0:
        raise ValueError("--topw-max-events-per-file must be positive")
    calibration=None
    if args.topw_calibration:
        calibration=json.loads(Path(args.topw_calibration).read_text())
        expected=digest({"definition":calibration["definition_hash"],"files":calibration["files"],"cuts":calibration["cuts"]})
        if calibration["calibration_hash"]!=expected:
            raise ValueError("Frozen calibration hash does not match its cuts/source population")
    if args.plot_only or args.merge_chunks:
        if args.plot_only and not (args.plot_input or args.merge_chunks):raise ValueError("Top/W --plot-only requires a new cached payload")
        patterns=[args.plot_input] if args.plot_input else args.merge_chunks
        paths=sorted({p for pattern in patterns for p in glob.glob(pattern)})
        meta,arrays=load_payloads(paths)
        if meta["definition"]["settings"]!=settings:raise ValueError("Config differs from cached Top/W settings")
        if not args.plot_only:
            expected={s["name"]:(s.get("dataset",s["name"]),s.get("process",s["name"])) for s in payload["samples"]}
            actual={s["name"]:(s["dataset"],s["process"]) for s in meta["samples"]}
            if expected!=actual:raise ValueError("Merged sample population differs from configuration")
        if meta["phase"] in ("evaluate","correlate-tqq","contour-tqq"):
            if calibration is None:raise ValueError("Merged/plot-only evaluation requires --topw-calibration")
            if meta["calibration_hash"]!=calibration["calibration_hash"] or meta["files"]!=calibration["files"]:
                raise ValueError("Evaluation file population differs from calibration (incomplete merge or changed inputs)")
        supplement=Path(args.outdir)/"correlation_tqq_input.npz"
        if meta["phase"]=="evaluate" and "correlation_tqq" not in arrays and supplement.exists():
            paired,extra=load_payloads([supplement])
            if (paired["phase"]!="correlate-tqq" or paired["definition_hash"]!=meta["definition_hash"]
                    or paired["calibration_hash"]!=meta["calibration_hash"] or paired["files"]!=meta["files"]):
                raise ValueError("D_Tqq correlation supplement differs from evaluation cache")
            arrays["correlation_tqq"]=extra["correlation_tqq"]
    else:
        meta,arrays=process_root(args,payload,settings,calibration)
    if args.export_chunk:
        save_payload(args.export_chunk,meta,arrays)
        return {"chunk":str(args.export_chunk),"phase":meta["phase"]}
    if meta["phase"]=="calibrate":
        meta["cuts"]=select_cuts(arrays,settings)
        meta["calibration_hash"]=digest({"definition":meta["definition_hash"],"files":meta["files"],"cuts":meta["cuts"]})
    return finalize(args,meta,arrays,settings,calibration)
