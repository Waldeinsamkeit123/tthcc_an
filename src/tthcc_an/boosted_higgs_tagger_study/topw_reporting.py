from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import mplhep as hep
import numpy as np

from .reporting import write_csv, write_json
from .topw_comparison import (
    AUDIT_NAMES, FIELDS, FORMULAS, GROUPS, NONHIGGS, PROCESSES, PURE, SCORES,
    TRUTHS, fraction, save_payload, stats,
)


def named_groups():
    return {"hcc_pure":[PURE[0]],"hbb_pure":[PURE[1]],"non-Higgs":NONHIGGS,
            **{p:[len(TRUTHS)+i] for i,p in enumerate(PROCESSES)}}


def summed(array,indices):
    return array[indices].sum(axis=0)


def regression(arrays,settings,root):
    result={}
    for name,pop,hist in (("common_valid","population","historical"),("legacy_D0_inputs","legacy_population","legacy_baseline")):
        p,a=arrays[pop],arrays[hist]
        result[name]={"non_higgs_mistag":fraction(a[NONHIGGS,0,1].sum(),p[NONHIGGS,1].sum()),
                      "hcc_to_Hcc":fraction(a[PURE[0],1,1],p[PURE[0],1]),
                      "hbb_to_Hbb":fraction(a[PURE[1],2,1],p[PURE[1],1]),
                      "candidate_statistics":stats(p[:len(TRUTHS)].sum(axis=0))}
    path=root/settings["reference_summary"]
    if path.exists():
        old=json.loads(path.read_text())["working_points"][0]
        target={"non_higgs_mistag":old["achieved_non_higgs_jet_efficiency"],"hcc_to_Hcc":old["hcc_pure_to_Hcc"],"hbb_to_Hbb":old["hbb_pure_to_Hbb"]}
        result["v3_reference"]=target
        for name in ("common_valid","legacy_D0_inputs"):
            result[name]["minus_v3"]={k:None if result[name][k] is None else result[name][k]-v for k,v in target.items()}
    result["interpretation"]="Differences can reflect common-valid exclusions, partial/smoke inputs, source changes or normalization. Only a full identical legacy population is a v3 regression."
    return result


def histogram_curves(arrays,settings):
    hist=arrays["score_hist"]
    cum=np.cumsum(hist[...,::-1,:],axis=-2)[...,::-1,:]
    groups=named_groups()
    result={}
    for group,indices in groups.items():
        result[group]={}
        for si,name in enumerate(SCORES):
            h=hist[si,indices,0].sum(axis=0)
            result[group][name]={"sumw":h[:,1].tolist(),"sumw2":h[:,2].tolist(),"raw_N":h[:,0].astype(int).tolist(),
                                 "signed_sumw":h[:,3].tolist()}
    roc={}
    b=np.take(cum[:,:,0,:,1],NONHIGGS,axis=1).sum(axis=1)
    for group,indices in (("hcc_pure",[PURE[0]]),("hbb_pure",[PURE[1]]),("pure_Higgs_combined",PURE)):
        s=np.take(cum[:,:,0,:,1],indices,axis=1).sum(axis=1)
        roc[group]={}
        for si,name in enumerate(SCORES):
            eff=s[si]/s[si,0] if s[si,0]>0 else np.zeros(s.shape[-1])
            bg=b[si]/b[si,0] if b[si,0]>0 else np.zeros(b.shape[-1])
            roc[group][name]={"signal_efficiency":eff.tolist(),"background_efficiency":bg.tolist(),
                             "status":"available" if s[si,0]>0 and b[si,0]>0 else "empty_signal_or_background",
                             "AUC_grid_approximation":float(np.trapezoid(np.r_[0,eff[::-1]],np.r_[0,bg[::-1]])) if s[si,0]>0 and b[si,0]>0 else None}
    return result,roc


def savefig(fig,path):
    path.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(path,dpi=150,bbox_inches="tight")
    plt.close(fig)


def axes(label,xlabel,ylabel):
    fig,ax=plt.subplots(figsize=(9,6))
    hep.cms.label("",data=False,ax=ax,com=13.6,year="2024",fontsize=15)
    ax.set(xlabel=xlabel,ylabel=ylabel)
    ax.text(.02,.96,label,transform=ax.transAxes,va="top",fontsize=10)
    ax.grid(alpha=.2)
    return fig,ax


def plot_calibration(out,arrays,meta,settings,hists,roc):
    grid=np.linspace(0,1,int(settings["grid_points"]))
    # Rebin for display only; calibration uses all original executable grid cuts.
    for group,curves in hists.items():
        if not any(np.sum(h["sumw"])>0 for h in curves.values()):
            continue
        fig,ax=axes(group+"; independently normalized weighted shapes","Discriminator","Fraction of candidate jets")
        for name,hist in curves.items():
            values=np.asarray(hist["sumw"])
            chunks=np.array_split(np.arange(len(values)),int(settings["score_bins"]))
            y=np.array([values[c].sum() for c in chunks]); x=np.array([grid[c[0]] for c in chunks])
            if y.sum()>0:ax.stairs(y/y.sum(),np.r_[x,1.],label=name)
        ax.legend(ncol=2,fontsize=9);ax.margins(y=.25)
        savefig(fig,out/f"shape__{group}.png")
        if group in PROCESSES:
            fig,ax=axes(group+"; abs-weight normalization (study convention)","Discriminator","Expected weighted jet yield")
            for name,hist in curves.items():
                values=np.asarray(hist["sumw"]); chunks=np.array_split(np.arange(len(values)),int(settings["score_bins"]))
                y=np.array([values[c].sum() for c in chunks]); x=np.array([grid[c[0]] for c in chunks])
                ax.stairs(np.where(y>0,y,np.nan),np.r_[x,1.],label=name)
            ax.set_yscale("log");ax.legend(ncol=2,fontsize=9)
            savefig(fig,out/f"yield__{group}.png")
    for group,curves in roc.items():
        if not any(c["status"]=="available" for c in curves.values()):
            continue
        fig,ax=axes(group+" vs non-Higgs","Signal jet efficiency","Non-Higgs jet efficiency")
        for name,curve in curves.items():
            if curve["status"]!="available":continue
            line,=ax.plot(curve["signal_efficiency"],curve["background_efficiency"],label=f"{name} (AUC ≈ {curve['AUC_grid_approximation']:.4f})")
            for cut in meta["cuts"]:
                if cut["score"]==name and cut["mode"]=="fixed_mistag" and cut["target"] in [.01,.02]:
                    idx=min(int(round(cut["threshold"]*(len(grid)-1))),len(grid)-1)
                    ax.plot(curve["signal_efficiency"][idx],curve["background_efficiency"][idx],"o" if cut["target"]==.02 else "s",color=line.get_color())
        ax.set_yscale("log");ax.set_ylim(1e-5,1);ax.set_xlim(0,1);ax.legend(fontsize=9)
        savefig(fig,out/f"roc__{group}.png")


def evaluation_tables(arrays,meta,settings):
    rows=[];events=[];migrations=[]
    for ci,cut in enumerate(meta["cuts"]):
        for group,indices in named_groups().items():
            base=summed(arrays["population"],indices)
            for ri,region in enumerate(("x_only","Hcc","Hbb")):
                value=summed(arrays["jet"][ci],indices)[ri]
                rows.append({"cut_id":ci,**cut,"group":group,"region":region,**stats(value,settings["low_neff"]),
                             "baseline_sumw":float(base[1]),"efficiency":fraction(value[1],base[1])})
            for si,state in enumerate(("pass_to_pass","pass_to_fail","fail_to_pass","fail_to_fail")):
                migrations.append({"cut_id":ci,**cut,"group":group,"state":state,**stats(summed(arrays["migration"][ci],indices)[si])})
        for pi,process in enumerate(PROCESSES):
            for si,state in enumerate(("Hcc_only","Hbb_only","both","neither")):
                value=arrays["event"][ci,pi,si]
                events.append({"cut_id":ci,**cut,"process":process,"state":state,**stats(value,settings["low_neff"]),
                               "baseline_sumw":float(arrays["event_baseline"][pi,1]),"efficiency":fraction(value[1],arrays["event_baseline"][pi,1])})
    return rows,events,migrations


def normalized(a):
    total=float(a.sum())
    return a/total if total>0 else np.full(a.shape,np.nan)


def binned_quality(array, threshold):
    n,w,w2=array[...,0],array[...,1],array[...,2]
    neff=np.full(w.shape,np.nan)
    np.divide(w*w,w2,out=neff,where=w2>0)
    return {"low_N_eff_indices":np.argwhere((w2>0)&(neff<threshold)).tolist(),
            "empty_bin_count":int(np.sum(n==0)),"nonpositive_sumw_bin_count":int(np.sum(w<=0)),
            "index_order":"cut (baseline=0), group, region, bin", "N_eff_formula":"sumw^2/sumw2; undefined for sumw2=0"}


def plot_correlation(out,histograms,score):
    for gi,group in enumerate(("hcc_pure","hbb_pure","non-Higgs")):
        fig,ax=axes(group,"D0",score)
        hist=histograms[gi,:,:,1]
        mesh=ax.pcolormesh(np.linspace(0,1,hist.shape[0]+1),np.linspace(0,1,hist.shape[1]+1),normalized(hist).T,shading="auto")
        fig.colorbar(mesh,ax=ax,label="Weighted jet fraction");ax.plot([0,1],[0,1],"k--",lw=1)
        savefig(fig,out/f"correlation__D0__{score}__{group}.png")


def plot_evaluation(out,arrays,meta,settings,rows):
    important=[i for i,c in enumerate(meta["cuts"]) if c["mode"]=="fixed_mistag" and c["target"] in [.01,.02]]
    for target in (.01,.02):
        fig,ax=axes(f"Fixed non-Higgs mistag target {100*target:g}% (actual achieved values in tables)","Discriminator","Weighted jet efficiency")
        for group,region in (("hcc_pure","Hcc"),("hbb_pure","Hbb"),("non-Higgs","x_only")):
            r=[next((r for r in rows if r["score"]==s and r["mode"]=="fixed_mistag" and r["target"]==target and r["group"]==group and r["region"]==region),None) for s in SCORES]
            ax.plot(SCORES,[np.nan if x is None or x["efficiency"] is None else x["efficiency"] for x in r],marker="o",label=group+" -> "+region)
        ax.tick_params(axis="x",rotation=25);ax.legend();savefig(fig,out/f"wp_efficiencies__{target:g}.png")
        for score in ("D_Tqq","D_ThadW"):
            fig,ax=axes(f"Paired D0 vs {score}; mistag target {100*target:g}%","Truth population","Fraction of baseline jets")
            ci=next(i for i,c in enumerate(meta["cuts"]) if c["score"]==score and c["mode"]=="fixed_mistag" and c["target"]==target)
            for state,label in enumerate(("pass -> pass","pass -> fail","fail -> pass","fail -> fail")):
                values=[]
                for group in ("hcc_pure","hbb_pure","non-Higgs"):
                    indices=named_groups()[group]
                    total=summed(arrays["population"],indices)[1]
                    value=summed(arrays["migration"][ci],indices)[state,1]
                    values.append(fraction(value,total))
                ax.plot(["hcc_pure","hbb_pure","non-Higgs"],np.asarray(values,float),marker="o",label=label)
            ax.legend(ncol=2,fontsize=9,loc="upper left",bbox_to_anchor=(0,.90));savefig(fig,out/f"migration__D0__{score}__{target:g}.png")
    fig,ax=axes("Fixed historical Hcc acceptance; lower executable envelope","Discriminator","Hcc-like acceptance")
    for group in ("non-Higgs","qcd","ttbar","ttbb","wjets","zjets","hbb_pure"):
        r=[next((r for r in rows if r["score"]==s and r["mode"]=="fixed_hcc" and r["envelope"]=="lower" and r["group"]==group and r["region"]=="Hcc"),None) for s in SCORES]
        ax.plot(SCORES,[np.nan if x is None or x["efficiency"] is None else x["efficiency"] for x in r],marker="o",label=group)
    ax.tick_params(axis="x",rotation=25);ax.legend(ncol=2,fontsize=9);savefig(fig,out/"fixed_hcc__background_acceptance.png")
    plot_correlation(out,arrays["correlation"],"D_ThadW")
    if "correlation_tqq" in arrays:
        plot_correlation(out,arrays["correlation_tqq"],"D_Tqq")
    for si,score in enumerate(("D0","D_ThadW")):
        cut=next(c for c in meta["cuts"] if c["score"]==score and c["mode"]=="fixed_mistag" and c["target"]==.02)
        fig,ax=axes(f"{score}; non-Higgs target 2%; y split=0.80",score,"Xbb/(Xbb+Xcc)")
        for gi,(label,color) in enumerate((("hcc_pure","red"),("hbb_pure","orange"),("non-Higgs","steelblue"))):
            hist=normalized(arrays["plane"][si,gi,:,:,1]); centers=(np.arange(hist.shape[0])+.5)/hist.shape[0]
            if np.any(np.isfinite(hist)) and np.nanmax(hist)>0:
                levels=np.unique(np.quantile(hist[hist>0],[.5,.8,.95]))
                if levels.size:ax.contour(centers,centers,hist.T,levels=levels,colors=[color],alpha=.6)
            ax.plot([],[],color=color,label=label)
            values=[next(r for r in rows if r["score"]==score and r["mode"]=="fixed_mistag" and r["target"]==.02 and r["group"]==label and r["region"]==region)["efficiency"] for region in ("Hcc","Hbb")]
            def pct(value):return "undefined" if value is None else f"{100*value:.2f}%"
            ax.text(.98,.54-gi*.06,f"Hcc: {pct(values[0])}",transform=ax.transAxes,ha="right",color=color,fontsize=9)
            ax.text(.98,.95-gi*.06,f"Hbb: {pct(values[1])}",transform=ax.transAxes,ha="right",color=color,fontsize=9)
        ax.axvline(cut["threshold"],color="black");ax.plot([cut["threshold"],1],[.8,.8],color="black")
        ax.legend(loc="upper left");ax.set(xlim=(0,1),ylim=(0,1));savefig(fig,out/f"strategy__{score}__2pct.png")
    for suffix,scores in (("",("D0","D_ThadW","D_TallW")),("__D0__D_Tqq",("D0","D_Tqq"))):
        primary=[ci for ci in important if meta["cuts"][ci]["score"] in scores]
        for group in ("hcc_pure","hbb_pure","non-Higgs","qcd","ttbar"):
            indices=named_groups()[group]
            for ri,region in enumerate(("x_only","Hcc","Hbb")):
                fig,(ax,ratio)=plt.subplots(2,1,sharex=True,figsize=(9,7),gridspec_kw={"height_ratios":[3,1],"hspace":.06})
                hep.cms.label("",data=False,ax=ax,com=13.6,year="2024",fontsize=14)
                edges=np.asarray(settings["mass_edges"]); baseline=summed(arrays["shape"][0],indices)[ri,:,1]
                base=normalized(baseline);ax.stairs(base,edges,color="black",label="Baseline")
                for ci in primary:
                    cut=meta["cuts"][ci]; shape=normalized(summed(arrays["shape"][ci+1],indices)[ri,:,1])
                    label=f"{cut['score']}, target {100*cut['target']:g}%"
                    line=ax.stairs(shape,edges,label=label)
                    rat=np.full(base.shape,np.nan);np.divide(shape,base,out=rat,where=base>0)
                    ratio.stairs(rat,edges,color=line.get_edgecolor())
                ax.set_ylabel("Normalized weighted jet fraction");ax.legend(fontsize=8,ncol=2);ax.set_title(group+"; "+region,fontsize=11)
                ratio.axhline(1,color="black",ls="--");ratio.set(xlabel="msoftdrop [GeV]",ylabel="Shape / baseline",xlim=(50,200))
                savefig(fig,out/f"mass_sculpting__{group}__{region}{suffix}.png")
        edges=np.asarray(settings["pt_edges"]);center=(edges[:-1]+edges[1:])/2
        for group in ("hcc_pure","hbb_pure","non-Higgs","qcd","ttbar","ttbb","wjets","zjets"):
            indices=named_groups()[group]
            fig,ax=axes(group+"; fixed global WPs","FatJet pT [GeV]","Jet acceptance")
            for ci in primary:
                cut=meta["cuts"][ci];r=1 if group=="hcc_pure" else 2 if group=="hbb_pure" else 0
                num=summed(arrays["pt"][ci+1],indices)[r,1:-1,1]
                # Signal efficiency denominator is all baseline signal jets in each pT bin.
                base=summed(arrays["pt"][0],indices)[0,1:-1,1]
                eff=np.full(base.shape,np.nan);np.divide(num,base,out=eff,where=base>0)
                ax.plot(center,eff,marker="o",label=f"{cut['score']} {100*cut['target']:g}%")
            ax.legend(ncol=2,fontsize=8);savefig(fig,out/f"pt_dependence__{group}{suffix}.png")


def finalize(args,meta,arrays,settings,calibration):
    root=Path(args.outdir); summary=root/"summaries"; tables=root/"tables"; out=root/"plots/x_discriminator_comparison"
    for p in (root,summary,tables):p.mkdir(parents=True,exist_ok=True)
    # Plot-only must preserve frozen calibration, caches and numerical summaries.
    if meta["phase"] == "contour-tqq":
        from .config import load_boosted_config_payload
        from .definitions import GLOBALPART3_CONTOUR_CATEGORIES
        from .plotting import PlotStyle
        from .strategy_reporting import plot_strategy_v3
        from .topw_comparison import tqq_contour_cut

        cut = tqq_contour_cut(meta["cuts"])
        plane = arrays["tqq_xy"]
        regions = arrays["tqq_regions"]
        totals = regions.sum(axis=1)
        if not np.allclose(plane.sum(axis=(1, 2)), totals) or np.any(totals <= 0):
            raise ValueError("Incomplete D_Tqq contour truth populations")
        row = {"x_cut": cut["threshold"]}
        for category, counts, total in zip(GLOBALPART3_CONTOUR_CATEGORIES, regions, totals):
            group = category["key"]
            rejected, hcc, hbb = counts / total
            if group == "others":
                group = "non_higgs"
                if not np.isclose(hcc + hbb, cut["achieved"]):
                    raise ValueError("D_Tqq contour mistag differs from the frozen X-only working point")
            row.update({group + "_rejected": rejected, group + "_to_Hcc": hcc, group + "_to_Hbb": hbb})
        if not args.plot_only:
            save_payload(root / "contour_tqq_input.npz", meta, arrays)
        if not args.skip_plots:
            out.mkdir(parents=True, exist_ok=True)
            edges = np.linspace(0, 1, plane.shape[-1] + 1)
            contour = {"x_edges": edges, "y_edges": edges, "categories": GLOBALPART3_CONTOUR_CATEGORIES,
                       "weight_category": plane}
            style = PlotStyle(**load_boosted_config_payload(args.config)["plot"])
            plot_strategy_v3(contour, row, out / "D_Tqq__vs__gpart_xbb_vs_xcc__strategy_v3.png",
                             style, x_label=r"gParT3 $D_{Tqq}$")
        return {"outdir": str(root), "phase": meta["phase"], "files": len(meta["files"])}
    if meta["phase"]=="correlate-tqq":
        if not args.plot_only:
            save_payload(root/"correlation_tqq_input.npz",meta,arrays)
        if not args.skip_plots:plot_correlation(out,arrays["correlation_tqq"],"D_Tqq")
        return {"outdir":str(root),"phase":meta["phase"],"files":len(meta["files"])}
    if args.plot_only:
        if not args.skip_plots:
            if meta["phase"]=="calibrate":
                hists,roc=histogram_curves(arrays,settings)
                plot_calibration(out,arrays,meta,settings,hists,roc)
            else:
                rows,_,_=evaluation_tables(arrays,meta,settings)
                plot_evaluation(out,arrays,meta,settings,rows)
        return {"outdir":str(root),"phase":meta["phase"],"files":len(meta["files"])}
    save_payload(root/("calibration_input.npz" if meta["phase"]=="calibrate" else "plot_input.npz"),meta,arrays)
    audit={"branch_mapping":meta["definition"]["branches"],"files":meta["branch_audit"],
           "conditions":{name:stats(arrays["audit"][i]) for i,name in enumerate(AUDIT_NAMES)},
           "conditions_overlap":True,"notes":settings["audit_notes"],"missing_fields_policy":"fatal, never substitute/fill zero",
           "partial_probability_sum":"not required to equal 1","legacy_cache":"no raw Top/W probabilities; cannot reuse for new scores"}
    write_json(summary/"x_discriminator_branch_audit.json",audit)
    result={"phase":meta["phase"],"formulas":FORMULAS,"components":{"H":"Xbb+Xcc","Q":"QCD","W":"Xcs+Xqq","Tqq":"TopbWqq","Tq":"TopbWq","Tlep":"TopbWev+TopbWmv+TopbWtauhv"},
            "definition":meta["definition"],"files":meta["files"],"sample_normalizations":meta.get("samples",[]),
            "calibration_hash":meta["calibration_hash"],"cuts":meta["cuts"],"regression":regression(arrays,settings,args.repo_root),
            "population":{name:stats(arrays["population"][i]) for i,name in enumerate(GROUPS)},
            "wp_method":"Executable uniform grid, 0.001 legacy subgrid and finer 0.0001 default. >= cut includes ties. Loosest grid cut with weighted efficiency <= target; no interpolated efficiency. Matching reports upper/lower achievable grid envelopes.",
            "combined_signal_weight":"hcc_pure+hbb_pure with inherited sample_norm*abs(weight); no class balancing; mixture-dependent AUC",
            "uncertainty":"No independent-jet efficiency errors; multiple jets share events. sumw2/Neff are diagnostics, not clustering-corrected errors.",
            "physical_prediction_limit":"Abs-weight study convention, not final signed Data/MC prediction; inherited sample overlap/provenance unresolved; no automatic nominal change",
            "event_definition":"Common-valid candidate baseline; any Hcc/any Hbb per event; four disjoint states. Each event once, identified by sample+resolved file+entry offset; no event-number dedup across files.",
            "precision":"Exact weighted counts at executable cuts in evaluation. Calibration threshold resolution is the configured grid; ROC/AUC and displayed binned densities are grid approximations.",
            "legacy_grid_regression": "D0 at multiples of 0.001 in the fine grid reproduces the old executable scan on the same legacy-valid population; the historical cut is evaluated directly. Common-valid calibration can shift after Top/W input exclusions.",
            "regressed_mass":"Not included in this comparison payload; primary msoftdrop available.",
            "audit":audit,"plot_directory":str(out)}
    if meta["phase"]=="calibrate":
        write_json(summary/"x_discriminator_calibration.json",meta)
        hists,roc=histogram_curves(arrays,settings)
        result.update({"score_histograms":hists,"roc":roc,"threshold_grid":np.linspace(0,1,settings["grid_points"]).tolist()})
        rows=meta["cuts"]
        write_csv(tables/"x_discriminator_wp_comparison.csv",[c for c in rows if c["mode"]!="fixed_hcc"])
        write_csv(tables/"x_discriminator_fixed_hcc_comparison.csv",[c for c in rows if c["mode"]=="fixed_hcc"])
        if not args.skip_plots:plot_calibration(out,arrays,meta,settings,hists,roc)
    else:
        rows,events,migrations=evaluation_tables(arrays,meta,settings)
        result.update({"jet_comparison":rows,"event_comparison":events,"migration":migrations,
                       "migration_reference":"D0 at same mode/target/envelope when available; otherwise historical D0>=0.843",
                       "migration_states":["pass_to_pass","pass_to_fail","fail_to_pass","fail_to_fail"],
                       "term_migration_pairs":[["D0","D_Tqq"],["D_Tqq","D_Thad"],["D0","D_W"],["D_Thad","D_ThadW"],["D_ThadW","D_TallW"]],
                       "term_migration_common_threshold":settings["historical_threshold"],
                       "term_migration":arrays["term_migration"].tolist(),
                       "histogram_fields":FIELDS,"mass_edges":settings["mass_edges"],"pt_edges":settings["pt_edges"],
                       "mass_shapes":arrays["shape"].tolist(),"pt_statistics":arrays["pt"].tolist(),
                       "mass_bin_quality":binned_quality(arrays["shape"],settings["low_neff"]),
                       "pt_bin_quality":binned_quality(arrays["pt"],settings["low_neff"]),
                       "histogram_layout":"[baseline then cut_id+1, GROUPS, x-only/Hcc/Hbb, bins, raw/sumw/sumw2/signed]",
                       "histogram_groups":GROUPS,"pt_flows":"first bin underflow, last overflow; final edge belongs to overflow",
                       "mass_flows":"none: baseline already restricted to open (50,200) GeV",
                       "low_statistics_threshold":settings["low_neff"]})
        for filename,items in (("wp_comparison",[r for r in rows if r["mode"]!="fixed_hcc"]),
                               ("fixed_hcc_comparison",[r for r in rows if r["mode"]=="fixed_hcc"]),
                               ("event_comparison",events),("migration",migrations)):
            write_csv(tables/f"x_discriminator_{filename}.csv",items)
        if not args.skip_plots:plot_evaluation(out,arrays,meta,settings,rows)
        result["calibration_summary"]=str(args.topw_calibration)
    json.dumps(result,allow_nan=False)
    write_json(summary/"x_discriminator_comparison.json",result)
    lines=["Top/W denominator comparison: "+meta["phase"],json.dumps(FORMULAS),
           result["wp_method"],result["physical_prediction_limit"],result["event_definition"],
           "Regression: "+json.dumps(result["regression"]),"Audit notes:",*settings["audit_notes"],
           "score mode target envelope threshold achieved residual"]
    lines.extend(f"{c['score']} {c['mode']} {c['target']:.9g} {c['envelope']} {c['threshold']:.9g} {c['achieved']:.9g} {c['residual']:.9g}" for c in meta["cuts"])
    (summary/"x_discriminator_comparison.txt").write_text("\n".join(lines)+"\n")
    return {"outdir":str(root),"phase":meta["phase"],"files":len(meta["files"]),"summary":str(summary/"x_discriminator_comparison.json")}
