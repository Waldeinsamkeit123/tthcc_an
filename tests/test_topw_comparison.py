from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import awkward as ak
import numpy as np
import uproot

from tthcc_an.boosted_higgs_tagger_study.cli import parse_args, add_truth_and_scores
from tthcc_an.boosted_higgs_tagger_study.config import load_boosted_config_payload, sample_file_patterns
from tthcc_an.boosted_higgs_tagger_study.definitions import COUNT_FIELDS
from tthcc_an.boosted_higgs_tagger_study.topw_comparison import (
    BRANCHES, RAW_NAMES, SCORES, PURE, NONHIGGS, accumulate, new_arrays,
    score_values, select_cuts, save_payload, load_payloads,
)
from tthcc_an.boosted_higgs_tagger_study.topw_workflow import run_topw
from scripts import submit_boosted_higgs_tagger_condor as condor

REPO=Path(__file__).resolve().parents[1]
CONFIG=REPO/"config/boosted_higgs_tagger_study/boosted_higgs_tagger_2024_topw_comparison_v1.json"


class TopWTest(unittest.TestCase):
    def setUp(self):
        self.tmp=TemporaryDirectory();self.addCleanup(self.tmp.cleanup);self.root=Path(self.tmp.name)
        self.settings=load_boosted_config_payload(CONFIG)["study"]["topw_comparison"]
        self.settings={**self.settings,"grid_points":1001,"score_bins":10}

    def raw(self):
        p={n:np.array([.1,.2,.3,.4,.5,0],dtype=np.float32) for n in RAW_NAMES}
        p["Xcc"]=np.array([.2,.05,.1,.1,.3,0],dtype=np.float32)
        p["QCD"]=np.array([.01,.4,.3,.001,.1,.5],dtype=np.float32)
        return p

    def test_formulas_inequalities_and_zero_denominators(self):
        p=self.raw();scores,y,valid,failures,sv=score_values(p)
        h=p["Xbb"]+p["Xcc"];q=p["QCD"]
        np.testing.assert_allclose(scores["D_ThadW"],h/(h+q+p["TopbWqq"]+p["TopbWq"]+p["Xcs"]+p["Xqq"]),rtol=2e-7)
        for a,b in [("D_ThadW","D_Thad"),("D_Thad","D_Tqq"),("D_Tqq","D0"),("D_ThadW","D_W"),("D_W","D0"),("D_TallW","D_ThadW")]:
            self.assertTrue(np.all(scores[a]<=scores[b]+1e-7))
        self.assertEqual(scores["D0"][-1],0);self.assertTrue(sv[-1]);self.assertFalse(valid[-1]);self.assertTrue(np.isnan(y[-1]))
        p["QCD"][-1]=0
        self.assertTrue(np.isnan(score_values(p)[0]["D0"][-1]))
        p=self.raw();p["Xqq"][0]=1.31;p["TopbWq"][1]=-1;p["Xcs"][2]=np.nan
        _,_,v,f,_=score_values(p)
        self.assertFalse(v[:3].any());self.assertTrue(f["Xqq:above_one"][0])
        p.pop("TopbWmv")
        with self.assertRaisesRegex(KeyError,"TopbWmv"):score_values(p)
        self.assertFalse(any("vsQCD" in b or "massCorr" in b for b in BRANCHES.values()))
        p=self.raw();expected=score_values(p)[0]
        p.update({"WvsQCD":np.full(6,999.),"withMassTopvsQCD":np.full(6,999.),"massCorrGeneric":np.full(6,999.)})
        for name,score in score_values(p)[0].items():np.testing.assert_array_equal(score,expected[name])

    def test_old_payload_cannot_reconstruct_new_scores(self):
        path=self.root/"old.npz";np.savez(path,hist_edges=[0.,1.])
        with self.assertRaisesRegex(ValueError,"legacy NPZ"):load_payloads([path])

    def data(self):
        p=self.raw()
        return {"raw":p,"truth":np.array([PURE[0],PURE[1],NONHIGGS[0],PURE[0],NONHIGGS[-1],NONHIGGS[-1]]),
                "process":"ttHcc","weight":np.array([1.,1.,2.,3.,3.,1.]),"signed":np.array([-1.,-1.,2.,3.,3.,1.]),
                "event":np.array([0,0,1,2,2,3]),"event_weight":np.array([1.,2.,3.,1.]),"event_signed":np.array([-1.,2.,3.,1.]),
                "mass":np.array([90.,100.,125.,160.,180.,170.]),"pt":np.array([300.,400.,500.,600.,700.,800.])}

    def test_legacy_D0_and_common_population(self):
        d=self.data();a=new_arrays(self.settings,"calibrate",[])
        accumulate(a,self.settings,"calibrate",[],d)
        old={"pt":d["pt"],**{"globalParT3_"+k:v for k,v in d["raw"].items()},**{f:np.zeros(6,dtype=int) for f in COUNT_FIELDS}}
        add_truth_and_scores(old)
        valid=np.isfinite(score_values(d["raw"])[1])
        selected=valid & (old["gpart_higgs_vs_qcd"].astype(float)>=.843)
        self.assertAlmostEqual(a["historical"][:8,0,1].sum(),d["weight"][selected].sum())
        self.assertEqual(a["population"][:8,0].sum(),5)
        np.testing.assert_allclose(a["historical"],a["legacy_baseline"])
        d["raw"]["Xqq"][0]=1.1;b=new_arrays(self.settings,"calibrate",[])
        accumulate(b,self.settings,"calibrate",[],d)
        self.assertEqual(b["legacy_population"][:8,0].sum()-b["population"][:8,0].sum(),1)

    def test_tqq_correlation_uses_paired_jets_and_common_validity(self):
        d=self.data();d["raw"]["Xqq"][0]=1.1
        a=new_arrays(self.settings,"correlate-tqq",[])
        accumulate(a,self.settings,"correlate-tqq",[],d)
        scores,_,valid,_,_=score_values(d["raw"])
        for i,truths in enumerate(([PURE[0]],[PURE[1]],NONHIGGS)):
            keep=valid & np.isin(d["truth"],truths)
            expected=np.histogram2d(scores["D0"][keep],scores["D_Tqq"][keep],
                                    bins=10,range=[[0,1],[0,1]],weights=d["weight"][keep])[0]
            np.testing.assert_allclose(a["correlation_tqq"][i,:,:,1],expected)
        self.assertNotIn("event",a)
        self.assertNotIn("shape",a)

    def test_tqq_contour_uses_y_and_counts_regions_before_binning(self):
        d = self.data()
        scores, y, valid, *_ = score_values(d["raw"])
        # This Hcc jet sits exactly on both cuts.
        cut = float(scores["D_Tqq"][3])
        self.assertEqual(y[3], np.float32(.80))
        cuts = [{"mode": "fixed_mistag", "score": "D_Tqq", "target": .02, "threshold": cut}]
        arrays = new_arrays(self.settings, "contour-tqq", cuts)
        accumulate(arrays, self.settings, "contour-tqq", cuts, d)
        edges = np.linspace(0, 1, 151)
        for i, truth in enumerate(([PURE[1]], [PURE[0]], NONHIGGS)):
            keep = valid & np.isin(d["truth"], truth)
            x = scores["D_Tqq"][keep].astype(float)
            weights = d["weight"][keep]
            expected, *_ = np.histogram2d(x, y[keep], bins=(edges, edges), weights=weights)
            np.testing.assert_array_equal(arrays["tqq_xy"][i], expected)
            tagged = x >= cut
            hcc = y[keep] <= .80
            np.testing.assert_array_equal(arrays["tqq_regions"][i], [
                weights[~tagged].sum(), weights[tagged & hcc].sum(), weights[tagged & ~hcc].sum()
            ])

    def test_ties_grid_executable_cuts_and_matched_envelopes(self):
        a=new_arrays(self.settings,"calibrate",[]);d=self.data()
        accumulate(a,self.settings,"calibrate",[],d)
        cuts=select_cuts(a,self.settings)
        scores,y,valid,_,_=score_values(d["raw"])
        for cut in cuts:
            mask=(d["truth"]==PURE[0]) & (y<=.8) if cut["mode"]=="fixed_hcc" else np.isin(d["truth"],NONHIGGS)
            denom=d["weight"][valid & ((d["truth"]==PURE[0]) if cut["mode"]=="fixed_hcc" else mask)].sum()
            keep=valid & mask & (scores[cut["score"]].astype(float)>=cut["threshold"])
            self.assertAlmostEqual(d["weight"][keep].sum()/denom,cut["achieved"])
            if cut["envelope"]=="lower":self.assertLessEqual(cut["achieved"],cut["target"]+1e-12)
            if cut["envelope"]=="upper":self.assertGreaterEqual(cut["achieved"],cut["target"]-1e-12)

    def test_event_four_states_once_and_y_boundary(self):
        d=self.data()
        # Same event passes both regions, and two files can reuse these local IDs safely.
        d["raw"]["Xbb"]=np.array([.8,.9,.1,.8,.1,0],dtype=np.float32)
        d["raw"]["Xcc"]=np.array([.2,.01,.5,.2,.5,0],dtype=np.float32)
        cuts=[{"score":"D0","threshold":.5,"mode":"fixed_mistag","target":.02,"envelope":"lower"}]
        a=new_arrays(self.settings,"evaluate",cuts);accumulate(a,self.settings,"evaluate",cuts,d)
        # H=0 candidate is excluded from the common event baseline.
        self.assertEqual(a["event_baseline"].sum(axis=0)[0],3)
        np.testing.assert_allclose(a["event"].sum(axis=1)[0].sum(axis=0),a["event_baseline"].sum(axis=0))
        pi=0
        self.assertEqual(a["event"][0,pi,2,0],1)
        self.assertEqual(a["event"][0,pi,2,1],1)
        self.assertEqual(a["event"][0,pi,2,2],1)
        self.assertEqual(a["event"][0,pi,2,3],-1)
        self.assertEqual(a["historical"][:8,1,0].sum()+a["historical"][:8,2,0].sum(),a["historical"][:8,0,0].sum())

    def fixture_config(self):
        payload=load_boosted_config_payload(CONFIG)
        sums=self.root/"sum.json";xs=self.root/"xs.json"
        samples=[]
        for name,process in [("signal","ttHcc"),("background","qcd")]:
            files=[]
            for i in range(2):
                path=self.root/f"{name}_{i}.root";files.append(str(path))
                p=self.raw()
                fields={"FatJet_"+f:ak.Array([[0,0],[0],[0,0],[0]]) for f in COUNT_FIELDS}
                fields["FatJet_n_hcc"]=ak.Array([[2,0],[0],[2,0],[0]]) if name=="signal" else ak.Array([[0,0],[0],[0,0],[0]])
                fields["FatJet_n_hbb"]=ak.Array([[0,2],[0],[0,0],[0]]) if name=="signal" else ak.Array([[0,0],[0],[0,0],[0]])
                for n,b in BRANCHES.items():fields[b]=ak.unflatten(p[n],[2,1,2,1])
                fields.update({"FatJet_pt":ak.Array([[300.,400.],[500.],[600.,700.],[800.]]),"FatJet_eta":ak.Array([[0.,1.],[2.],[0.,-1.],[2.]]),
                               "FatJet_msoftdrop":ak.Array([[90.,100.],[125.],[160.,180.],[170.]]),"weight":np.array([-1.,2.,3.,1.])})
                with uproot.recreate(path) as f:
                    f["Cutnames"]=str(["BeforeCuts","HasBoostObjects"]);f["Events"]=fields
            samples.append({"name":name,"dataset":name,"process":process,"files":files})
        sums.write_text(json.dumps({s["name"]:10 for s in samples}));xs.write_text("# cross sections in fb\n"+json.dumps({s["name"]:2 for s in samples}))
        payload["samples"]=samples;payload["normalization"]={"gen_sumw_file":str(sums),"xsec_file":str(xs),"lumi_fb":5}
        payload["study"].pop("sample_file_pattern",None)
        payload["study"]["topw_comparison"]=self.settings
        payload["study"]["outdir"]=str(self.root/"output")
        path=self.root/"config.json";path.write_text(json.dumps(payload));return path,payload

    def run_args(self,path,*tail):
        with patch("sys.argv",["study","--config",str(path),"--skip-plots",*tail]):args=parse_args()
        args.outdir=str(self.root/"output")
        return run_topw(args)

    def test_missing_root_branch_writes_audit_before_stopping(self):
        path,payload=self.fixture_config()
        with uproot.open(payload["samples"][0]["files"][0]) as source:
            arrays=source["Events"].arrays(library="ak")
        bad=self.root/"missing.root"
        with uproot.recreate(bad) as target:
            target["Events"]={n:arrays[n] for n in arrays.fields if n!="FatJet_globalParT3_Xcs"}
        payload["samples"]=[{**payload["samples"][0],"files":[str(bad)]}]
        path.write_text(json.dumps(payload))
        with self.assertRaisesRegex(KeyError,"Xcs"):self.run_args(path)
        audit=json.loads((self.root/"output/summaries/x_discriminator_branch_audit.json").read_text())
        self.assertEqual(audit["directly_affected_scores"],["D_W","D_ThadW","D_TallW"])
        self.assertTrue(audit["common_valid_comparison_blocked"])

    def test_condor_template_expands_once_then_preserves_chunk_subsets(self):
        path,payload=self.fixture_config()
        payload["samples"]=payload["samples"][:1]
        payload["study"].update({"input_location":str(self.root),"sample_file_pattern":"{input_location}/{name}/*.root"})
        path.write_text(json.dumps(payload))
        config_dir=self.root/"chunks";config_dir.mkdir()
        files=payload["samples"][0]["files"]
        with patch.object(condor,"_expand_file_patterns",return_value=files) as expand:
            jobs=condor.build_chunk_manifests(path,config_dir,self.root/"chunk_outputs",1)
        self.assertEqual(len(jobs),2)
        self.assertEqual(expand.call_args.args[0],[str(self.root)+"/signal/*.root"])
        for i,job in enumerate(jobs):
            chunk=json.loads(Path(job["chunk_config"]).read_text())
            self.assertNotIn("sample_file_pattern",chunk["study"])
            self.assertEqual(chunk["samples"][0]["files"],[files[i]])

    def test_direct_chunk_merge_evaluation_plot_only_and_isolation(self):
        path,payload=self.fixture_config()
        self.run_args(path)
        cal=self.root/"output/summaries/x_discriminator_calibration.json"
        direct_meta,direct=load_payloads([self.root/"output/calibration_input.npz"])
        chunks=[]
        for i,sample in enumerate(payload["samples"]):
            p=deepcopy(payload);p["samples"]=[sample];cp=self.root/f"c{i}.json";cp.write_text(json.dumps(p))
            chunk=self.root/f"c{i}.npz";self.run_args(cp,"--export-chunk",str(chunk));chunks.append(str(chunk))
        merged_meta,merged=load_payloads(chunks)
        for key in direct:np.testing.assert_allclose(direct[key],merged[key],rtol=1e-12,atol=1e-12)
        self.run_args(path,"--merge-chunks",*chunks)
        self.run_args(path,"--topw-phase","evaluate","--topw-calibration",str(cal))
        _,expected=load_payloads([self.root/"output/plot_input.npz"])
        ec=[]
        for i in range(2):
            chunk=self.root/f"e{i}.npz";self.run_args(self.root/f"c{i}.json","--topw-phase","evaluate","--topw-calibration",str(cal),"--export-chunk",str(chunk));ec.append(str(chunk))
        self.run_args(path,"--topw-phase","evaluate","--topw-calibration",str(cal),"--merge-chunks",*ec)
        _,actual=load_payloads([self.root/"output/plot_input.npz"])
        for key in expected:np.testing.assert_allclose(expected[key],actual[key],rtol=1e-12,atol=1e-12)
        with patch("uproot.open",side_effect=AssertionError("plot-only must not open ROOT")),patch("glob.glob",wraps=__import__('glob').glob):
            self.run_args(path,"--plot-only","--plot-input",str(self.root/"output/plot_input.npz"),"--topw-calibration",str(cal))
        with self.assertRaisesRegex(ValueError,"Duplicate"):load_payloads([chunks[0],chunks[0]])
        bad={**merged_meta,"definition_hash":"wrong"};save_payload(self.root/"bad.npz",bad,merged)
        with self.assertRaisesRegex(ValueError,"Incompatible"):load_payloads([chunks[0],self.root/"bad.npz"])
        with self.assertRaisesRegex(ValueError,"population differs"):
            self.run_args(path,"--topw-calibration",str(cal),"--merge-chunks",ec[0])
        for name in ["wp_comparison","fixed_hcc_comparison","event_comparison","migration"]:
            self.assertTrue((self.root/f"output/tables/x_discriminator_{name}.csv").exists())
        ref=load_boosted_config_payload(REPO/"config/boosted_higgs_tagger_study/boosted_higgs_tagger_2024_v3_nonhiggs_wp.json")
        new=load_boosted_config_payload(CONFIG)
        self.assertEqual(ref["samples"],new["samples"])
        for key in ("lumi_fb","xsec_file"):
            self.assertEqual(ref["normalization"][key],new["normalization"][key])
        self.assertIn("/FatJet_Tagging/",new["normalization"]["gen_sumw_file"])
        self.assertEqual(sample_file_patterns(new["samples"][0],new["study"]),
                         [new["study"]["input_location"]+"/"+new["samples"][0]["name"]+"/*.root"])
        self.assertNotEqual(ref["study"]["outdir"],new["study"]["outdir"])

    def test_correlation_supplement_and_read_only_plotting(self):
        path,payload=self.fixture_config();self.run_args(path)
        out=self.root/"output";cal=out/"summaries/x_discriminator_calibration.json"
        self.run_args(path,"--topw-phase","evaluate","--topw-calibration",str(cal))
        meta,arrays=load_payloads([out/"plot_input.npz"])
        expected=arrays.pop("correlation_tqq")
        save_payload(out/"plot_input.npz",meta,arrays)  # Existing production cache schema.
        tracked=[out/"plot_input.npz",out/"calibration_input.npz",*list((out/"summaries").glob("*")),*list((out/"tables").glob("*"))]
        before={p:p.read_bytes() for p in tracked}
        chunks=[]
        for i,sample in enumerate(payload["samples"]):
            p=deepcopy(payload);p["samples"]=[sample];cp=self.root/f"pair{i}.json";cp.write_text(json.dumps(p))
            chunk=self.root/f"pair{i}.npz";chunks.append(str(chunk))
            self.run_args(cp,"--topw-phase","correlate-tqq","--topw-calibration",str(cal),"--export-chunk",str(chunk))
        with self.assertRaisesRegex(ValueError,"population differs"):
            self.run_args(path,"--topw-calibration",str(cal),"--merge-chunks",chunks[0])
        self.run_args(path,"--topw-calibration",str(cal),"--merge-chunks",*chunks)
        paired,extra=load_payloads([out/"correlation_tqq_input.npz"])
        np.testing.assert_allclose(extra["correlation_tqq"],expected)
        with patch("uproot.open",side_effect=AssertionError("cached redraw opened ROOT")):
            for name in ("calibration_input.npz","plot_input.npz","correlation_tqq_input.npz"):
                self.run_args(path,"--plot-only","--plot-input",str(out/name),"--topw-calibration",str(cal))
        self.assertEqual(before,{p:p.read_bytes() for p in tracked})
        paired["calibration_hash"]="wrong";save_payload(out/"correlation_tqq_input.npz",paired,extra)
        with self.assertRaisesRegex(ValueError,"supplement differs"):
            self.run_args(path,"--plot-only","--plot-input",str(out/"plot_input.npz"),"--topw-calibration",str(cal))

    def test_plot_labels_auc_and_tqq_outputs(self):
        import matplotlib.pyplot as plt
        from tthcc_an.boosted_higgs_tagger_study import topw_reporting as reporting
        d=self.data();a=new_arrays(self.settings,"calibrate",[])
        accumulate(a,self.settings,"calibrate",[],d);cuts=select_cuts(a,self.settings)
        meta={"cuts":cuts};hists,roc=reporting.histogram_curves(a,self.settings)
        captured={}
        def capture(fig,path):
            texts=[t.get_text() for ax in fig.axes for t in ax.texts]
            self.assertFalse(any("Simulation Simulation" in t for t in texts))
            self.assertEqual(sum(t.count("Simulation") for t in texts),1)
            captured[path.name]=[line.get_label() for line in fig.axes[0].lines]
            plt.close(fig)
        with patch.object(reporting,"savefig",side_effect=capture):
            reporting.plot_calibration(self.root,a,meta,self.settings,{},roc)
            e=new_arrays(self.settings,"evaluate",cuts);accumulate(e,self.settings,"evaluate",cuts,d)
            rows,_,_=reporting.evaluation_tables(e,meta,self.settings)
            reporting.plot_evaluation(self.root,e,meta,self.settings,rows)
        for name in SCORES:
            self.assertIn(f"{name} (AUC ≈ {roc['hcc_pure'][name]['AUC_grid_approximation']:.4f})",captured['roc__hcc_pure.png'])
        for name in ("correlation__D0__D_Tqq__hbb_pure.png","migration__D0__D_Tqq__0.02.png",
                     "mass_sculpting__hbb_pure__Hbb__D0__D_Tqq.png","pt_dependence__hbb_pure__D0__D_Tqq.png"):
            self.assertIn(name,captured)


if __name__=="__main__":unittest.main()
