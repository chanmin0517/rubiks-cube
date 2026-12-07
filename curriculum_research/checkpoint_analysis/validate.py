"""Validate measured rollout files against canonical scalar Greedy on fixed probes."""
import argparse
import gzip
import json
from pathlib import Path
import numpy as np
import torch
from lab.common import load_config, suite_path, file_hash
from lab.prepare import read_suite
from lab.dqn import QNetwork
from diagnostics.common import write_json
from .fast_eval import evaluate_cases
from .report import read_results


def validate(inputs,output,cfg):
    results,dirs,inventory,manifests=read_results(inputs)
    suite=read_suite(suite_path(cfg,"test"))
    counts={};cases=[]
    for case in suite["cases"]:
        key=(case["kind"],case["depth"])
        if counts.get(key,0)<2:
            cases.append(case);counts[key]=counts.get(key,0)+1
    selected={c["id"] for c in cases}
    torch.set_num_threads(cfg["torch_threads"])
    checks=[]
    fields=("success","solution_moves","actions_taken","state_revisits","immediate_inverses","repeated_actions","timeout","actions")
    for index,(key,record) in enumerate(sorted(results.items()),1):
        data=torch.load(record["checkpoint"],map_location="cpu",weights_only=True)
        model=QNetwork(cfg["hidden_sizes"]);model.load_state_dict(data["model"]);model.eval()
        del data
        reference,_=evaluate_cases(model,cases,cfg["eval_max_steps"],backend="scalar")
        by_id={r["id"]:r for r in reference}
        measured={}
        with gzip.open(dirs[key]/"cases.jsonl.gz","rt",encoding="utf-8") as handle:
            for line in handle:
                row=json.loads(line)
                if row["id"] in selected:measured[row["id"]]=row
        mismatches=[case_id for case_id in selected if case_id not in measured or
                    any(measured[case_id][field]!=by_id[case_id][field] for field in fields)]
        checks.append({"method":key[0],"seed":key[1],"step":key[2],"canonical_scalar_cases":len(reference),
                       "mismatches":mismatches,"checkpoint_unchanged":file_hash(record["checkpoint"])==record["checkpoint_sha256"],
                       "evaluation_parameter_hash_unchanged":record["parameter_sha256"]==record["parameter_hash_after"]})
        if index%10==0:print(f"Validated {index}/{len(results)} model traces",flush=True)
    aliases=[]
    # Include latest aliases and original archives in the read-only integrity audit.
    for source in map(Path,inputs):
        import csv
        with (source/"checkpoint_inventory.csv").open(encoding="utf-8-sig",newline="") as handle:
            for row in csv.DictReader(handle):
                if row["checkpoint"] not in {r["checkpoint"] for r in aliases}:
                    aliases.append({"checkpoint":row["checkpoint"],"unchanged":file_hash(row["checkpoint"])==row["checkpoint_sha256"]})
    failed=any(r["mismatches"] or not r["checkpoint_unchanged"] or not r["evaluation_parameter_hash_unchanged"] for r in checks) or any(not r["unchanged"] for r in aliases)
    out=Path(output).resolve();out.mkdir(parents=True,exist_ok=False)
    write_json(out/"validation.json",{"schema":1,"all_passed":not failed,"model_count":len(checks),
               "cases_per_model":len(cases),"selection":"first two stored ids per kind/depth, selected before viewing outcomes",
               "trace_fields":list(fields),"model_checks":checks,"file_checks":aliases,
               "training_started":False,"weights_updated":False,
               "limitation":"complete final-case equality plus scalar intermediate probes; batched numeric equivalence is not a formal proof for every intermediate forward pass"})
    if failed:raise AssertionError("Validation failed; inspect validation.json before reporting")
    print(f"Validation passed: {len(checks)} models x {len(cases)} canonical cases; {len(aliases)} checkpoint files unchanged",flush=True)


def main():
    parser=argparse.ArgumentParser();parser.add_argument("--inputs",nargs="+",required=True)
    parser.add_argument("--output",required=True);parser.add_argument("--config",default="config.yaml")
    args=parser.parse_args();validate(args.inputs,args.output,load_config(args.config))


if __name__=="__main__":main()
