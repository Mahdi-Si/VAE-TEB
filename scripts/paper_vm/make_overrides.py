"""Write a main-eval override delta for one shard folder: the committed eval_overrides.yaml with the test shards, the
training stats and an oracle cache cap set (nothing else changed).
Run: python scripts/paper_vm/make_overrides.py --test-dir DATA/test --stats STATS --out overrides.yaml [--oracle-cap 16384]
"""
import argparse, glob, os
import yaml

p = argparse.ArgumentParser()
p.add_argument("--test-dir", required=True); p.add_argument("--stats", required=True); p.add_argument("--out", required=True)
p.add_argument("--oracle-cap", type=int, default=16384,
               help="eval_config.caps.oracle: segments cached for the sufficiency probe (~0.25 MB of host RAM each); 0 = no cap")
p.add_argument("--batch-size", type=int, default=32)
p.add_argument("--max-hours", type=float, help="eval_config.max_hours_before_delivery (time-axis analyses only)")
a = p.parse_args()
d = yaml.safe_load(open("teb_vae/lag_attn_transformer_cfs/eval/configs/eval_overrides.yaml"))
d["dataset_config"]["vae_test_datasets"] = sorted(os.path.abspath(x) for x in glob.glob(os.path.join(a.test_dir, "*.hdf5")))
assert d["dataset_config"]["vae_test_datasets"], f"no shards in {a.test_dir}"
d["dataset_config"]["stat_path"] = os.path.abspath(a.stats)
d["general_config"]["batch_size"]["test"] = a.batch_size
if a.max_hours:
    d["eval_config"]["max_hours_before_delivery"] = a.max_hours
if a.oracle_cap:
    d["eval_config"]["caps"]["oracle"] = a.oracle_cap
yaml.safe_dump(d, open(a.out, "w"), sort_keys=False)
print(a.out, len(d["dataset_config"]["vae_test_datasets"]), "shards")
