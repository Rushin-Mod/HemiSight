"""Headless smoke test: python tests/run_cli.py <scan> <src_dir> <engine> <baseline_dir> <work_dir>"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import pipeline
scan, src, eng, base, work = sys.argv[1:6]
cfg = pipeline.default_config()
cfg.update(src_dir=src, engine_path=eng, baseline_dir=base, work_dir=work, demographics_csv="", use_n4=True)
print(pipeline.Pipeline(cfg, stage=lambda k, st: print("==", k, st)).run(scan, pipeline.guess_pid(scan)))
