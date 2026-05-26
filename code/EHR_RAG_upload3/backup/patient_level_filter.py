#!/usr/bin/env python3
from __future__ import annotations
import argparse
from pathlib import Path
import pandas as pd

def parse_args():
    p=argparse.ArgumentParser(); p.add_argument('--input', type=Path, required=True); p.add_argument('--output', type=Path, required=True); return p.parse_args()

def main():
    args=parse_args(); df=pd.read_parquet(args.input); df=df.sort_values(['patient_id','task_name','prediction_time']); out=df.groupby(['patient_id','task_name'], as_index=False).tail(1); args.output.parent.mkdir(parents=True, exist_ok=True); out.to_parquet(args.output, index=False)
if __name__=='__main__': main()
