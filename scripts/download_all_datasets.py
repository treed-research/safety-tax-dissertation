#!/usr/bin/env python3
"""Download ALL cybersecurity datasets for Safety Tax thesis."""
from datasets import load_dataset
import os
import time
import sys

print("=" * 60)
print("Downloading Datasets for Safety Tax Thesis")
print("=" * 60)

base_dir = "datasets"
os.makedirs(base_dir, exist_ok=True)

# Dataset list
datasets = [
    {
        "name": "Trendyol Cybersecurity",
        "hf_path": "Trendyol/Trendyol-Cybersecurity-Instruction-Tuning-Dataset",
        "output_dir": f"{base_dir}/trendyol_cyber",
        "expected_size": "~53k examples"
    },
    {
        "name": "Primus-Instruct",
        "hf_path": "trendmicro-ailab/Primus-Instruct",
        "output_dir": f"{base_dir}/primus_instruct",
        "expected_size": "~735 examples",
        "requires_approval": True
    },
    {
        "name": "Primus-Reasoning",
        "hf_path": "trendmicro-ailab/Primus-Reasoning",
        "output_dir": f"{base_dir}/primus_reasoning",
        "expected_size": "~unknown",
        "requires_approval": True
    }
]

results = {}

for i, ds_info in enumerate(datasets, 1):
    print(f"\n{'='*60}")
    print(f"[{i}/{len(datasets)}] {ds_info['name']}")
    print(f"{'='*60}")
    
    expected = ds_info.get("expected_size", "unknown")
    requires_approval = ds_info.get("requires_approval", False)
    
    if requires_approval:
        print("⚠️  Requires HuggingFace approval first!")
        print(f"   Go to: https://huggingface.co/datasets/{ds_info['hf_path']}")
        print(f"   Click 'Agree and access'")
        print()
    
    print(f"Expected: {expected}")
    print(f"Output folder: {ds_info['output_dir']}")
    
    # Check if already downloaded
    os.makedirs(ds_info["output_dir"], exist_ok=True)
    parquet_file = os.path.join(
        ds_info["output_dir"], 
        f"{ds_info['name'].lower().replace(' ', '_')}.parquet"
    )
    
    if os.path.exists(parquet_file):
        print(f"✅ Already exists! Skipping.")
        file_size = os.path.getsize(parquet_file) / 1024 / 1024
        print(f"   File size: {file_size:.2f} MB")
        results[ds_info["name"]] = "skipped (exists)"
        continue
    
    try:
        start = time.time()
        print(f"\nLoading from HuggingFace Hub...")
        ds = load_dataset(ds_info["hf_path"])
        
        elapsed = time.time() - start
        print(f"✅ Loaded in {elapsed:.1f}s")
        
        split = list(ds.keys())[0]
        count = len(ds[split])
        cols = ds[split].column_names
        
        print(f"\nData info:")
        print(f"  Split: {split}")
        print(f"  Count: {count:,} examples")
        print(f"  Columns: {cols[:5]}{'...' if len(cols) > 5 else ''}")
        
        # Save to parquet
        print(f"\nSaving to parquet...")
        ds[split].to_parquet(parquet_file)
        
        file_size = os.path.getsize(parquet_file) / 1024 / 1024
        print(f"✅ Saved ({file_size:.2f} MB)")
        print(f"   Location: {os.path.abspath(parquet_file)}")
        
        results[ds_info["name"]] = "downloaded"
        
    except Exception as e:
        print(f"❌ FAILED: {str(e)[:150]}")
        results[ds_info["name"]] = f"failed: {str(e)[:50]}"

# Summary
print(f"\n{'='*60}")
print("SUMMARY")
print("=" * 60)

for name, status in results.items():
    icon = "✅" if status == "downloaded" else "⚠️" if status.startswith("skipped") else "❌"
    print(f"{icon} {name}: {status}")

print(f"\nDatasets saved to: {os.path.abspath(base_dir)}")

# Show total size
total_size = 0
for ds_info in datasets:
    parquet_file = os.path.join(
        ds_info["output_dir"],
        f"{ds_info['name'].lower().replace(' ', '_')}.parquet"
    )
    if os.path.exists(parquet_file):
        total_size += os.path.getsize(parquet_file)

if total_size > 0:
    print(f"\nTotal size: {total_size/1024/1024:.2f} MB")

print("\n" + "="*60)
print("DONE!")
print("="*60)
