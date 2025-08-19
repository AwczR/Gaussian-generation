#
# 文件: generate_gaussian_metadata.py (更新以保存min和max)
#
import argparse
import json
import pathlib
import pandas as pd
import torch
import math

def compute_metadata_per_file(json_path):
    # ... (这部分逻辑可以保持不变，主要是为了生成metadata.csv)
    with open(json_path, "r") as f: data = json.load(f)
    n = len(data); 
    if n == 0: return None, None
    all_gaussians_in_file = []
    for g in data:
        theta = g["theta"]
        all_gaussians_in_file.append([g["mu_x"], g["mu_y"], g["sigma_x"], g["sigma_y"], math.sin(theta), math.cos(theta), g["amp"][0], g["amp"][1], g["amp"][2]])
    
    # ... (生成meta字典的逻辑可以保持，这里省略)
    meta = {"abs_path": str(json_path.resolve()), "filename": json_path.name, "num_gaussians": n}
    return meta, all_gaussians_in_file

def main():
    parser = argparse.ArgumentParser(description="生成高斯序列的metadata和min/max统计数据")
    parser.add_argument("input_dir", help="包含JSON文件的目录")
    parser.add_argument("-o", "--output", default="gaussian_metadata.csv", help="metadata输出路径")
    parser.add_argument("--stats_output", default="gaussian_stats.pt", help="全局min和max的输出路径")
    args = parser.parse_args()

    root_dir = pathlib.Path(args.input_dir).expanduser().resolve()
    json_files = sorted(root_dir.rglob("*.json"))
    print(f"找到 {len(json_files)} 个 JSON 文件，开始生成...")

    records, all_gaussians = [], []
    for p in json_files:
        meta, gaussians_in_file = compute_metadata_per_file(p)
        if meta:
            records.append(meta); all_gaussians.extend(gaussians_in_file)
    
    df = pd.DataFrame.from_records(records)
    df.to_csv(args.output, index=False)
    print(f"metadata 已保存至: {args.output}")

    if all_gaussians:
        all_gaussians_tensor = torch.tensor(all_gaussians, dtype=torch.float32)
        
        # [修改] 计算min和max
        mins = all_gaussians_tensor.min(dim=0).values
        maxs = all_gaussians_tensor.max(dim=0).values
        
        stats_dict = {"mins": mins, "maxs": maxs}
        torch.save(stats_dict, args.stats_output)
        print(f"全局统计数据 (min/max) 已保存至: {args.stats_output}")
        print("Mins:", mins.tolist())
        print("Maxs: ", maxs.tolist())

if __name__ == "__main__":
    main()