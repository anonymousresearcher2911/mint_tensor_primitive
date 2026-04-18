"""
Co-clustering experiment on the LargeST (California traffic) dataset.

To run this script:
  1. Follow the setup instructions at https://github.com/liuxu77/LargeST
  2. Place the LargeST-main folder as a top-level subfolder in datasets_and_dataloaders/
     so that ca_his_raw_2019.h5 is at:
     datasets_and_dataloaders/LargeST-main/data/ca/largest/ca_his_raw_2019.h5
  3. Run: python large_st_test.py
"""

import os
import sys
import random

import numpy as np
import pandas as pd
import pyscamp

random.seed(42)
np.random.seed(42)

current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(current_dir)
parent_dir = os.path.dirname(current_dir)
sys.path.append(parent_dir)

from datasets_and_dataloaders.dataloader import load_large_st_data
from co_clustering_experiment import co_clustering_experiment


if __name__ == '__main__':
    print("Initiating LargeST experiment...")
    base_dir = os.path.dirname(os.path.abspath(__file__))
    data_path = os.path.join(base_dir, 'datasets_and_dataloaders', 'LargeST-main', 'data', 'ca', 'largest')
    subsequenceLength = 95

    df = load_large_st_data(2019, data_path)
    print(df)

    col_list = df.columns.tolist()
    print(f"Total sensors: {len(col_list)}")
    exclude = []

    # Exclude sensors with NaNs in their raw series or in their Mplot
    print("Filtering sensors...")
    for idx, sensor_name in enumerate(col_list):
        series = df[sensor_name].to_numpy().astype(np.float32)
        if np.isnan(series).any():
            exclude.append(idx)
            print(sensor_name + " excluded due to NaNs in SEQUENCE")
            continue
        mplot = pyscamp.abjoin_matrix(
            series, series, subsequenceLength,
            mheight=365, mwidth=365, threshold=-1
        )
        if np.isnan(mplot).any():
            print(sensor_name + " excluded due to NaNs in MPLOT")
            exclude.append(idx)

    print(f"Excluding {len(exclude)} sensors out of {len(col_list)} total sensors.")

    col_list = [col for i, col in enumerate(col_list) if i not in exclude]

    # Remove additional sensors known to produce NaN Mplots
    for sensor_id in ("1123069", "1116593", "1116594"):
        if sensor_id in col_list:
            col_list.remove(sensor_id)

    print(f"Final sensor count: {len(col_list)}")

    h1, h2, h3, h4, hlast, hAll = co_clustering_experiment(
        df,
        col_list,
        subsequenceLength,
        365,
        56,
        0.15,
        sensor_side_mat="C",
        s=6,
        dataframe_name="LargeST Full",
        num_trials=50,
        diff_sample=True,
        sample_size=100
    )

    print("RESULTS")
    print(f"Hypothesis 1 Frequency: {h1}")
    print(f"Hypothesis 2 Frequency: {h2}")
    print(f"Hypothesis 3 Frequency: {h3}")
    print(f"Hypothesis 4 Frequency: {h4}")
    print(f"Last Three Hypotheses Frequency: {hlast}")
    print(f"All Hypotheses Frequency: {hAll}")
