"""
Data loading utilities for each dataset used in the MINT experiments.

Each function returns a pandas DataFrame with one column per sensor/station,
plus a 'timestamps' column where applicable.
"""

import os
import calendar
import datetime
from datetime import datetime

import numpy as np
import pandas as pd
from pandas import read_csv, DataFrame
from scipy.io import loadmat


def load_taipeiMRT(data_path="./mrt_data"):
    """
    Load the Taipei MRT ridership dataset.
    Dataset available at: https://sites.google.com/view/gbatch
    """
    stationnames_path = os.path.join(data_path, "station_name_en.txt")
    stationnames = np.squeeze(pd.read_csv(stationnames_path, dtype=str, encoding='utf-8-sig', header=None).to_numpy())
    stations_enter = [station+" enter" for station in stationnames]
    stations_exit = [station+" exit" for station in stationnames]
    columns_all = np.concatenate((np.array(['yyyymm','day','hour']),np.array(stations_enter),np.array(stations_exit)))

    all_data_path = os.path.join(data_path, "all_data.mat")
    d = loadmat(all_data_path)
    d = d['data']

    # Parse time columns
    yyyymm = d[:, 0].astype(int)
    year = yyyymm // 100
    month = yyyymm % 100
    day = d[:, 1].astype(int)
    hour = d[:, 2].astype(int)

    # Convert to datetime
    timestamps = pd.to_datetime({
        'year': year,
        'month': month,
        'day': day,
        'hour': hour
    })

    timestamps += pd.to_timedelta((hour < 5).astype(int), unit="D")

    # Correct known timestamp anomalies in the source data
    timestamps.loc[1284] = timestamps.loc[1284].replace(minute=30, hour=4, day=1, month=1, year=2016)
    for i in range(8971, 8975):
        timestamps.loc[i] = timestamps.loc[i].replace(day=1, month=1, year=2017)

    timestamps = pd.Series(timestamps, name='timestamps')

    d = d.transpose()
    allstationdata = pd.DataFrame(d, columns_all)
    allstationdata = allstationdata.T
    allstationdata['timestamps'] = timestamps

    return allstationdata


def load_opsd_data(data_path="./opsd-time_series-2020-10-06"):
    """
    Load the Open Power System Data (OPSD) time series dataset.
    Dataset available at: https://data.open-power-system-data.org/time_series/
    """
    dataset = None
    print("Looking for files in:", data_path)
    for (root, dirs, files) in os.walk(data_path):
        for f in files:
            if "60min_singleindex.csv" in f:
                dataset = read_csv(os.path.join(data_path, f))
                break

    print("Loaded OPSD dataset with shape:", dataset.shape)

    # Select national load columns and rename to country names
    l = ['Austria', 'Cyprus', 'Germany', 'Denmark', 'Estonia', 'Spain',
         'Great Britain', 'United Kingdom', 'Greece', 'Croatia', 'Hungary',
         'Italy', 'Lithuania', 'Latvia', 'Norway', 'Portugal', 'Sweden', 'Slovakia']

    col_names = [
        'AT_load_actual_entsoe_transparency', 'CY_load_actual_entsoe_transparency',
        'DE_load_actual_entsoe_transparency', 'DK_load_actual_entsoe_transparency',
        'EE_load_actual_entsoe_transparency', 'ES_load_actual_entsoe_transparency',
        'GB_GBN_load_actual_entsoe_transparency', 'GB_UKM_load_actual_entsoe_transparency',
        'GR_load_actual_entsoe_transparency', 'HR_load_actual_entsoe_transparency',
        'HU_load_actual_entsoe_transparency', 'IT_load_actual_entsoe_transparency',
        'LT_load_actual_entsoe_transparency', 'LV_load_actual_entsoe_transparency',
        'NO_load_actual_entsoe_transparency', 'PT_load_actual_entsoe_transparency',
        'SE_load_actual_entsoe_transparency', 'SK_load_actual_entsoe_transparency'
    ]

    eighteen_countries = DataFrame()
    eighteen_countries['utc_timestamp'] = dataset['utc_timestamp']

    for lk_idx in range(len(col_names)):
        lk = col_names[lk_idx]
        ts = dataset[lk]
        ts = np.ma.masked_where(ts > 200000, ts)
        eighteen_countries[l[lk_idx]] = ts

    return eighteen_countries


def load_large_st_data(year=2019, data_path='./LargeST-main/data/ca/largest/'):
    """
    Load the LargeST California traffic flow dataset.
    Dataset available at: https://github.com/liuxu77/LargeST
    """
    year = str(year)

    ca_his = pd.read_hdf(os.path.join(data_path, f'ca_his_raw_{year}.h5'))
    ca_his = ca_his.astype(np.float32)

    # Resample to 15-minute intervals and fill missing values
    ca_his = (
        ca_his
        .groupby(pd.Grouper(freq="15T"))
        .mean()
        .astype(np.float32)
    )
    ca_his = ca_his.fillna(0).astype(np.float32)

    ca_his.to_hdf(os.path.join(data_path, 'ca_his_' + year + '.h5'), key='t', mode='w')
    df = pd.read_hdf(os.path.join(data_path, 'ca_his_' + year + '.h5'))

    return df


def load_electricity_data(data_path="./electricityloaddiagrams20112014/LD2011_2014.txt"):
    """
    Load the Electricity Load Diagrams 2011-2014 dataset.
    Dataset available at: https://archive.ics.uci.edu/dataset/321/electricityloaddiagrams20112014

    Returns the raw DataFrame with semicolon-separated values parsed.
    Note: comma-to-decimal conversion and unit scaling are handled by the caller.
    """
    df = pd.read_csv(data_path, sep=";")
    df.rename(columns={"Unnamed: 0": "Index"}, inplace=True)
    df.set_index("Index", inplace=True)
    return df
