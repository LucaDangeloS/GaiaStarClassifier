#!/usr/bin/python3
import csv
import threading
import pandas as pd
import sys
import os
import concurrent
from tqdm import tqdm
from pandas import DataFrame

DATASET_DIR = '/mnt/2AB22067B2203A29/dataset/'
LITERATURE_DIR = f'{DATASET_DIR}literature/'
RVS_DIR = f'{DATASET_DIR}RVS/csv/'
MATCHED_DIR = f'{DATASET_DIR}matched/'

LIT_FILE = 'All_surveys_selection_202011_APOGEEDR17'

lock = threading.Lock()


# Read data from csv
def load_data(dir, filename):
    try:
        data = pd.read_csv(f'{dir}{filename}', comment='#', on_bad_lines='skip')
    except Exception as e:
        data = pd.read_csv(f'{dir}{filename}', comment='#', engine='python', on_bad_lines='skip')

    data['source_id'] = data['source_id'].apply(lambda x: x if pd.isnull(x) else str(int(x)))
    return data

# Read data from hdf5
def get_hdf_file_keys(dir, filename):
    hdf = pd.HDFStore(f'{dir}{filename}')
    return (hdf, hdf.keys())

# lit_data, keys = get_hdf_file_keys(LITERATURE_DIR, f'{LIT_FILE}.h5')
# lit_data = lit_data.get(keys[1])


def cross_match_w_filename(data: DataFrame, rvs_dir: str, rvs_file: str):
    rvs = load_data(rvs_dir, rvs_file)
    return cross_match(data, rvs)

def cross_match(data: DataFrame, rvs: DataFrame):
    # Cross match with RVS
    common = ['source_id']
    
    # Merge data and just keep the renamed fields from each dataframe
    return pd.merge(data, rvs, sort=True, on=common, how='inner', suffixes=('_lit', '_rvs'))

# Data cross-match with RVS
OUTPUT_FILE = f'{MATCHED_DIR}/data_cross_match_rvs_V3.csv'

# Sequential
def cross_match_seq(literature, rvs_dir: str, rvs_file: str, include_header: bool = False):
    try:
        matched = cross_match_w_filename(literature, rvs_dir, rvs_file)

        matched.to_csv(f'{OUTPUT_FILE}', mode='a', index=False, header=include_header)    

        return literature[~literature['source_id'].isin(matched['source_id'])], len(matched)

    except Exception as e:
        print(f'\nError: {e}', file=sys.stderr, flush=True)
        return literature, 0

def main():
    lit_data, keys = get_hdf_file_keys(LITERATURE_DIR, f'{LIT_FILE}.h5')
    lit_data = lit_data.get(keys[1])

    lit_data['source_id'] = lit_data['source_id'].apply(lambda x: x if pd.isnull(x) else str(int(x)))

    n_files = len(os.listdir(RVS_DIR))
    
    data_fields = {
        'source_id': 'source_id',
        'ra': 'ra',
        'dec': 'dec',
        'parallax': 'parallax',
        'e_parallax': 'e_parallax',
        'teff': 'teff',
        'e_teff': 'e_teff',
        'logg': 'logg',
        'e_logg': 'e_logg',
        'fe_h': 'fe_h',
        'e_fe_h': 'e_fe_h',
        'alpha_fe': 'alpha_fe',
        'e_alpha_fe': 'e_alpha_fe',
    }

    lit_data.drop(columns=[col for col in lit_data.columns if col not in data_fields.values()], inplace=True)
    lit_data.drop_duplicates(inplace=True, subset=['source_id'], keep=False)

    for i, rvs_file in enumerate(os.listdir(RVS_DIR)):
        lit_data, matched = cross_match_seq(lit_data, RVS_DIR, rvs_file, i == 0)
        print(f'{matched} rows appended. {i+1}/{n_files}', flush=True)

main()
