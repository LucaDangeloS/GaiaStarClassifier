#!/usr/bin/python3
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
    return pd.read_csv(f'{dir}{filename}', comment='#', )

# Read data from hdf5
def get_hdf_file_keys(dir, filename):
    hdf = pd.HDFStore(f'{dir}{filename}')
    return (hdf, hdf.keys())

lit_data, keys = get_hdf_file_keys(LITERATURE_DIR, f'{LIT_FILE}.h5')
lit_data = lit_data.get(keys[1])


def cross_match_w_filename(data: DataFrame, rvs_dir: str, rvs_file: str):
    rvs = load_data(rvs_dir, rvs_file)
    return cross_match(data, rvs)

def cross_match(data: DataFrame, rvs: DataFrame):
    # Cross match with RVS
    common = ['source_id']
    
    # Merge data and just keep the renamed fields from each dataframe
    return pd.merge(data, rvs, sort=True, on=common, how='inner', suffixes=('_lit', '_rvs'))

# Data cross-match with RVS
OUTPUT_FILE = f'{MATCHED_DIR}/data_cross_match_rvs_V2.csv'

# Post matching data process such as writing to output file and printing stats
def cross_match_post(rvs_dir: str, rvs_file: str, n_iter: int):
    try:
        matched = cross_match_w_filename(lit_data_copy, rvs_dir, rvs_file)
        with lock:
            lit_data_copy = lit_data_copy[~lit_data_copy['source_id'].isin(matched['source_id'])]

        print(f'Matched {len(matched)} rows, {len(lit_data_copy)} rows left.', flush=True)
        if len(lit_data_copy) == 0:
            return lit_data_copy
        
        # Write the matched data to a file
        if n_iter > 0:
            matched.to_csv(f'{OUTPUT_FILE}', mode='a', index=False, header=False)    
        else:
            matched.to_csv(f'{OUTPUT_FILE}', index=False, header=True)
        return lit_data_copy
    
    except Exception as e:
        print(f'\nError: {e}', file=sys.stderr, flush=True)
        return lit_data_copy
###########################

def set_global(args):
    global lit_data_copy
    lit_data_copy = args

def main():
    lit_data_copy = lit_data.copy()

    with tqdm(total=len(os.listdir(RVS_DIR)), desc='Cross-matching RVS and literature data') as pbar:
        with concurrent.futures.ProcessPoolExecutor(max_workers=10, initializer=set_global, initargs=(lit_data_copy,)) as executor:
            futures = [
                executor.submit(cross_match_post, RVS_DIR, rvs_file, n_iter)
                for (rvs_file, n_iter) in zip(os.listdir(RVS_DIR), range(len(os.listdir(RVS_DIR))))
            ]
            for _ in concurrent.futures.as_completed(futures):
                result = _.result()
                with lock:
                    pbar.set_postfix_str(f'Left: {len(result)} rows')
                pbar.update(1)

main()