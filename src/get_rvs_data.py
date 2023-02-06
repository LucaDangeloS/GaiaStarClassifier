#!/usr/bin/env python3
# bs4 downlaod every href link from page
from bs4 import BeautifulSoup
import requests
import os.path
import asyncio
import gzip
import sys
import shutil
from tqdm.asyncio import tqdm

URL = 'http://cdn.gea.esac.esa.int/Gaia/gdr3/Spectroscopy/rvs_mean_spectrum/'
DOWNLOAD_DIR = '/mnt/2AB22067B2203A29/dataset/RVS/'
DECOMPRESSED_DIR = f'{DOWNLOAD_DIR}csv/'

download_links = BeautifulSoup(requests.get(URL).text, 'html.parser').find_all('a')
download_links = [href for href in [link.get('href') for link in download_links] if href.endswith('.csv.gz') and not os.path.exists(f'{DOWNLOAD_DIR}{href}')]
download_links = download_links


decompress_files = [file for file in os.listdir(DOWNLOAD_DIR) if not os.path.exists(f'{DECOMPRESSED_DIR}{file[:-3]}')]

def download_file(url, filename):
    with requests.get(f'{url}{filename}', stream=True) as r:
        r.raise_for_status()
        with open(f'{DOWNLOAD_DIR}{filename}', 'wb') as f:
            for chunk in r.iter_content(chunk_size=4096):
                f.write(chunk)
        # check Content-Length
        if int(r.headers['Content-Length']) != os.path.getsize(f'{DOWNLOAD_DIR}{filename}'):
            os.remove(f'{DOWNLOAD_DIR}{filename}')
            print(f'{filename} is corrupted, re-downloading...', file=sys.stderr)
            download_file(url, filename)
    return filename

def decompress_file(filename):
    try:
        with gzip.open(f'{DOWNLOAD_DIR}{filename}', 'rb') as f_in:
            with open(f'{DECOMPRESSED_DIR}{filename[:-3]}', 'wb') as f_out:
                shutil.copyfileobj(f_in, f_out)
    except EOFError:
        print(f'{filename} is corrupted', file=sys.stderr)
    return filename

def check_file_integrity(DIR, file):
    with open(f'{DIR}{file}', 'rb') as f:
        # read until end
        f.read()
        # check if EOF
        if f.read(1):
            print(f'{file} is corrupted', file=sys.stderr)
            os.remove(f'{DIR}{file}')
            return False
    return True

async def main():
    loop = asyncio.get_event_loop()
    
    # Download
    tasks = [
        loop.run_in_executor(None, download_file, URL, link) for link in download_links
    ]
    ret = [await task for task in tqdm.as_completed(tasks, total=len(tasks), desc='Downloading files')]
    
    # Extract
    tasks = [
        loop.run_in_executor(None, decompress_file, file) for file in decompress_files
    ]
    ret = [await task for task in tqdm.as_completed(tasks, total=len(tasks), desc='Decompressing files')]
    
    # Check integrity
    tasks = [
        loop.run_in_executor(None, check_file_integrity, DOWNLOAD_DIR, file) for file in os.listdir(DOWNLOAD_DIR) if file.endswith('.gz')
    ]
    ret = [await task for task in tqdm.as_completed(tasks, total=len(tasks), desc='Checking downloaded files integrity')]
    corrupted = len([r for r in ret if not r])
    print(f'{len(ret)} files checked: {len(ret) - corrupted} files were OK, {corrupted} files were corrupted')

    tasks = [
        loop.run_in_executor(None, check_file_integrity, DECOMPRESSED_DIR, file) for file in os.listdir(DECOMPRESSED_DIR) if file.endswith('.csv')
    ]
    ret = [await task for task in tqdm.as_completed(tasks, total=len(tasks), desc='Checking extracted files integrity')]
    corrupted = len([r for r in ret if not r])
    print(f'{len(ret)} files checked: {len(ret) - corrupted} files were OK, {corrupted} files were corrupted')


loop = asyncio.get_event_loop()
loop.run_until_complete(main())