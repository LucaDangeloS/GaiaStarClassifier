#!/usr/bin/env python3
# bs4 downlaod every href link from page
from bs4 import BeautifulSoup
import requests
from os.path import exists
import asyncio
import gzip
import shutil
from tqdm.asyncio import tqdm

URL = 'http://cdn.gea.esac.esa.int/Gaia/gdr3/Spectroscopy/rvs_mean_spectrum/'
DOWNLOAD_DIR = '/mnt/2AB22067B2203A29/dataset/RVS/'
DECOMPRESSED_DIR = f'{DOWNLOAD_DIR}csv/'

download_links = BeautifulSoup(requests.get(URL).text, 'html.parser').find_all('a')
download_links = [href for href in [link.get('href') for link in download_links] if href.endswith('.csv.gz') and not exists(f'{DOWNLOAD_DIR}{href}')]
download_links = download_links


def download_file(url, filename):
    r = requests.get(f'{url}{filename}')
    with open(f'{DOWNLOAD_DIR}{filename}', 'wb') as f:
        f.write(r.content)
    return filename

def decompress_file(filename):
    with gzip.open(f'{DOWNLOAD_DIR}{filename}', 'rb') as f_in:
        with open(f'{DECOMPRESSED_DIR}{filename[:-3]}', 'wb') as f_out:
            shutil.copyfileobj(f_in, f_out)
    return filename


async def main():
    loop = asyncio.get_event_loop()
    
    # Download
    tasks = [
        loop.run_in_executor(None, download_file, URL, link) for link in download_links
    ]
    ret = [await task for task in tqdm.as_completed(tasks, total=len(tasks), desc='Downloading files')]
    
    # Extract
    tasks = [
        loop.run_in_executor(None, decompress_file, file) for file in ret
    ]
    ret = [await task for task in tqdm.as_completed(tasks, total=len(tasks), desc='Decompressing files')]


loop = asyncio.get_event_loop()
loop.run_until_complete(main())