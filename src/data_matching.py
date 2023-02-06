#!/usr/bin/python3
import pandas as pd
import sys

# Read data from csv
def load_data(filename):
    return pd.read_csv(filename, comment='#')


if __name__ == '__main__':
    data = load_data(sys.argv[1])
    print(data)