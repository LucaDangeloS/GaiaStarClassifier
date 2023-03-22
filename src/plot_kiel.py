#!/usr/bin/env python

from numpy import *
from pylab import *
import matplotlib.pyplot as plt
from matplotlib import *
import pandas as pd
from error_thresholds import FEH_ERR, LOGG_ERR, TEFF_ERR, GMAG_ERR

DATASET_DIR = '/mnt/2AB22067B2203A29/dataset/'
MATCHED_DIR = f'{DATASET_DIR}matched/'
MATCH_FILE = 'data_cross_match_rvs_V3.csv'

OUTPUT_FILE = 'plot.pdf'
# load data
data = pd.read_csv(f'{MATCHED_DIR}/{MATCH_FILE}', comment='#', on_bad_lines='skip')

teff, logg = data['teff'], data['logg']
feh = data['fe_h']
cm = plt.cm.get_cmap('jet')

# create plot
fig = plt.figure(figsize = (16,9), dpi = 120)

# filter by max error thresholds
data = data[(data['e_teff'] < TEFF_ERR) & (data['e_logg'] < LOGG_ERR) & (data['e_fe_h'] < FEH_ERR)]

# color list in function of feh
c = np.interp(feh, (feh.min(), feh.max()), (-2.5, 1))

plot = plt.scatter(teff, logg, c=c, vmin=-2.5, vmax=1, s=1, cmap=cm)

# annotations
xlabel(r'$T_{eff} [K]$')
ylabel(r'$\log(g [cm/s^2])$')
plt.colorbar(plot, label=r'$[Fe/H]$')
xlim(8500, 3000)
ylim(5, 0)

# make some annotations

# show plot
plt.show()

# close and save file 
# savefig(OUTPUT_FILE)
clf()

