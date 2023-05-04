from sklearn.preprocessing import normalize, MinMaxScaler, RobustScaler
from sklearn.impute import IterativeImputer
from sklearn.model_selection import train_test_split
import numpy as np
import pandas as pd

# Error en teff
# Hasta 200
TEFF_ERR = 200

# Logg
# Hasta 0.2
LOGG_ERR = 0.2

# Feh
# Hasta 0.15
FEH_ERR = 0.15

# Gmag
# Hasta 16.2
GMAG_ERR = 16.2

training_cols = ['flux', 'flux_error']
measurement_metadata = ['combined_transits', 'combined_ccds', 'deblended_ccds']
target_cols = ['teff', 'logg', 'fe_h', 'alpha_fe']
target_cols_w_errors = ['teff', 'e_teff', 'logg', 'e_logg', 'fe_h', 'e_fe_h', 'alpha_fe', 'e_alpha_fe']

def str_array_to_float_array(arr_str):
    arr = arr_str.strip('[]').split(',')
    return np.array(arr, dtype=float)

def load_processed_data(dataset_path):
    data = pd.read_csv(f'{dataset_path}', comment='#', on_bad_lines='skip')
    # Convert the datatype from string to float
    data['flux'] = data['flux'].apply(str_array_to_float_array)
    data['flux_error'] = data['flux_error'].apply(str_array_to_float_array)
    
    return data

def stack_flux_measures_w_errors(data):
    X = np.zeros((len(data), 2401, 2))
    for i, row in data.iterrows():
        X[i, :, 0] = row['flux']
        X[i, :, 1] = row['flux_error']
    return X

def copy_nearest_value(data):
    non_nan_data = np.where(~np.isnan(data))
    # find first non nan value
    fst_nan = data[non_nan_data[0][0]]
    # find last non nan value
    lst_nan = data[non_nan_data[0][-1]]
    changed_data = data.copy()

    for d in changed_data:
        if np.isnan(d):
            d = fst_nan
        else:
            break
    
    for d in reversed(changed_data):
        if np.isnan(d):
            d = lst_nan
        else:
            break
    
    # Fill the rest of the nan values with the mean of the surrounding values
    for i in range(len(changed_data)):
        if np.isnan(changed_data[i]):
            changed_data[i] = (changed_data[i-1] + changed_data[i+1]) / 2
        else:
            continue
    
    return changed_data

def fill_with_median(data):
    median = np.nanmedian(data)
    changed_data = data.copy()

    for i in range(len(changed_data)):
        if np.isnan(changed_data[i]):
            changed_data[i] = median
        else:
            continue

    return changed_data

def fill_missing_data(data, strategy_fn=fill_with_median):
    filled_data = data.copy()
    for i in range(len(data)):
        filled_data[i] = strategy_fn(data[i])
    return filled_data


###  ### ### ### ### ### ### ### ### ### ### ### ### ### ### ### ### ### ### ### ### ### ###

class DataLoader():
    target_cols = target_cols
    x = np.array([])
    y = np.array([])

    x_train = []
    x_test = []
    x_val = []

    y_train = []
    y_test = []
    y_val = []

    # See https://scikit-learn.org/stable/modules/preprocessing.html#scaling-data-with-outliers
    def __init__(self):
        self.teff_scaler = RobustScaler(with_centering=True, with_scaling=True)
        self.logg_scales = RobustScaler(with_centering=True, with_scaling=True)
        self.feh_scaler = RobustScaler(with_centering=True, with_scaling=True)
        self.alpha_scaler = RobustScaler(with_centering=True, with_scaling=True)

    def fit_scalers(self, data):
        self.teff_scaler.fit(data['teff'].values.reshape(-1, 1))
        self.logg_scales.fit(data['logg'].values.reshape(-1, 1))
        self.feh_scaler.fit(data['fe_h'].values.reshape(-1, 1))
        self.alpha_scaler.fit(data['alpha_fe'].values.reshape(-1, 1))

    def normalize_output(self, y):
        x = y.copy()
        print(y)
        x[:, 0] = self.teff_scaler.transform(x[:, 0].reshape(-1, 1)).reshape(-1)
        x[:, 1] = self.logg_scales.transform(x[:, 1].reshape(-1, 1)).reshape(-1)
        x[:, 2] = self.feh_scaler.transform(x[:, 2].reshape(-1, 1)).reshape(-1)
        x[:, 3] = self.alpha_scaler.transform(x[:, 3].reshape(-1, 1)).reshape(-1)
        print(x)
        return x

    def inverse_normalize_output(self, y):
        x = y.copy()
        x[:, 0] = self.teff_scaler.inverse_transform(x[:, 0].reshape(-1, 1)).reshape(-1)
        x[:, 1] = self.logg_scales.inverse_transform(x[:, 1].reshape(-1, 1)).reshape(-1)
        x[:, 2] = self.feh_scaler.inverse_transform(x[:, 2].reshape(-1, 1)).reshape(-1)
        x[:, 3] = self.alpha_scaler.inverse_transform(x[:, 3].reshape(-1, 1)).reshape(-1)
        return x

    def load_data(self, data: pd.DataFrame):
        self.fit_scalers(data[self.target_cols])
        self.x = stack_flux_measures_w_errors(data)
        self.y = data[target_cols].values
        self.y = self.normalize_output(self.y)

    def train_test_split(self, test_size=0.2, random_state=None):
        self.x_train, self.x_test, self.y_train, self.y_test = train_test_split(self.x, self.y, test_size=test_size, random_state=random_state)

    def validation_split(self, val_size=0.2, random_state=None):
        self.x_train, self.x_val, self.y_train, self.y_val = train_test_split(self.x_train, self.y_train, test_size=val_size, random_state=random_state)
        self.x_train = np.array(self.x_train)
        self.x_val = np.array(self.x_val)
        self.y_train = np.array(self.y_train)
        self.y_val = np.array(self.y_val)

    def normalize_input(self):
        # Normalize x
        self.x[:, :, 0] = normalize(self.x[:, :, 0], axis=1)
        try:
            self.x[:, :, 1] = normalize(self.x[:, :, 1], axis=1)
        finally:
            pass

def preprocess_data(data):
    '''
    This reproduces the steps taken to preprocess the data from V4 to V7.
    The data is the dataframe loaded from the V4 csv file, with the load_processed_data method.
    '''
    VERSION = 5
    ITERATION = ''

    # Use the DataLoader class as a helper to fill the missing data
    filled_data = DataLoader()
    filled_data.load_data(data)
    filled_data.x[:, :, 0] = fill_missing_data(filled_data.x[:, :, 0])

    def copy_df(data):
        df_str = data.copy()
        df_str['flux'] = df_str['flux'].apply(lambda x: list(x))
        df_str['flux_error'] = df_str['flux_error'].apply(lambda x: list(x))
        return df_str

    # 1 remove missing GT values
    print("Removing null GT values")
    print(data.shape)
    data = data.dropna(subset=['teff', 'logg', 'fe_h', 'alpha_fe'])
    data.reset_index(drop=True, inplace=True)
    print(data.shape)

    df_str = copy_df(data)
    df_str.to_csv(f'data_cross_match_rvs_V{VERSION}{ITERATION}.csv', mode='w+', index=False)

    # 2 remove outliers
    VERSION += 1
    print("Removing outliers")
    data = data[(data['e_teff'] < TEFF_ERR) & (data['e_logg'] < LOGG_ERR) & (data['e_fe_h'] < FEH_ERR)]
    data.reset_index(drop=True, inplace=True)
    df_str = copy_df(data)
    df_str.to_csv(f'data_cross_match_rvs_V{VERSION}{ITERATION}.csv', mode='w+', index=False)


    # 3 fill missing flux data
    VERSION += 1
    print("Filling missing flux data")
    print(data['flux'][0][-1])
    print(filled_data.x[0, :, 0][-1])
    for i in range(len(data)):
        for j in range(len(data['flux'][i])):
            data['flux'][i][j] = filled_data.x[i, :, 0][j]

    print(data['flux'][0][-1])

    df_str = copy_df(data)
    df_str.to_csv(f'data_cross_match_rvs_V{VERSION}{ITERATION}.csv', mode='w+', index=False)