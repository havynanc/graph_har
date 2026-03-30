import numpy as np
import os
import glob
import pandas as pd

DATA_ROOT = '/home/havyn/Dropbox/US_CRSP_NYSE/Yearly/'
ETF_TICKERS = {'SPY', 'IWM', 'EEM', 'TLT', 'USO', 'GLD', 'XLF', 'XLB', 'XLK', 'XLV', 'XLI', 'XLU', 'XLY', 'XLP', 'XLE'}
VAR_COLS = {'ret_night', 'var_day', 'var_overnight', 'var_opcl', 'var_tot'}

# date will be an 8 str digit code yyyymmdd
def get_data_dir(date):
    return f'{DATA_ROOT}{date[:4]}/{date}.csv.gz'

def get_date(data_dir):
    return data_dir[-15:-7]

# get the date num days after date
def get_future_date(date, num):
    year = int(date[:4])
    pattern = os.path.join(DATA_ROOT, f'{year}/*.csv.gz')
    data_dirs = sorted(glob.glob(pattern))
    dates = [get_date(data_dir) for data_dir in data_dirs]
    start_index = np.argmin([d < date for d in dates])
    while start_index + num >= len(dates):
        year += 1
        pattern_next = os.path.join(DATA_ROOT, f'{year}/*.csv.gz')
        data_dirs_next = sorted(glob.glob(pattern_next))
        dates_next = [get_date(data_dir) for data_dir in data_dirs_next]
        dates = dates + dates_next
    return dates[start_index + num]

# excludes the specified date: gives paths to the num days before the specified date
def get_past_data_dirs(date, num):
    year = int(date[:4])
    pattern = os.path.join(DATA_ROOT, f'{year}/*.csv.gz')
    data_dirs = sorted(glob.glob(pattern))
    dates = [get_date(data_dir) for data_dir in data_dirs]
    end_index = np.argmin([d < date for d in dates])
    while end_index < num:
        year -= 1
        if year == 1999:
            # special case to look as far into the past as possible without breaking or needing to pass exact num
            return data_dirs[:end_index]
        pattern_prev = os.path.join(DATA_ROOT, f'{year}/*.csv.gz')
        data_dirs_prev = sorted(glob.glob(pattern_prev))
        data_dirs = data_dirs_prev + data_dirs
        end_index += len(data_dirs_prev)
    return data_dirs[end_index - num : end_index]

# ensures we look far back enough when considering rolling averages/sums
def get_window_from_cols(cols, var_window=22):
    window = 1
    if bool(set(cols) & VAR_COLS):
        window = var_window
    if 'logmonthlyCLCL' in cols:
        window = max(window, 22)
    elif 'logweeklyCLCL' in cols:
        window = max(window, 5)
    return window


# make a dictionary: keys are tickers, values are history dataframes for the specified columns and number of days
# rolling averages/sums are handled automatically; num is the number of days in the final output
# can also fill in fake data for evaluating metrics on pure noise
#     note: fake generates all columns from the standard normal distribution, enforcing no relationships between them
def make_history_dataframe_dict(tickers, cols, date, num, var_window=22, fake=False, rng=None):

    out_df_dict = {}
    window = get_window_from_cols(cols, var_window) if not fake else 1
    data_dirs = get_past_data_dirs(date, num + window - 1)

    if fake:

        dates = [get_date(data_dir) for data_dir in data_dirs]
        dates = pd.to_datetime(dates, format='%Y%m%d')

        for ticker in tickers:
            # standard normal should be fine since correlations are location and scale invariant
            values = rng.standard_normal(size=(num, len(cols)))
            ticker_df = pd.DataFrame(values, columns=cols, index=dates)
            out_df_dict[ticker] = ticker_df

    else:

        base_cols = list(get_base_cols(set(cols)))
        all_filtered_dfs = []
        
        for file_path in data_dirs:
            df = pd.read_csv(file_path)
            # Vectorized filter for all tickers at once
            subset = df[df['ticker'].isin(tickers)][['ticker'] + base_cols].copy()
            subset['date'] = pd.to_datetime(get_date(file_path), format='%Y%m%d')
            all_filtered_dfs.append(subset)
                
        # Combine everything and group once to convert to a dict (indexed by ticker)of history dataframes 
        full_df = pd.concat(all_filtered_dfs)
        for ticker, group in full_df.groupby('ticker'):
            ticker_df = group.set_index('date').rename_axis(None).drop(columns='ticker')
            ticker_df = derive_cols(ticker_df, set(cols), window=window)
            ticker_df = ticker_df[list(dict.fromkeys(cols))].iloc[window-1:]
            out_df_dict[ticker] = ticker_df

    return out_df_dict

DERIVED_COLS_AND_DEPENDENCIES = {
    'logpvCLCL': {'pvCLCL'},
    'logweeklyCLCL': {'logpvCLCL'},
    'logmonthlyCLCL': {'logpvCLCL'},
    'ret_night': {'logpvCLCL', 'OPCL'},
    'var_day': {'high', 'low', 'open', 'close'},
    'var_overnight': {'ret_night'},
    'var_opcl': {'OPCL'},
    'var_tot': {'var_overnight', 'var_opcl', 'var_day'}
}

# recursively derive columns
# to add a new derived column, add it and its dependencies to DERIVED_COLS_AND_DEPENDENCIES
# and then add a conditional block to derive_cols (the order shouldn't matter)
def derive_cols(df, cols, window=22):

    assert cols.issubset(DERIVED_COLS_AND_DEPENDENCIES.keys() | set(df.columns))
    to_derive = cols - set(df.columns)
    
    if 'logpvCLCL' in to_derive:
        df = derive_cols(df, DERIVED_COLS_AND_DEPENDENCIES['logpvCLCL'], window=window)
        df['logpvCLCL'] = np.log(1 + df['pvCLCL'])

    if 'logweeklyCLCL' in to_derive:
        df = derive_cols(df, DERIVED_COLS_AND_DEPENDENCIES['logweeklyCLCL'], window=window)
        df['logweeklyCLCL'] = df['logpvCLCL'].rolling(window=5).sum()

    if 'logmonthlyCLCL' in to_derive:
        df = derive_cols(df, DERIVED_COLS_AND_DEPENDENCIES['logmonthlyCLCL'], window=window)
        df['logmonthlyCLCL'] = df['logpvCLCL'].rolling(window=22).sum()

    if 'ret_night' in to_derive:
        df = derive_cols(df, DERIVED_COLS_AND_DEPENDENCIES['ret_night'], window=window)
        df['ret_night'] = df['logpvCLCL'] - df['OPCL']

    # rogers-satchell for just one day
    if 'var_day' in to_derive:
        df = derive_cols(df, DERIVED_COLS_AND_DEPENDENCIES['var_day'], window=window)
        df['var_day'] = (np.log(df['high'] / df['open']) * np.log(df['high'] / df['close']) +
                         np.log(df['low'] / df['open']) * np.log(df['low'] / df['close']))
    
    # rolling window for this var contribution
    if 'var_overnight' in to_derive:
        df = derive_cols(df, DERIVED_COLS_AND_DEPENDENCIES['var_overnight'], window=window)
        df['var_overnight'] = df['ret_night'].rolling(window=window).var()
    
    # rolling window for this var contribution
    if 'var_opcl' in to_derive:
        df = derive_cols(df, DERIVED_COLS_AND_DEPENDENCIES['var_opcl'], window=window)
        df['var_opcl'] = df['OPCL'].rolling(window=window).var()

    # Yang-Zhang Formula setting k to minimize variance of estimator
    if 'var_tot' in to_derive:
        df = derive_cols(df, DERIVED_COLS_AND_DEPENDENCIES['var_tot'], window=window)
        k = 0.34 / (1.34 + (window + 1) / (window - 1))
        df['var_tot'] = df['var_overnight'] + k * df['var_opcl'] + (1 - k) * df['var_day']

    return df

# distill a set of columns down to the base columns (present in raw data) needed to derive them
def get_base_cols(cols):
    while bool(cols & DERIVED_COLS_AND_DEPENDENCIES.keys()):
        prior = cols.copy()
        cols = set()
        for col in prior:
            if col in DERIVED_COLS_AND_DEPENDENCIES.keys():
                cols = cols | DERIVED_COLS_AND_DEPENDENCIES[col]
            else:
                cols.add(col)
    return cols


# gives all the tickers that are present num days before date as tuple of sets (etf, other)
# if cols is specified, also filter by non-NaN values in those columns (handling rolling windows automatically)
# (all tickers that are viable for make_history_dataframe_dict(..., cols, date, num, ...))
def get_all_tickers(date, num, cols=None, var_window=22):
    
    if cols is not None:
        base_cols = list(get_base_cols(set(cols)))
        window = get_window_from_cols(cols, var_window)
        num = num + window - 1

    data_dirs = get_past_data_dirs(date, num)
    df_end = pd.read_csv(data_dirs[-1])
    tickers_end = set(df_end['ticker'].unique())

    for data_dir in data_dirs:
        df = pd.read_csv(data_dir)
        if cols is None:
            tickers = set(df['ticker'].unique())
        else:
            tickers = set(df[df[base_cols].notna().values.all(axis=1)]['ticker'])
        tickers_end &= tickers
        
    return tickers_end & ETF_TICKERS, tickers_end - ETF_TICKERS