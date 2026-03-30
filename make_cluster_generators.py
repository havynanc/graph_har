import numpy as np
import pandas as pd
import argparse
import pickle
import time
import importlib.util
from data_utils import get_all_tickers, get_future_date
from correlations import ticker_correlations
from clustering import cluster_generator


def parseArgs():
    parser = argparse.ArgumentParser()
    parser.add_argument('--date', type=str, default='20141231', help='date to use for end (exclusive) of training data (in yyyymmdd format)')
    parser.add_argument('--num_days_prior', type=int, default=500, help='number of dapythys before date to use for training data')
    parser.add_argument('--num_days_future', type=int, default=0, help='number of days to look in future (to ensure no nans for fitting later)')
    parser.add_argument('--config', type=str, default='config.py', help='config file to set source_tickers, other_tickers, and cols used to create cluster_generators')
    parser.add_argument('--out_file', type=str, default=None, help='file to save cluster generators to. If None, will default to "cluster_generators_{date}_{num_days}.pkl"')
    return parser.parse_args()

def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

def main():

    args = parseArgs()
    
    date = args.date
    num_days_prior = args.num_days_prior
    num_days_future = args.num_days_future
    config = load_module('config', args.config)
    cols = config.cols
    modes = config.modes
    metric = config.metric
    skip_every = config.skip_every
    out_file = args.out_file if args.out_file is not None else f'cluster_generators_{date}_{num_days_prior}.pkl'

    if config.exclude_source_tickers or config.exclude_other_tickers:
        print('exclusive ticker mode specified in config: getting all tickers (to then trim)...')
        start = time.time()
        source_tickers, other_tickers = get_all_tickers(get_future_date(date, num_days_future), num_days_prior+num_days_future, cols=cols)
        print(f'got tickers in {(time.time()-start):.2f}s')

    source_tickers = source_tickers - set(config.source_tickers) if config.exclude_source_tickers else set(config.source_tickers)
    other_tickers = other_tickers - set(config.other_tickers) if config.exclude_other_tickers else set(config.other_tickers)



    print('initializing ticker correlations calculator...')
    start = time.time()
    tc = ticker_correlations(
        source_tickers=source_tickers, 
        other_tickers=other_tickers, 
        date=date, 
        num_days_prior=num_days_prior
    )
    tc.build_history_dicts(cols, cols)
    print(f'initialized ticker correlations calculator in {(time.time()-start):.2f}s')

    start = time.time()
    print(f'calculating correlations for all {len(cols)}x{len(cols)} combinations of columns...')
    tc.calculate_correlations(cols, cols, metric=metric, skip_every=skip_every)
    print(f'calculated correlations for all {len(cols)}x{len(cols)} combinations of columns in {(time.time()-start):.2f}s')



    out = {}

    start = time.time()
    print(f'making cluster generators for all {len(cols)}x{len(cols)} combinations of columns...')
    for sc in cols:
        for oc in cols:
            generator = cluster_generator(tc.get_correlations(sc, oc), modes=modes, date=date, num_days_prior=num_days_prior)
            out[(sc, oc)] = generator
    print(f'made cluster generators for all {len(cols)}x{len(cols)} combinations of columns in {(time.time()-start):.2f}s')

    print(f'saving cluster generators to {out_file}...')
    start = time.time()
    with open(out_file, 'wb') as f:
        pickle.dump(out, f)
    print(f'saved cluster generators to {out_file} in {(time.time()-start):.2f}s')

    print('done!')



if __name__ == '__main__':
    main()