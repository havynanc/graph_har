import numpy as np
import pandas as pd
import argparse
import pickle
import time
from correlations import ticker_correlations
from clustering import cluster_generator, cluster_set
from mc_random_spectra import mc_random_spectra



def parseArgs():
    parser = argparse.ArgumentParser()
    parser.add_argument('--num_samples', type=int, help='number of random spectra to generate')
    parser.add_argument('--modes', nargs='+', help='modes to generate spectra for')
    parser.add_argument('--seed', type=int, default=67, help='seed for fake data generator')
    parser.add_argument('--fast', action='store_true', help='generate random correlations from gaussian noise directly (asymptotic behavior) instead of from fake data to speed things up')
    parser.add_argument('--metric', type=str, default='pearson', help='metric to use for correlations (only use pearson if fast)')
    parser.add_argument('--skip_every', type=int, default=1, help='skip every n days for correlations')
    parser.add_argument('--reference_file', type=str, help='pickled dictionary of cluster generators to use as reference for # of source_tickers, # of other_tickers, and num_days_prior')
    parser.add_argument('--out_file', type=str, default=None, help='file to save MC results to. If None, will default to "mc_random_spectra_{num_samples}_{fast_ if fast else ""}{date}_{num_days_prior}.pkl"')
    return parser.parse_args()



def main():

    args = parseArgs()

    num_samples = args.num_samples
    modes = args.modes
    seed = args.seed
    fast = args.fast
    metric = args.metric
    if metric != 'pearson' and fast:
        print('WARNING: metric is not pearson, but fast mode is enabled. This may not be mathematically rigorous.')
    skip_every = args.skip_every
    with open(args.reference_file, 'rb') as f:
        generator_dict = pickle.load(f)
    dummy_generator = list(generator_dict.items())[0][1]
    source_tickers = dummy_generator.source_tickers
    other_tickers = dummy_generator.other_tickers
    date = dummy_generator.date
    num_days_prior = dummy_generator.num_days_prior
    out_file = args.out_file if args.out_file is not None else f'mc_random_spectra_{metric}_{num_samples}_{"fast_" if fast else ""}_{date}_{num_days_prior}_{skip_every}.pkl'

    cols_fake = ['fake']

    tc_fake = ticker_correlations(
        source_tickers=source_tickers, 
        other_tickers=other_tickers, 
        date=date, 
        num_days_prior=num_days_prior,
        fake=True,
        fake_seed=seed
    )

    print(f'making random spectra for modes {modes}...')
    if fast:
        print('(using fast mode (generating random correlations from gaussian noise directly))') 
    start = time.time()
    mc_temp = {mode: [] for mode in modes}
    for i in range(num_samples):
        print(f'{i+1}/{num_samples}...')
        if not fast:
            tc_fake.build_history_dicts(cols_fake, cols_fake)
        tc_fake.calculate_correlations(cols_fake, cols_fake, fake_fast=fast, metric=metric, skip_every=skip_every)
        generator = cluster_generator(tc_fake.get_correlations(cols_fake[0], cols_fake[0]), modes=modes)
        for mode in modes:
            mc_temp[mode].append(generator.stored_embeddings[mode]['values'])
    mc_temp = {mode: np.array(mc_temp[mode]) for mode in modes}
    mc = mc_random_spectra(mc_temp)
    print(f'made random spectra for modes {modes} in {(time.time()-start):.2f}s')

    print(f'saving random spectra to {out_file}...')
    start = time.time()
    with open(out_file, 'wb') as f:
        pickle.dump(mc, f)
    print(f'saved random spectra to {out_file} in {(time.time()-start):.2f}s')

    print('done!')



if __name__ == '__main__':
    main()

