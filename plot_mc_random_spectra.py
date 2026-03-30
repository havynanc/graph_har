import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import argparse
import pickle
import time
import os
from correlations import ticker_correlations
from clustering import cluster_generator, cluster_set



def parseArgs():
    parser = argparse.ArgumentParser()
    parser.add_argument('--mc_file', type=str, help='file path to MC random spectra')
    parser.add_argument('--modes', nargs='+', help='modes to evaluate')
    parser.add_argument('--out_dir', type=str, default=None, help='directory to save plots to. If None, will default to "plots_{mc_random_spectrum_file[:-4]}"')
    parser.add_argument('--alpha', type=float, default=0.05, help='significance level to plot the quantile of (between 0 and 1)')
    parser.add_argument('--bins_all', type=int, default=30, help='number of bins for plotting all eigenvalues histogram')
    parser.add_argument('--bins_individual', type=int, default=30, help='number of bins for plotting individual eigenvalues histograms')
    return parser.parse_args()


def main():

    args = parseArgs()

    modes = args.modes
    alpha = args.alpha
    bins_all = args.bins_all
    bins_individual = args.bins_individual
    
    with open(args.mc_file, 'rb') as f:
        mc = pickle.load(f)

    out_dir = args.out_dir if args.out_dir is not None else f'plots_{args.mc_file[:-4]}'
    if not os.path.exists(out_dir):
        os.mkdir(out_dir)

    for mode in modes:

        if not os.path.exists(f'{out_dir}/{mode}'):
            os.mkdir(f'{out_dir}/{mode}')
        

        all_cutoff, all_error_up, all_error_down = mc.get_quantile(mode, alpha, individual=False)
        indiv_cutoffs, indiv_error_up, indiv_error_down = mc.get_quantile(mode, alpha, individual=True)

        # plot spectrum of MC random spectra according to all singular values
        n = int(2 - min(1, np.log10(all_error_up), np.log10(all_error_down)))
        plt.hist(mc.get_spectrum(mode).flatten(), bins=bins_all, density=False, label='MC random spectrum')
        plt.axvline(all_cutoff, color='r', linestyle='--', label=fr'$q_{{{alpha}}} = {all_cutoff:.{n}f}^{{+{all_error_up:.{n}f}}}_{{-{all_error_down:.{n}f}}}$')
        plt.axvspan(all_cutoff-all_error_down, all_cutoff+all_error_up, color='r', alpha=0.2)
        plt.legend()
        plt.title(f'{mode} - All Singular Values')
        plt.savefig(f'{out_dir}/{mode}/all_singular_values_cutoff.png')
        plt.clf()
        
        # plot spectrum of MC random spectra according to individual singular values
        for i in range(mc.get_spectrum(mode).shape[1]):
            n = int(2 - min(1, np.log10(indiv_error_up[i]), np.log10(indiv_error_down[i])))
            plt.hist(mc.get_spectrum(mode)[:, i], bins=bins_individual, density=False, label='MC random spectrum')
            plt.axvline(indiv_cutoffs[i], color='r', linestyle='--', label=fr'$q_{{{alpha}}} = {indiv_cutoffs[i]:.{n}f}^{{+{indiv_error_up[i]:.{n}f}}}_{{-{indiv_error_down[i]:.{n}f}}}$')
            plt.axvspan(indiv_cutoffs[i]-indiv_error_down[i], indiv_cutoffs[i]+indiv_error_up[i], color='r', alpha=0.2)
            plt.legend()
            plt.title(f'{mode} - Singular Value {i}')
            plt.savefig(f'{out_dir}/{mode}/individual_singular_value_cutoff_{i}.png')
            plt.clf()

if __name__ == '__main__':
    main()     
