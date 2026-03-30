import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import argparse
import pickle
import time
import os
from correlations import ticker_correlations
from clustering import cluster_generator, cluster_set
from mc_random_spectra import mc_random_spectra

# THIS FILE IS OUT OF DATE - uses eigenvalues instead of singular values
# also the scheme of comparing directly to mc to find cutoff is not quite right

def parseArgs():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_file', type=str, help='file path to real cluster generators')
    parser.add_argument('--mc_file', type=str, help='file path to MC random spectrum')
    parser.add_argument('--modes', nargs='+', help='modes to filter')
    parser.add_argument('--out_dir', type=str, default=None, help='directory to save filtered eigenvalues to. If None, will default to "filtered_clusters_{date}_{num_days_prior}"')
    parser.add_argument('--alpha', type=float, default=0.05, help='significance level to use for filtering eigenvalues (between 0 and 1)')
    parser.add_argument('--print', action='store_true', help='print filtered eigenvalues per column pair')
    return parser.parse_args()

def print_filtered_eigenvalues(filtered, mode, alpha, n):

    print(f'Filtered eigenvalues for mode {mode} trimming at the {alpha} quantile:')
    print()

    print('All: ')
    print(f'Cutoff: {filtered[mode]["cutoffs"]["all"]:.{n}f} +- ({filtered[mode]["errors"]["all"][0]:.{n}f}, {filtered[mode]["errors"]["all"][1]:.{n}f})')
    for key, eigenvalues in filtered[mode]['eigenvalues']['all']:
        if len(eigenvalues) > 0:
            print(f'{key}: {eigenvalues}')
    print()

    print('Leading: ')
    print(f'Cutoff: {filtered[mode]["cutoffs"]["leading"]:.{n}f} +- ({filtered[mode]["errors"]["leading"][0]:.{n}f}, {filtered[mode]["errors"]["leading"][1]:.{n}f})')
    for key, eigenvalues in filtered[mode]['eigenvalues']['leading']:
        if len(eigenvalues) > 0:
            print(f'{key}: {eigenvalues}')
    print()

    print('Individual: ')
    for key, eigenvalues in filtered[mode]['eigenvalues']['individual']:
        if len(eigenvalues) > 0:
            print(f'{key}: {eigenvalues}')
    print()
    print()
    print()



def main():

    args = parseArgs()

    modes = args.modes
    alpha = args.alpha
    print_eigs = args.print
    
    with open(args.data_file, 'rb') as f:
        generator_dict = pickle.load(f)
    with open(args.mc_file, 'rb') as f:
        mc = pickle.load(f)

    dummy_generator = list(generator_dict.items())[0][1]
    date = dummy_generator.date
    num_days_prior = dummy_generator.num_days_prior

    out_dir = args.out_dir if args.out_dir is not None else f'filtered_clusters_{date}_{num_days_prior}'
    if not os.path.exists(out_dir):
        os.mkdir(out_dir)

    filtered = {mode: {} for mode in modes}

    for mode in modes:

        if not os.path.exists(f'{out_dir}/{mode}'):
            os.mkdir(f'{out_dir}/{mode}')
        
        all_cutoff, all_error_up, all_error_down = mc.get_quantile(mode, alpha, individual=False)
        indiv_cutoffs, indiv_error_up, indiv_error_down = mc.get_quantile(mode, alpha, individual=True)

        # filter eigenvalues in cluster generators by matching to quantiles of MC
        # three schemes: one using the distribution of all eigenvalues,
        #                one using the distribution of the leading eigenvalue,  
        #                one using the distribution of each individual (ordered) eigenvalue
        # in the individual scheme, we cut after the first failure to be below the quantile cutoff
        
        base = {key: generator_dict[key].stored_embeddings[mode]['eigenvalues'] for key in generator_dict.keys()}
        filtered_all = {}
        filtered_leading = {}
        filtered_individual = {}

        for key in base.keys():
            filtered_all[key] = base[key][base[key] < all_cutoff]
            filtered_leading[key] = base[key][base[key] < indiv_cutoffs[0]]
            num_individual_filter_survivors = np.argmin(base[key] < indiv_cutoffs)
            filtered_individual[key] = base[key][:num_individual_filter_survivors]

        filtered[mode]['eigenvalues'] = {'all': sorted(filtered_all.items(), key=lambda item: (-len(item[1]), item[1][0] if len(item[1]) > 0 else np.inf)),
                                         'leading': sorted(filtered_leading.items(), key=lambda item: (-len(item[1]), item[1][0] if len(item[1]) > 0 else np.inf)),
                                         'individual': sorted(filtered_individual.items(), key=lambda item: (-len(item[1]), item[1][0] if len(item[1]) > 0 else np.inf))}
        filtered[mode]['cutoffs'] = {'all': all_cutoff, 'leading': indiv_cutoffs[0], 'individual': indiv_cutoffs}
        filtered[mode]['errors'] = {'all': np.array([all_error_up, all_error_down]), 'leading': np.array([indiv_error_up[0], indiv_error_down[0]]), 'individual': np.array([indiv_error_up, indiv_error_down])}
        
        if print_eigs:
            n = int(2 - min(1, np.log10(all_error_up), np.log10(all_error_down)))
            print_filtered_eigenvalues(filtered, mode, alpha, n)
            
            # print(f'Filtered eigenvalues for mode {mode} trimming at the {alpha} quantile:')
            # print()
            # print('All: ')
            # print(f'Cutoff: {filtered[mode][cutoffs][all]:.{n}f} +- ({filtered[mode][errors][all][0]:.{n}f}, {filtered[mode][errors][all][1]:.{n}f})')
            # for key, eigenvalues in filtered[mode]['eigenvalues']['all']:
            #     if len(eigenvalues) > 0:
            #         print(f'{key}: {eigenvalues}')
            # print()
            # print('Leading: ')
            # print(f'Cutoff: {filtered[mode][cutoffs][leading]:.{n}f} +- ({filtered[mode][errors][leading][0]:.{n}f}, {filtered[mode][errors][leading][1]:.{n}f})')
            # for key, eigenvalues in filtered[mode]['eigenvalues']['leading']:
            #     if len(eigenvalues) > 0:
            #         print(f'{key}: {eigenvalues}')
            # print()
            # print('Individual: ')
            # for key, eigenvalues in filtered[mode]['eigenvalues']['individual']:
            #     if len(eigenvalues) > 0:
            #         print(f'{key}: {eigenvalues}')
            # print()
            # print()
            # print()
    
    with open(f'{out_dir}/filtered_eigenvalues.pkl', 'wb') as f:
        pickle.dump(filtered, f)
    


if __name__ == '__main__':
    main()     
