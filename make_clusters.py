import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import argparse
from data_utils import make_history_dataframe_dict, get_all_tickers
from correlations import ticker_correlations
from clustering import cluster_generator, cluster_set
import pickle
import os
import shutil


def parseArgs():
    parser = argparse.ArgumentParser()
    parser.add_argument('--cluster_generators_file', type=str, help='path to pickled cluster generators')
    parser.add_argument('--outdir', type=str, default='cluster_sets', help='directory to save cluster sets')
    parser.add_argument('--source_cols', type=str, nargs='+', help='source columns')
    parser.add_argument('--other_cols', type=str, nargs='+', help='other columns')
    parser.add_argument('--mode', type=str, default='left', help='clustering symmetrization mode')
    parser.add_argument('--n_clusters', type=int, default=None, help='number of clusters (default: auto from elbow)')
    parser.add_argument('--n_dims', type=int, default=None, help='number of dimensions (default: auto from scree)')
    parser.add_argument('--sources_only', action='store_true', help='only fit clusters according to sources (others are still assigned to clusters)')
    parser.add_argument('--max_corr_pairing', action='store_true', help='assign cluster membership to others based on max normalized correlation to a source (requires --sources_only)')
    parser.add_argument('--plot', action='store_true', help='make diagnostic plots')
    return parser.parse_args()



def main():

    args = parseArgs()

    with open(args.cluster_generators_file, 'rb') as f:
        gen = pickle.load(f)
    dummy = list(gen.values())[0]
    date = dummy.date
    num_days_prior = dummy.num_days_prior

    outdir = args.outdir
    if not os.path.exists(outdir):
        os.mkdir(outdir)
    source_cols = args.source_cols
    other_cols = args.other_cols
    mode = args.mode
    n_clusters = args.n_clusters
    n_dims = args.n_dims
    sources_only = args.sources_only
    max_corr_pairing = args.max_corr_pairing
    if max_corr_pairing and not sources_only:
        raise ValueError('max_corr_pairing requires sources_only')
    plot = args.plot

    cluster_sets = {}

    for s in source_cols:
        for o in other_cols:

            if os.path.exists(f'{outdir}/{s}_{o}'):
                shutil.rmtree(f'{outdir}/{s}_{o}')
            os.mkdir(f'{outdir}/{s}_{o}')
            
            values = gen[(s, o)].stored_embeddings[mode]['values']
            curv = values[2:] - 2*values[1:-1] + values[:-2]
            if n_dims is None:
                n_dims = np.argmax(curv)+2-1
            if plot:
                fig, ax1 = plt.subplots()
                ax2 = ax1.twinx()
                ax1.scatter(np.arange(1, len(values)+1), values, label=f'singular values', color='C0')
                ax1.plot(np.arange(1, len(values)+1), values, color='C0', linestyle='--')
                ax2.plot(np.arange(2, len(values)), curv, label=f'curvature', color='C1')
                ax1.set_xlabel('index')
                ax1.set_ylabel('singular value', color='C0')
                ax2.set_ylabel('curvature', color='C1')
                ax1.tick_params(axis='y', labelcolor='C0')
                ax2.tick_params(axis='y', labelcolor='C1')
                title = f'({s}, {o}) {date} {num_days_prior} days prior'
                ax1.set_title(title)
                plt.tight_layout()
                plt.savefig(f'{outdir}/{s}_{o}/scree.png')
                plt.close(fig)

            subset = gen[(s, o)].source_tickers if sources_only else None

            if n_clusters is None or plot:
                inertias=[]
                # doubtful we can have more clusters than maximal dimensions but revist this if it somehow happens
                max_clusters = gen[(s, o)].max_dim
                for n_c in range(1, max_clusters+1):
                    cs = gen[(s, o)].generate_cluster_set(n_c, n_dims, mode, subset=subset, max_corr_pairing=max_corr_pairing)
                    inertias.append(cs.inertia)
                inertias = np.array(inertias)
                curv = inertias[2:] - 2*inertias[1:-1] + inertias[:-2]
                if n_clusters is None:
                    n_clusters = np.argmax(curv)+2
                if plot:
                    fig, ax1 = plt.subplots()
                    ax2 = ax1.twinx()
                    ax1.scatter(np.arange(1, max_clusters+1), inertias, label='inertia', color='C0')
                    ax1.plot(np.arange(1, max_clusters+1), inertias, label='inertia', color='C0', linestyle='--')   
                    ax2.plot(np.arange(2, max_clusters), curv, label='curvature', color='C1')
                    ax1.set_xlabel('number of clusters')
                    ax1.set_ylabel('inertia', color='C0')
                    ax2.set_ylabel('curvature', color='C1')
                    ax1.tick_params(axis='y', labelcolor='C0')
                    ax2.tick_params(axis='y', labelcolor='C1')
                    ax1.set_title(title)
                    plt.tight_layout()
                    plt.savefig(f'{outdir}/{s}_{o}/elbow.png')
                    plt.close(fig)

            cs = gen[(s, o)].generate_cluster_set(n_clusters, n_dims, mode, subset=subset, max_corr_pairing=max_corr_pairing)
            clusters = cs.get_clusters()
            if plot:
                for x in range(0, n_dims):
                    for y in range(x+1, n_dims):
                        for i, cluster in enumerate(clusters):
                            source_coords = cs.get_ticker_coords(cluster['sources'])
                            other_coords = cs.get_ticker_coords(cluster['others'])
                            plt.scatter(source_coords[:, x], source_coords[:, y], marker='v', color=f'C{i}', s=100)
                            plt.scatter(other_coords[:, x], other_coords[:, y], marker='o', color=f'C{i}', alpha=0.3, s=1)
                        plt.xlabel(f'embedding coord {x}')
                        plt.ylabel(f'embedding coord {y}')
                        plt.title(title)
                        plt.tight_layout()
                        plt.savefig(f'{outdir}/{s}_{o}/embedding_{x}_{y}.png')
                        plt.clf()

            cluster_sets[(s, o)] = cs
            
    with open(f'{outdir}/cluster_sets.pkl', 'wb') as f:
        pickle.dump(cluster_sets, f)



if __name__ == '__main__':
    main()