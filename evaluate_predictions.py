import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import pickle
import argparse
import os



def parseArgs():
    parser = argparse.ArgumentParser()
    parser.add_argument('--tickers', type=str, nargs='+', default=None, help='tickers to evaluate (default: all in input files)')
    parser.add_argument('--pred_ret_files', type=str, nargs='+', help='input files to evaluate, each containing a returns prediction df from fit_models_and_predict.py')
    parser.add_argument('--pred_var_files', type=str, nargs='+', help='input files to evaluate, each containing a variance prediction df from fit_models_and_predict.py')
    parser.add_argument('--pred_names', type=str, nargs='+', help='names of the prediction models')
    parser.add_argument('--date_and_history_file', type=str, help='file containing the date and history df dict from fit_models_and_predict.py')
    parser.add_argument('--ret_col', type=str, help='column name for returns')
    parser.add_argument('--var_col', type=str, help='column name for variance')
    parser.add_argument('--outdir', type=str, default='evaluations', help='directory to save evaluations')
    parser.add_argument('--plot_series', action='store_true', help='plot individual ticker series')
    parser.add_argument('--plot_chi2', action='store_true', help='plot normalized chi2 for each model')
    # parser.add_argument('--plot_gains', action='store_true', help='plot gains for each model')
    # parser.add_argument('--strategy', type=str, help='strategy to use for gains')
    return parser.parse_args()



def main():

    args = parseArgs()

    with open(args.date_and_history_file, 'rb') as f:
        date_and_history_df_dict = pickle.load(f)
    date = date_and_history_df_dict['date']
    num_future_days = date_and_history_df_dict['num_future_days']
    history_df_dict = date_and_history_df_dict['history_df_dict']

    pred_ret_files = args.pred_ret_files
    pred_ret_dfs = []
    for f in pred_ret_files:
        with open(f, 'rb') as f:
            pred_ret_dfs.append(pickle.load(f))
    # TODO: implement strategy simulation that will use this
    # pred_var_files = args.pred_var_files
    # pred_var_dfs = []
    # for f in pred_var_files:
    #     with open(f, 'rb') as f:
    #         pred_var_dfs.append(pickle.load(f))
    pred_names = args.pred_names

    tickers = args.tickers if args.tickers is not None else pred_ret_dfs[0].columns
    pred_dates = pred_ret_dfs[0].index
    ret_col = args.ret_col
    var_col = args.var_col
    outdir = args.outdir
    if not os.path.exists(outdir):
        os.mkdir(outdir)
    if not os.path.exists(f'{outdir}/series'):
        os.mkdir(f'{outdir}/series')
    plot_series = args.plot_series
    plot_chi2 = args.plot_chi2
    # plot_gains = args.plot_gains
    # if plot_gains:
    #     strategy = args.strategy
    #     if strategy is None:
    #         raise ValueError('strategy must be specified for gains')
    
    plt.figure(figsize=(10, 5))
    if plot_series or plot_chi2:
        total_chi2s = np.zeros(len(pred_ret_files))
        num_infs = np.zeros(len(pred_ret_files))
        for ticker in tickers:
            true_ret = history_df_dict[ticker][ret_col].loc[pred_dates]
            true_var = history_df_dict[ticker][var_col].loc[pred_dates]
            if plot_series:
                plt.plot(true_ret, label='true')
            for i, (pred_ret_df, pred_name) in enumerate(zip(pred_ret_dfs, pred_names)):
                pred_ret = pred_ret_df[ticker]
                if plot_series:
                    plt.plot(pred_ret, label=pred_name, linestyle='--')
                # use chi2 on only new (after clustering) dates as a goodness of fit metric
                chi2 = (pred_ret - true_ret)**2 / true_var
                chi2_contr = chi2.loc[pd.to_datetime(date, format='%Y%m%d'):].sum()
                if np.isfinite(chi2_contr):
                    total_chi2s[i] = total_chi2s[i] + chi2_contr
                else:
                    num_infs[i] += 1
            if plot_series:
                plt.axvline(x=pd.to_datetime(date, format='%Y%m%d'), color='k', linestyle='--')
                plt.legend()
                plt.title(f'{ticker} {ret_col}, up to {num_future_days} days after {date}')
                plt.xlabel('date')
                plt.ylabel(f'{ret_col}')
                plt.tight_layout()
                plt.savefig(f'{outdir}/series/{ticker}_{ret_col}_{date}.png')
                plt.clf()
    
    if plot_chi2:
        # normalize chi2 to N(0,1)
        num_obs = (len(tickers) - num_infs) * num_future_days
        total_chi2s_norm = (total_chi2s - num_obs) / np.sqrt(2 * num_obs)
        plt.errorbar(pred_names, total_chi2s_norm, yerr=1, fmt='o')
        plt.title(f'Normalized Chi2, up to {num_future_days} days after {date}')
        plt.xlabel('Prediction Model')
        plt.ylabel('Normalized Chi2')
        plt.tight_layout()
        plt.savefig(f'{outdir}/total_chi2_{date}.png')
        plt.clf()
        
    # TODO: implement gains strategy
    # if plot_gains:
        # test a simple strategy where you buy then sell if projected to go up, sell then buy if projected to go down
        # assumes you start with a reservoir of each asset and money and always resolve at the end of the day
        

if __name__ == '__main__':
    main()
            
            
            

    
        
    
    