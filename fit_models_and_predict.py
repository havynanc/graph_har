import numpy as np
import pandas as pd
import pickle
import os
import argparse
import time
from sklearn.linear_model import LinearRegression
from data_utils import get_future_date, make_history_dataframe_dict
from models import multiple_series_HAR, aggregated_HAR
from clustering import cluster_set



def parseArgs():
    parser = argparse.ArgumentParser()
    parser.add_argument('--tickers', type=str, nargs='+', help='tickers to fit/predict (default: 100 random others)')
    parser.add_argument('--window', type=int, help='moving window size for conducting fits')
    parser.add_argument('--num_future_days', type=int, help='number of future days to evaluate')
    parser.add_argument('--num_past_days', type=int, help='number of past days to evaluate')
    parser.add_argument('--num_days_history', type=int, help='number of days before first future date to build history dict (should be same as used in earlier steps)')
    parser.add_argument('--cluster_sets_daily_file', type=str, help='file containing cluster sets at the daily level')
    parser.add_argument('--cluster_sets_weekly_file', type=str, help='file containing cluster sets at the weekly level')
    parser.add_argument('--cluster_sets_monthly_file', type=str, help='file containing cluster sets at the monthly level')
    parser.add_argument('--source_col_daily', type=str, help='source column to choose the clusterings from and for the models to predict')
    parser.add_argument('--other_col_daily', type=str, help='other column to choose the clusterigs from and for the model to predict')
    parser.add_argument('--source_col_weekly', type=str, help='source column to choose the clusterings from')
    parser.add_argument('--other_col_weekly', type=str, help='other column to choose the clusterigs from')
    parser.add_argument('--source_col_monthly', type=str, help='source column to choose the clusterings from')
    parser.add_argument('--other_col_monthly', type=str, help='other column to choose the clusterigs from')
    parser.add_argument('--outdir', type=str, default='model_predictions', help='directory to save predictions')
    return parser.parse_args()

def main():

    print('setting up...')
    start = time.time()

    args = parseArgs()

    window = args.window
    num_future_days = args.num_future_days
    if num_future_days < 1:
        raise ValueError('num_future_days must be at least 1')
    num_past_days = args.num_past_days
    num_days_history = args.num_days_history
    cluster_sets_daily_file = args.cluster_sets_daily_file
    cluster_sets_weekly_file = args.cluster_sets_weekly_file
    cluster_sets_monthly_file = args.cluster_sets_monthly_file
    with open(cluster_sets_daily_file, 'rb') as f:
        cluster_sets_daily = pickle.load(f)
    with open(cluster_sets_weekly_file, 'rb') as f:
        cluster_sets_weekly = pickle.load(f)
    with open(cluster_sets_monthly_file, 'rb') as f:
        cluster_sets_monthly = pickle.load(f)
    source_col_daily = args.source_col_daily
    other_col_daily = args.other_col_daily
    source_col_weekly = args.source_col_weekly
    other_col_weekly = args.other_col_weekly
    source_col_monthly = args.source_col_monthly
    other_col_monthly = args.other_col_monthly
    outdir = args.outdir
    if not os.path.exists(outdir):
        os.mkdir(outdir)

    dummy = list(cluster_sets_daily.values())[0]
    all_tickers = dummy.tickers
    date = dummy.date
    future_date = get_future_date(date, num_future_days-1)
    tickers = args.tickers if args.tickers is not None else np.random.choice(dummy.other_tickers, size=100, replace=False)

    history_df_dict = make_history_dataframe_dict(all_tickers, set([source_col_daily])|set([other_col_daily])|set(['var_day', 'var_tot']), future_date, num_future_days-1+num_days_history)

    # save the date that marks data not used for clustering, the number of days after this, and the full input history
    with open(f'{outdir}/date_and_history_df_dict.pkl', 'wb') as f:
        pickle.dump({'date':date, 'num_future_days':num_future_days, 'history_df_dict':history_df_dict}, f)
        
    # the same object handles augmented and basic HAR model by changing how we call fit_and_predict
    # print(history_df_dict[all_tickers[0]].head())
    # print(history_df_dict[tickers[0]].head())
    # print(history_df_dict[all_tickers[0]].tail())
    # print(history_df_dict[tickers[0]].tail())
    for key, val in history_df_dict.items():
        print(key, val.shape)
    ms_HAR_model = multiple_series_HAR(history_df_dict)

    cluster_set_daily = cluster_sets_daily[(source_col_daily, other_col_daily)]
    cluster_set_weekly = cluster_sets_weekly[(source_col_weekly, other_col_weekly)]
    cluster_set_monthly = cluster_sets_monthly[(source_col_monthly, other_col_monthly)]

    ms_HAR_preds = pd.DataFrame(index=history_df_dict[tickers[0]].iloc[-num_future_days-num_past_days:].index)
    basic_HAR_preds = pd.DataFrame(index=history_df_dict[tickers[0]].iloc[-num_future_days-num_past_days:].index)

    print(f'set everything up in {(time.time()-start):.2f}s')

    print(f'processing the basic and extended HAR models for {len(tickers)} tickers...')
    start = time.time()

    for j, ticker in enumerate(tickers): # have to do it like this since clustering is different at each time horizon in principle
                
        print(f'{j+1}/{len(tickers)}...')

        cluster_daily = cluster_set_daily.get_cluster_by_ticker(ticker)
        cluster_weekly = cluster_set_weekly.get_cluster_by_ticker(ticker)
        cluster_monthly = cluster_set_monthly.get_cluster_by_ticker(ticker)

        # the cols that go into the regressor are always the daily
        tickers_and_cols_in = {'daily': {}, 'weekly': {}, 'monthly': {}}
        tickers_and_cols_in['daily'][ticker] = [other_col_daily]
        tickers_and_cols_in['weekly'][ticker] = [other_col_daily]
        tickers_and_cols_in['monthly'][ticker] = [other_col_daily]
        for st in cluster_daily['sources']:
            tickers_and_cols_in['daily'][st] = [source_col_daily]
        for st in cluster_weekly['sources']:
            tickers_and_cols_in['weekly'][st] = [source_col_daily]
        for st in cluster_monthly['sources']:
            tickers_and_cols_in['monthly'][st] = [source_col_daily]

        tickers_and_cols_out = {ticker: [other_col_daily]}

        pred_arr = np.zeros(num_future_days+num_past_days)
        pred_arr_basic = np.zeros(num_future_days+num_past_days)
        for i in np.flip(np.arange(len(pred_arr))):
            pred_arr[i], _ = ms_HAR_model.fit_and_predict(tickers_and_cols_in, tickers_and_cols_out, window, num_days_prior=i, fit_model=LinearRegression)
            pred_arr_basic[i], _ = ms_HAR_model.fit_and_predict(tickers_and_cols_out, tickers_and_cols_out, window, num_days_prior=i, fit_model=LinearRegression)
        ms_HAR_preds[ticker] = pred_arr
        basic_HAR_preds[ticker] = pred_arr_basic

    with open(f'{outdir}/ms_HAR_preds.pkl', 'wb') as f:
        pickle.dump(ms_HAR_preds, f)
    with open(f'{outdir}/basic_HAR_preds.pkl', 'wb') as f:
        pickle.dump(basic_HAR_preds, f)

    print(f'processed the basic and extended HAR models in {(time.time()-start):.2f}s')

    print(f'processing the aggregated HAR models for {len(tickers)} tickers...')
    start = time.time()

    agg_HAR_model = aggregated_HAR(history_df_dict, cluster_sets_daily, cluster_sets_weekly, cluster_sets_monthly)
    
    for use_clustering in [False, True]:
        print(f'processing with use_clustering={use_clustering}...')
        agg_HAR_model.aggregate(tickers, [source_col_daily], [other_col_daily], hops=1, norm='left', use_clustering=use_clustering)
        agg_HAR_preds = pd.DataFrame(index=history_df_dict[tickers[0]].iloc[-num_future_days-num_past_days:].index)
        for j, ticker in enumerate(tickers):
            print(f'{j+1}/{len(tickers)}...')
            pred_arr = np.zeros(num_future_days+num_past_days)
            for i in np.flip(np.arange(len(pred_arr))):
                pred_arr[i], _ = agg_HAR_model.fit_and_predict(ticker, source_col_daily, other_col_daily, window, num_days_prior=i, hops=1, all_hops=True, norm='left', fit_model=LinearRegression)
            agg_HAR_preds[ticker] = pred_arr
        with open(f'{outdir}/agg_HAR_preds_{"use_clustering" if use_clustering else "no_clustering"}.pkl', 'wb') as f:
            pickle.dump(agg_HAR_preds, f)

    print(f'processed the aggregated HAR models in {(time.time()-start):.2f}s')
    print('done!')



if __name__ == '__main__':
    main()

    
    