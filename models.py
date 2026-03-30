import numpy as np
from copy import deepcopy
from sklearn.linear_model import LinearRegression
from correlations import unpack_correlation_dict

# basic HAR model for just one time series at a time
class basic_HAR():

    def __init__(self, history_df):
        self.df = history_df # a history df of just one ticker but potentially several columns
    
    # predicts the next day by default or num_days_prior days before this date
    # window is the number of previous days used to train the model before predicting the value at date
    def fit_and_predict(self, col, window, num_days_prior=0):

        min_index = len(self.df) - num_days_prior - window - 1
        if min_index < 22 - 1:
            raise ValueError('Window must not extend past start of history')
        
        if f'{col}_weekly' not in self.df.columns or f'{col}_monthly' not in self.df.columns:
            self.df[f'{col}_weekly'] = self.df[col].rolling(window=5).mean()
            self.df[f'{col}_monthly'] = self.df[col].rolling(window=22).mean()
        
        daily = np.array(self.df[col].iloc[min_index : min_index + window + 1])
        weekly = np.array(self.df[f'{col}_weekly'].iloc[min_index : min_index + window])
        monthly = np.array(self.df[f'{col}_monthly'].iloc[min_index : min_index + window])

        X_train = np.column_stack((daily[:-1], weekly, monthly)) # last elements for prediction
        y_train = np.array(daily[1:])
        model = LinearRegression().fit(X_train, y_train)

        return model.predict(np.column_stack((daily[-1], weekly[-1], monthly[-1]))), model



# extended HAR multiple to fit multiple time series at a time. 
# series can come from multiple tickers and/or columns (intended to be informed by clustering)
# can separately specify input and output tickers when fitting and predicting
# can specify certain cols from input tickers to act only at certain horizons (or ignore for them to all act on all horizons)
class multiple_series_HAR():
    
    def __init__(self, history_df_dict):
        self.df_dict = deepcopy(history_df_dict) # a dictionary of history dataframes, one for each ticker
        self.df_indices = None
        for df in history_df_dict.values():
            if self.df_indices is None:
                self.df_indices = df.index
            elif not df.index.equals(self.df_indices):
                raise ValueError('All history dataframes must have the same dates')

    def fit_and_predict(self, tickers_and_cols_in, tickers_and_cols_out, window, num_days_prior=0, fit_model=LinearRegression, **kwargs):
        
        min_index = len(self.df_indices) - num_days_prior - window - 1
        if min_index < 22 - 1:
            raise ValueError('Window must not extend past start of history')

        # if user does not specify daily, weekly, and monthly, assume they mean to use the same tickers for all three
        if set(tickers_and_cols_in.keys()) != {'daily', 'weekly', 'monthly'}:
            temp = {'daily': tickers_and_cols_in, 'weekly': tickers_and_cols_in, 'monthly': tickers_and_cols_in}
            tickers_and_cols_in = temp
        
        tot_num_cols = sum([sum([len(val) for val in tickers_and_cols_in[horizon].values()]) for horizon in tickers_and_cols_in.keys()])
        X_train = np.zeros((window, tot_num_cols))
        X_test = np.zeros((1, tot_num_cols))
        i = 0
        for horizon in tickers_and_cols_in.keys():
            for ticker in tickers_and_cols_in[horizon].keys():
                cols = tickers_and_cols_in[horizon][ticker]
                for col in cols:
                    col_horizon = f'{col}_{horizon}' if horizon != 'daily' else col
                    if col_horizon not in self.df_dict[ticker].columns:
                        w = 5 if horizon == 'weekly' else 22
                        self.df_dict[ticker][col_horizon] = self.df_dict[ticker][col].rolling(window=w).mean()
                    horizon_series = (self.df_dict[ticker][col_horizon].iloc[min_index : min_index + window + 1]).to_numpy()
                    X_train[:, i] = horizon_series[:-1]
                    X_test[:, i] = horizon_series[-1]
                    i += 1

                # daily = np.array(self.df_dict[ticker][col].iloc[min_index : min_index + window + 1])
                # weekly = np.array(self.df_dict[ticker][f'{col}_weekly'].iloc[min_index : min_index + window + 1])
                # monthly = np.array(self.df_dict[ticker][f'{col}_monthly'].iloc[min_index : min_index + window + 1])

                # X_train[:, i : i + 3] = np.column_stack((daily[:-1], weekly[:-1], monthly[:-1]))
                # X_test[:, i : i + 3] = np.column_stack((daily[-1], weekly[-1], monthly[-1]))
                # i += 3

        y_train = np.zeros((window, sum([len(cols) for cols in tickers_and_cols_out.values()])))
        j = 0
        for ticker in tickers_and_cols_out.keys():
            cols = tickers_and_cols_out[ticker]
            for col in cols:
                daily = np.array(self.df_dict[ticker][col].iloc[min_index + 1 : min_index + window + 1])
                y_train[:, j] = daily
                j += 1

        # model = LinearRegression().fit(X_train, y_train)
        model = fit_model(**kwargs).fit(X_train, y_train)

        return model.predict(X_test)[0], model


        
# alternative HAR extension that uses the full graphs via neighborhood aggregation
class aggregated_HAR(multiple_series_HAR):

    def __init__(self, history_df_dict, cluster_sets_daily, cluster_sets_weekly, cluster_sets_monthly):
        super().__init__(history_df_dict)
        # cluster_sets_horizon is indexed by (sc, oc) and holds a cluster_set for each index
        # cluster_sets also hold corr_dict
        self.cluster_sets_per_horizon = {'daily': cluster_sets_daily, 'weekly': cluster_sets_weekly, 'monthly': cluster_sets_monthly}
        self.source_tickers = list(cluster_sets_daily.values())[0].source_tickers
        self.other_tickers = list(cluster_sets_daily.values())[0].other_tickers

    # daily, weekly, monthly should not appear in source_cols or other_cols - handled automatically
    def aggregate(self, tickers, source_cols, other_cols, hops=1, norm='left', use_clustering=False):
        
        # do it this way so to_aggregate has same order as self
        st_to_aggregate_mask = np.isin(self.source_tickers, tickers)
        ot_to_aggregate_mask = np.isin(self.other_tickers, tickers)

        # tensors that hold time series with indices (col, time, ticker)
        source_r = np.zeros((len(source_cols), self.df_dict[self.source_tickers[0]].shape[0], len(self.source_tickers)))
        other_r = np.zeros((len(other_cols), self.df_dict[self.other_tickers[0]].shape[0], len(self.other_tickers)))
        for i, st in enumerate(self.source_tickers):
            source_r[:, :, i] = self.df_dict[st][source_cols].to_numpy().T
        for j, ot in enumerate(self.other_tickers):
            other_r[:, :, j] = self.df_dict[ot][other_cols].to_numpy().T

        for scidx, sc in enumerate(source_cols):
            for ocidx, oc in enumerate(other_cols):
                for horizon in ['daily', 'weekly', 'monthly']:
                    # temporary fix
                    if sc == 'OPCL' and oc == 'OPCL':
                        if horizon == 'daily':
                            cluster_col = 'OPCL'
                    elif sc == 'logpvCLCL' and oc == 'logpvCLCL':
                        if horizon == 'daily':
                            cluster_col = 'logpvCLCL'
                    if horizon == 'weekly':
                        cluster_col = 'logweeklyCLCL'
                    elif horizon == 'monthly':
                        cluster_col = 'logmonthlyCLCL'
                    corr_dict = deepcopy(self.cluster_sets_per_horizon[horizon][(cluster_col, cluster_col)].corr_dict)
                    if use_clustering:
                        for cluster in self.cluster_sets_per_horizon[horizon][(cluster_col, cluster_col)].get_clusters():
                            for st in cluster['sources']:
                                exclude_others = set(self.other_tickers) - set(cluster['others'])
                                for ot in exclude_others:
                                    corr_dict[st][ot] = 0

                    B, D_left_inv_sqrt, D_right_inv_sqrt, _, _ = unpack_correlation_dict(corr_dict)
                    
                    if norm == 'left':
                        other_from_source = D_right_inv_sqrt**2 @ B.T
                        source_from_other = D_left_inv_sqrt**2 @ B
                    elif norm == 'sym':
                        other_from_source = D_right_inv_sqrt @ B.T @ D_left_inv_sqrt
                        source_from_other = D_left_inv_sqrt @ B @ D_right_inv_sqrt
                    else:
                        raise NotImplementedError('norm options are "left" or "sym"')

                    source_aggregating_matrix = np.identity(len(self.source_tickers))
                    other_aggregating_matrix = np.identity(len(self.other_tickers))
                    for hop in range(1, hops + 1):
                        if hop % 2 == 1:
                            source_aggregating_matrix = source_aggregating_matrix @ source_from_other
                            other_aggregating_matrix = other_aggregating_matrix @ other_from_source
                            source_aggregate = source_aggregating_matrix @ other_r[ocidx, :, :].T # matrix multiply contracts ticker indices
                            other_aggregate = other_aggregating_matrix @ source_r[scidx, :, :].T
                        else:
                            source_aggregating_matrix = source_aggregating_matrix @ other_from_source
                            other_aggregating_matrix = other_aggregating_matrix @ source_from_other
                            source_aggregate = source_aggregating_matrix @ source_r[scidx, :, :].T
                            other_aggregate = other_aggregating_matrix @ other_r[ocidx, :, :].T
                        source_aggregate = source_aggregate[st_to_aggregate_mask, :]
                        other_aggregate = other_aggregate[ot_to_aggregate_mask, :]
                        for i, st in enumerate(self.source_tickers[st_to_aggregate_mask]):
                            self.df_dict[st][f'({sc},{oc})_{horizon}_aggregate{hop}'] = source_aggregate[i, :]
                            if horizon != 'daily':
                                w = 5 if horizon == 'weekly' else 22
                                self.df_dict[st][f'({sc},{oc})_{horizon}_aggregate{hop}'] = self.df_dict[st][f'({sc},{oc})_{horizon}_aggregate{hop}'].rolling(window=w).mean()
                        for j, ot in enumerate(self.other_tickers[ot_to_aggregate_mask]):
                            self.df_dict[ot][f'({sc},{oc})_{horizon}_aggregate{hop}'] = other_aggregate[j, :]
                            if horizon != 'daily':
                                w = 5 if horizon == 'weekly' else 22
                                self.df_dict[ot][f'({sc},{oc})_{horizon}_aggregate{hop}'] = self.df_dict[ot][f'({sc},{oc})_{horizon}_aggregate{hop}'].rolling(window=w).mean()



    def fit_and_predict(self, ticker, source_col, other_col, window, num_days_prior=0, hops=1, all_hops=True, norm='left', fit_model=LinearRegression, **kwargs):
        
        min_index = len(self.df_indices) - num_days_prior - window - 1
        if min_index < 22 - 1:
            raise ValueError('Window must not extend past start of history')

        is_source = ticker in self.source_tickers
        col = source_col if is_source else other_col
        if f'{col}_weekly' not in self.df_dict[ticker].columns:
            self.df_dict[ticker][f'{col}_weekly'] = self.df_dict[ticker][col].rolling(window=5).mean()
        if f'{col}_monthly' not in self.df_dict[ticker].columns:
            self.df_dict[ticker][f'{col}_monthly'] = self.df_dict[ticker][col].rolling(window=22).mean()

        if f'({source_col},{other_col})_daily_aggregate{hops}' not in self.df_dict[ticker].columns:
            raise ValueError('Aggregate not found. Run aggregate() first.')

        cols_X = [col, f'{col}_weekly', f'{col}_monthly']
        hops_range = np.arange(1, hops+1) if all_hops else np.array([hops])
        for hop in hops_range:
            cols_X.append(f'({source_col},{other_col})_daily_aggregate{hop}')
            cols_X.append(f'({source_col},{other_col})_weekly_aggregate{hop}')
            cols_X.append(f'({source_col},{other_col})_monthly_aggregate{hop}')

        X = (self.df_dict[ticker][cols_X].iloc[min_index : min_index + window + 1]).to_numpy()
        X_train = X[:-1, :]
        X_test = X[[-1], :]
        y_train = X[1:, [0]]

        # model = LinearRegression().fit(X_train, y_train)
        model = fit_model(**kwargs).fit(X_train, y_train)
        
        return model.predict(X_test)[0,0], model

        
        
        

        
