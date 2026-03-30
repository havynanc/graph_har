import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from data_utils import make_history_dataframe_dict

# class to calculate and store correlations between tickers
# can also generate fake correlations from gaussian noise to test significance of results (not sure if fake_fast valid for spearman)
class ticker_correlations():

    def __init__(self, source_tickers, other_tickers, date, num_days_prior, fake=False, fake_seed=67):
        self.source_tickers = source_tickers
        self.other_tickers = other_tickers
        self.date = date
        self.num_days_prior = num_days_prior
        self.fake = fake
        self.rng = np.random.default_rng(fake_seed) # only relevant if fake=True
        self.source_history_df_dict = {ticker: None for ticker in source_tickers}
        self.other_history_df_dict = {ticker: None for ticker in other_tickers}
        self.d = {}

    # builds the history dicts for the tickers at the specified columns
    # if a ticker is already present, it will update/add the specified columns
    # if fake=True, it will generate a new set of fake data for the tickers (obeying overwrite)
    def build_history_dicts(self, source_cols, other_cols, source_tickers=None, other_tickers=None, overwrite=True):

        if source_tickers is None:
            source_tickers = self.source_tickers
        if other_tickers is None:
            other_tickers = self.other_tickers

        new_source_history_df_dict = make_history_dataframe_dict(source_tickers, source_cols, self.date, self.num_days_prior, fake=self.fake, rng=self.rng)
        new_other_history_df_dict = make_history_dataframe_dict(other_tickers, other_cols, self.date, self.num_days_prior, fake=self.fake, rng=self.rng)
        
        for ticker in self.source_history_df_dict.keys():
            if self.source_history_df_dict[ticker] is None:
                self.source_history_df_dict[ticker] = new_source_history_df_dict[ticker]
            else:
                new_cols = source_cols if overwrite else [col for col in source_cols if col not in self.source_history_df_dict[ticker].columns]
                for col in new_cols:
                    self.source_history_df_dict[ticker][col] = new_source_history_df_dict[ticker][col]

        for ticker in self.other_history_df_dict.keys():
            if self.other_history_df_dict[ticker] is None:
                self.other_history_df_dict[ticker] = new_other_history_df_dict[ticker]
            else:
                new_cols = other_cols if overwrite else [col for col in other_cols if col not in self.other_history_df_dict[ticker].columns]
                for col in new_cols:
                    self.other_history_df_dict[ticker][col] = new_other_history_df_dict[ticker][col]

    # helper to calculate correlations
    # sample time series every skip_every days       
    def _correlations(self, source_col, other_col, source_tickers, other_tickers, metric='pearson', skip_every=1, fake_fast=False):
        if not fake_fast:
            source_input = [self.source_history_df_dict[st][source_col].to_numpy().T for st in source_tickers]
            other_input = [self.other_history_df_dict[ot][other_col].to_numpy().T for ot in other_tickers]
            # pandas corr is slower but automatically excludes nans
            # we have enough tickers such that we opt to discard tickers with any nans instead before giving them to this class
            # if a nan creeps through, it will break the SVD later
            # corr_matrix = pd.DataFrame(np.vstack(source_input + other_input).T, columns=source_tickers+other_tickers).corr().to_numpy()
            corr_input = np.vstack(source_input + other_input)[:, ::skip_every]
            if metric == 'pearson':
                corr_matrix = np.corrcoef(corr_input)
            elif metric == 'spearman':
                corr_matrix = spearmanr(corr_input, axis=1, nan_policy='raise')[0]
            else:
                raise NotImplementedError(f'Metric {metric} not implemented')
            correlations = {source_ticker : {other_ticker : corr_matrix[i, len(source_tickers)+j] for j, other_ticker in enumerate(other_tickers)} for i, source_ticker in enumerate(source_tickers)}
        else:
            # fall back on sample correlation being asymptotically normal to speed up random MC
            # independent sample drawn every time this function is called
            bipartite_corr_matrix = self.rng.standard_normal((len(source_tickers), len(other_tickers))) / np.sqrt(np.ceil(self.num_days_prior/skip_every)-1)
            correlations = {source_ticker : {other_ticker : bipartite_corr_matrix[i, j] for j, other_ticker in enumerate(other_tickers)} for i, source_ticker in enumerate(source_tickers)}
        return correlations
        
    # correlations are stored as a layered dict, so this function adds requested correlations without destroying old correlations
    def calculate_correlations(self, source_cols, other_cols, source_tickers=None, other_tickers=None, metric='pearson', skip_every=1, fake_fast=False):

        if source_tickers is None:
            source_tickers = self.source_tickers
        if other_tickers is None:
            other_tickers = self.other_tickers

        if fake_fast:
            assert self.fake, 'fake_fast mode is only available for fake data'
        else:
            for key in source_tickers:
                assert key in self.source_history_df_dict.keys(), f'Ticker {key} not found in source history dict. Make sure to run build_histroy_dicts first'
                assert set(source_cols).issubset(set(self.source_history_df_dict[key].keys())), f'Columns {set(source_cols) - set(self.source_history_df_dict[key].keys())} not found in ticker {key} of source history dict. Make sure to run build_history_dicts first.'
            for key in other_tickers:
                assert key in self.other_history_df_dict.keys(), f'Ticker {key} not found in other history dict. Make sure to run build_histroy_dicts first'
                assert set(other_cols).issubset(set(self.other_history_df_dict[key].keys())), f'Columns {set(other_cols) - set(self.other_history_df_dict[key].keys())} not found in ticker {key} of other history dict. Make sure to run build_history_dicts first.'
        
        for sc in source_cols:
            for oc in other_cols:
                correlations = self._correlations(sc, oc, source_tickers, other_tickers, metric=metric, skip_every=skip_every, fake_fast=fake_fast)
                if (sc, oc) in self.d.keys():
                    self.d[(sc, oc)].update(correlations)
                else:
                    self.d[(sc, oc)] = correlations

    # gives a dict of corr coefficients accessed like corrs[source_ticker][other_ticker]
    def get_correlations(self, source_col, other_col):
        try:
            return self.d[(source_col, other_col)]
        except:
            raise ValueError(f'Correlations for {source_col} and {other_col} not calculated. Use calculate_correlations() first.') 
        
        

        

# function to convert correlation dict to matrix, compute normalization matrices, and retain labels
# takes absolute value of B since this is only useful when using it as a nonnegative graph
# a little redundant with how the dict is made by first packing a matrix, but that makes it less risky to transport
def unpack_correlation_dict(correlations):
    source_tickers = np.array(list(correlations.keys()))
    other_tickers = np.array(list(correlations[source_tickers[0]].keys()))
    B = np.zeros((len(source_tickers), len(other_tickers)))
    for i, source_ticker in enumerate(source_tickers):
        for j, other_ticker in enumerate(other_tickers):
            B[i, j] = correlations[source_ticker][other_ticker]
    B = np.abs(B)
    D_left_inv_sqrt = np.diag(1/np.sqrt(np.sum(B, axis=1)))
    D_right_inv_sqrt = np.diag(1/np.sqrt(np.sum(B, axis=0)))
    return B, D_left_inv_sqrt, D_right_inv_sqrt, source_tickers, other_tickers