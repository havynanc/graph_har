# tickers and modes should be sets and cols should be a list, but I think any iterable should work for either

cols = ['OPCL', 'ret_night', 'logpvCLCL', 'logweeklyCLCL', 'logmonthlyCLCL', 'var_tot', 'var_day', 'var_overnight', 'var_opcl']

# clustering modes to be passed to the cluster_generator constructor (non-binding, modes can be specified after making the generator)
modes = {'left'}

exclude_source_tickers = True # determines if the following set is telling what to exclude or what to include
source_tickers = {}

exclude_other_tickers = True # determines if the following set is telling what to exclude or what to include
other_tickers = {}

# details for how correlations are calculated
# good practice to set skip_every to 1, 5, or 22 depending on the time horizon this clustering focuses on
metric = 'pearson'
skip_every = 22