import numpy as np
from numpy.linalg import svd
from sklearn.cluster import KMeans
from copy import deepcopy
from correlations import unpack_correlation_dict

# sym: symmetric normalized laplacian D^-1/2 L D^-1/2 (with rescaling of the u and v by dimension)
# left: left normalized laplacian D^-1 L
# right: right normalized laplacian L D^-1
# removed raw laplacian because it is not effective due to dimension asymmetry and does not decompose into an SVD problem
MODES = {'sym', 'left', 'right'}

# object that holds the output of a clustering algorithm
# mode, date, num_days_prior, corr_dict are not necessarily functional, just for optional bookkeeping
class cluster_set():

    def __init__(self, kmeans, tickers, is_ticker_source, ticker_coords, mode=None ,date=None, num_days_prior=None, corr_dict=None):
        self.kmeans = kmeans
        # wrap the important kmeans output
        self.cluster_labels = kmeans.labels_
        self.cluster_centers = kmeans.cluster_centers_
        self.num_clusters = kmeans.n_clusters
        self.inertia = kmeans.inertia_
        self.tickers = tickers
        self.is_ticker_source = is_ticker_source
        self.source_tickers = tickers[is_ticker_source]
        self.other_tickers = tickers[~is_ticker_source]
        self.ticker_coords = ticker_coords
        self.mode = mode
        self.date = date
        self.num_days_prior = num_days_prior
        self.corr_dict = deepcopy(corr_dict)
    
    def get_cluster(self, cluster_index):
        sources = self.tickers[(self.cluster_labels == cluster_index) & self.is_ticker_source]
        others = self.tickers[(self.cluster_labels == cluster_index) & ~self.is_ticker_source]
        return {'sources': sources, 'others': others}

    def get_clusters(self):
        return [self.get_cluster(i) for i in range(self.num_clusters)]
    
    def get_cluster_by_ticker(self, ticker):
        return self.get_cluster(self.cluster_labels[np.where(self.tickers == ticker)[0][0]])

    def get_ticker_coords(self, tickers):
        return self.ticker_coords[np.isin(self.tickers, tickers), :]

    # useful for saving tickers that are relevant downstream but were not used to find cluster centers
    # cluster membership is by default determined by fitting to the existing kmeans object (without modifying it)
    #     if specified, manual_pairing (1d arr of preexisting tickers) specifies which cluster the new tickers will join by specifying a preexisting member
    def append_tickers(self, tickers, is_ticker_source, ticker_coords, manual_pairing=None):
        self.tickers = np.concatenate((self.tickers, tickers))
        self.is_ticker_source = np.concatenate((self.is_ticker_source, is_ticker_source))
        self.ticker_coords = np.vstack((self.ticker_coords, ticker_coords))
        if manual_pairing is None:
            self.cluster_labels = np.concatenate((self.cluster_labels, self.kmeans.predict(ticker_coords)))
        else:
            manual_labels = self.cluster_labels[np.isin(self.tickers, manual_pairing)]
            self.cluster_labels = np.concatenate((self.cluster_labels, manual_labels))
        



# object that embeds takes in a correlation dict and can then embed the tickers into a vector space according to several modes
# the embedding can then generate cluster sets
class cluster_generator():

    # modes argument is non-binding, it just will store those embeddings at initialization instead of waiting for them to be requested by generate_cluster_set
    # date and num_days_prior are not functional, just for optional bookkeeping
    def __init__(self, corr_dict, modes=None, date=None, num_days_prior=None):

        # bipartite adjacency matrix B (wide); full adj matrix is A = [[0, B], [B.T, 0]]
        # D_left and D_right degree matrices; full laplacian is L = D - A = [[D_left, -B], [-B.T, D_right]]
        # full sym normalized laplacian is L_norm = D^(-1/2) L D^(-1/2) = [[I, -B_sym], [-B_sym.T, I]]
        self.corr_dict = deepcopy(corr_dict)
        self.B, self.D_left_inv_sqrt, self.D_right_inv_sqrt, self.source_tickers, self.other_tickers = unpack_correlation_dict(self.corr_dict)
        self.B_sym = self.D_left_inv_sqrt @ self.B @ self.D_right_inv_sqrt

        self.tickers = np.concatenate((self.source_tickers, self.other_tickers))
        self.is_ticker_source = np.array([True] * len(self.source_tickers) + [False] * len(self.other_tickers))

        # number of nontrivial eigenvectors is always min(n, m) - 1
        self.max_dim = min(len(self.source_tickers), len(self.other_tickers)) - 1
        self.stored_embeddings = {mode: {} for mode in MODES}
        self.date = date
        self.num_days_prior = num_days_prior

        if modes is not None and len(modes) > 0:
            for mode in modes:
                self._store_embedding(mode)
    


    def _store_embedding(self, mode):

        assert mode in MODES, f'Must cluster with a valid mode. Choose from {MODES}.'
  
        # Normalizing the laplacian by the degree matrix counteracts the ETF nodes dominating with their high degrees
        # (clustering is done on a type of RELATIVE correlation here)
        # This normalization also lets us diagonalize by instead SVDing the sym normalized bipartite adjacency matrix
        # The exact type of normalization impacts the embedding vectors but not the singular values

        # s is natively in non-increasing order
        # nontrivial sym normalized laplacian eigenvectors are concatenations (u, v) with eigenvalues 1 - s
        #     rescale sym case u and v so that rows have comparable magnitude
        #     ((u, -v) with 1 + s are also eigenvectors but embed trivially relative to above)
        #     (normalized laplacian also has a ton of 1 eigenvalues corresponding to 0 singular values that the clustering cannot distinguish anyway)
        # trivial 0 eigenvalue becomes largest 1 singular value and is discarded
        U, s, VT = svd(self.B_sym, full_matrices=False)
        V = VT.T
        if mode == 'sym':
            U = U * np.sqrt(len(self.source_tickers))
            V = V * np.sqrt(len(self.other_tickers))
        elif mode == 'left':
            U = self.D_left_inv_sqrt @ U
            V = self.D_right_inv_sqrt @ V
        elif mode == 'right':
            U = np.linalg.inv(self.D_left_inv_sqrt) @ U
            V = np.linalg.inv(self.D_right_inv_sqrt) @ V
        else:
            raise NotImplementedError(f'Mode {mode} not implemented.')
        vectors = np.concatenate((U[:, 1:], V[:, 1:]), axis=0)

        self.stored_embeddings[mode]['values'] = s[1:]
        self.stored_embeddings[mode]['vectors'] = vectors


    # generate clusters from embedding
    # subset determines which tickers are used for fitting the cluster centers, but all tickers are given a membership
    # max_corr_pairing forces the tickers not in subset to be given membership according to whichever ticker in subset has the highest (appropriately normalized) correlation with it
    def generate_cluster_set(self, n_clusters, n_dims, mode, subset=None, max_corr_pairing=False, **kwargs):

        if n_dims > self.max_dim or n_dims < 1:
            raise ValueError(f'n_dims must be between 1 and {self.max_dim}')
        if mode not in self.stored_embeddings.keys():
            self._store_embedding(mode)

        tickers = self.tickers.copy()
        is_ticker_source = self.is_ticker_source.copy()
        embedding_vectors = self.stored_embeddings[mode]['vectors'][:, :n_dims].copy()
        manual_pairing = None
        if subset == 'source':
            tickers = tickers[self.is_ticker_source]
            is_ticker_source = np.ones(len(tickers), dtype=bool)
            embedding_vectors = embedding_vectors[self.is_ticker_source, :]
            if max_corr_pairing:
                B_left = self.D_left_inv_sqrt**2 @ self.B
                manual_pairing = self.other_tickers[np.argmax(B_left, axis=0)]
        elif subset == 'other':
            tickers = tickers[~self.is_ticker_source]
            is_ticker_source = np.zeros(len(tickers), dtype=bool)
            embedding_vectors = embedding_vectors[~self.is_ticker_source, :]
            if max_corr_pairing:
                B_right = self.B @ self.D_right_inv_sqrt**2
                manual_pairing = self.source_tickers[np.argmax(B_right, axis=1)]
        
        kmeans = KMeans(n_clusters=n_clusters, **kwargs).fit(embedding_vectors)
        cs = cluster_set(kmeans, tickers, is_ticker_source, embedding_vectors, mode=mode, date=self.date, num_days_prior=self.num_days_prior, corr_dict=self.corr_dict)
        if subset == 'source':
            cs.append_tickers(self.other_tickers, np.zeros(len(self.other_tickers), dtype=bool), self.stored_embeddings[mode]['vectors'][~self.is_ticker_source, :n_dims], manual_pairing=manual_pairing)
        elif subset == 'other':
            cs.append_tickers(self.source_tickers, np.ones(len(self.source_tickers), dtype=bool), self.stored_embeddings[mode]['vectors'][self.is_ticker_source, :n_dims], manual_pairing=manual_pairing)
        
        return cs


        
    