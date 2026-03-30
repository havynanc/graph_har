import numpy as np

class mc_random_spectra():

    def __init__(self, spectra=None):
        # name -> array of eigenvalues (axis 0 for samples, axis 1 for eigenvalues within a sample)
        self.d = {}
        if spectra is not None:
            self.add_spectra(spectra)
        
    def add_spectra(self, spectra_dict):
        for v in spectra_dict.values():
            assert type(v) is np.ndarray,'spectrum values must be numpy arrays of singular values'
            assert v.ndim == 2, 'spectrum values must be 2d numpy arrays of dimension (n_samples, n_singular_values)'
        self.d.update(spectra_dict)
    
    def get_spectrum(self, name):
        return self.d[name]

    def get_all_spectra(self):
        return self.d

    # calculate error on quantile estimate
    # number of events below the true quantile is binomially distributed
    # we approximate this as normal, should be good for high enough stats
    # then the number of events is converted to an error on the sample probability content
    # then the quantiles corresponding to this error are calculated
    def get_quantile(self, name, alpha, individual=False):
        axis = 0 if individual else None
        q = np.quantile(self.d[name], alpha, axis=axis)
        n = self.d[name].shape[0]
        if n * alpha < 10 or n * (1-alpha) < 10:
            print(f'WARNING: possibly low statistics for normal approximation of binomial distribution for spectrum {name} (n={n}, alpha={alpha}). Errors may be off')
        alpha_error = np.sqrt(n*alpha*(1-alpha))/n
        error_up = np.quantile(self.d[name], alpha + alpha_error, axis=axis) - q
        error_down = q - np.quantile(self.d[name], alpha - alpha_error, axis=axis)
        return q, error_up, error_down