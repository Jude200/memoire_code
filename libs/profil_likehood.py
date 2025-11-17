import numpy as np
from scipy.optimize import minimize, brentq
from scipy.stats import chi2, genextreme
import matplotlib.pyplot as plt

# ----------------------------
# Fonctions utilitaires GEV
# ----------------------------
def neg_loglik_gev_from_mu_logsigma_xi(mu, log_sigma, xi, x):
    """
    Negative log-likelihood GEV for parameters (mu, log_sigma, xi).
    Uses Gumbel formula as limite si abs(xi) < eps.
    """
    sigma = np.exp(log_sigma)
    n = len(x)
    if sigma <= 0:
        return 1e12
    eps = 1e-8
    if abs(xi) < eps:
        # Gumbel limit: z = (x - mu) / sigma
        z = (x - mu) / sigma
        # log-likelihood (Gumbel)
        ll = -n*log_sigma - np.sum(z) - np.sum(np.exp(-z))
        return -ll
    # General xi
    t = 1 + xi * (x - mu) / sigma
    if np.any(t <= 0):
        return 1e12
    ll = -n * log_sigma - (1 + 1.0/xi) * np.sum(np.log(t)) - np.sum(t ** (-1.0/xi))
    return -ll

def gev_quantile(p, mu, sigma, xi):
    """Quantile function of GEV for probability p (0<p<1)."""
    if abs(xi) < 1e-12:
        return mu - sigma * np.log(-np.log(p))
    return mu + (sigma / xi) * ((-np.log(p)) ** (-xi) - 1.0)

# ----------------------------
# 1) Estimation MLE globale
# ----------------------------
def fit_gev_mle(x, verbose=False):
    x = np.asarray(x)
    # initial guess from scipy genextreme (note: scipy's shape c = -xi)
    try:
        c, loc, scale = genextreme.fit(x)
        xi0 = -c
        mu0 = loc
        sigma0 = scale
        if verbose:
            print("Initial guess from scipy.genextreme.fit -> mu0, sigma0, xi0:", mu0, sigma0, xi0)
    except Exception:
        mu0 = np.mean(x)
        sigma0 = np.std(x)
        xi0 = 0.1
        if verbose:
            print("Fallback initial guess -> mu0, sigma0, xi0:", mu0, sigma0, xi0)

    init = np.array([mu0, np.log(max(sigma0, 1e-6)), xi0])
    bounds = [(None, None), (-20, 20), (-5.0, 5.0)]  # mu unbounded, log_sigma bounded, xi bounded
    res = minimize(lambda params: neg_loglik_gev_from_mu_logsigma_xi(params[0], params[1], params[2], x),
                   init, method='L-BFGS-B', bounds=bounds,
                   options={'maxiter': 10000})

    if not res.success:
        print("Attention: MLE global n'a pas convergé:", res.message)

    mu_hat = res.x[0]
    sigma_hat = np.exp(res.x[1])
    xi_hat = res.x[2]
    loglik_hat = -res.fun
    return {'mu': mu_hat, 'sigma': sigma_hat, 'xi': xi_hat, 'loglik': loglik_hat, 'success': res.success, 'res': res}

# ----------------------------
# 2) Profile loglik for Q (reparametrization)
# ----------------------------
def make_profile_loglik_function(x, T, mle_result, cache_round=8):
    """
    Returns a function profile_loglik(psi) that returns the profiled log-likelihood
    for a fixed psi = Q_T (maximizing over sigma, xi).
    Uses reparametrization mu = psi - sigma/xi * (y_p**(-xi) - 1) (xi!=0)
    or mu = psi + sigma*log(-log(p)) for xi->0.
    """
    p = 1.0 - 1.0 / float(T)
    y_p = -np.log(p)
    sigma_hat = mle_result['sigma']
    xi_hat = mle_result['xi']
    loglik_hat = mle_result['loglik']
    cache = {}

    def profile_loglik(psi):
        key = round(float(psi), cache_round)
        if key in cache:
            return cache[key]
        # objective for fixed psi: minimize negative loglik over (log_sigma, xi)
        def negll_logsigma_xi(params):
            log_sigma, xi = params[0], params[1]
            sigma = np.exp(log_sigma)
            # compute mu from psi, sigma, xi
            if abs(xi) < 1e-8:
                mu = psi + sigma * np.log(-np.log(p))  # limit xi -> 0: mu = Q + sigma ln(-ln p)
            else:
                try:
                    mu = psi - (sigma / xi) * (y_p ** (-xi) - 1.0)
                except Exception:
                    return 1e12
            # compute neg log-likelihood
            val = neg_loglik_gev_from_mu_logsigma_xi(mu, log_sigma, xi, x)
            return val

        init2 = np.array([np.log(max(sigma_hat, 1e-6)), xi_hat])
        bds2 = [(-20, 20), (-5.0, 5.0)]
        r = minimize(negll_logsigma_xi, init2, method='L-BFGS-B', bounds=bds2,
                     options={'maxiter': 5000})
        if not r.success:
            # si pas de convergence, on renvoie une log-vraisemblance très basse pour signifier "interdit"
            prof_ll = -1e9
        else:
            prof_ll = -r.fun
        cache[key] = prof_ll
        return prof_ll

    return profile_loglik

# ----------------------------
# 3) Trouver IC par racines de W(psi) - chi2_crit
# ----------------------------
def profile_ci_for_Q(x, T=100, alpha=0.05, verbose=False, plot=False):
    # Fit global MLE
    mle = fit_gev_mle(x, verbose=verbose)
    loglik_hat = mle['loglik']
    mu_hat, sigma_hat, xi_hat = mle['mu'], mle['sigma'], mle['xi']
    p = 1.0 - 1.0 / float(T)
    Q_hat = gev_quantile(p, mu_hat, sigma_hat, xi_hat)
    if verbose:
        print("MLE:", mu_hat, sigma_hat, xi_hat, " -> Q_hat =", Q_hat)

    profile_loglik = make_profile_loglik_function(x, T, mle)
    crit = chi2.ppf(1 - alpha, df=1)

    # function to find root: f(psi) = W(psi) - crit where W = 2*(loglik_hat - prof_ll)
    def f_psi(psi):
        prof_ll = profile_loglik(psi)
        W = 2.0 * (loglik_hat - prof_ll)
        return W - crit

    # bracketing
    x_range = np.max(x) - np.min(x)
    if x_range <= 0:
        x_range = max(abs(np.max(x)), 1.0)
    psi_min = Q_hat - 10.0 * x_range
    psi_max = Q_hat + 10.0 * x_range

    # try to bracket left root in [psi_min, Q_hat] and right root in [Q_hat, psi_max]
    left_root = None
    right_root = None

    # helper to expand bracket if necessary
    def bracket_and_root(a, b):
        fa = f_psi(a)
        fb = f_psi(b)
        # if signs are the same, try expanding
        expand_factor = 2.0
        attempts = 0
        while fa * fb > 0 and attempts < 12:
            # expand outward
            a = a - (b - a) * expand_factor
            b = b + (b - a) * expand_factor
            fa = f_psi(a)
            fb = f_psi(b)
            attempts += 1
        if fa * fb > 0:
            return None
        try:
            root = brentq(f_psi, a, b, xtol=1e-6, rtol=1e-6, maxiter=200)
            return root
        except Exception as e:
            # brentq failed
            return None

    # For left side: bracket [psi_min, Q_hat - tiny]
    left = bracket_and_root(psi_min, Q_hat - 1e-12)
    right = bracket_and_root(Q_hat + 1e-12, psi_max)

    # fallback to grid scan if brentq fails
    if left is None or right is None:
        # grid
        grid = np.linspace(psi_min, psi_max, 400)
        Wgrid = []
        for psi in grid:
            prof_ll = profile_loglik(psi)
            W = 2.0 * (loglik_hat - prof_ll)
            Wgrid.append(W)
        Wgrid = np.array(Wgrid)
        # indices where W <= crit
        ok_idx = np.where(Wgrid <= crit)[0]
        if ok_idx.size > 0:
            psi_lower = np.interp(crit, Wgrid[:ok_idx[0]+1][::-1], grid[:ok_idx[0]+1][::-1])
            psi_upper = np.interp(crit, Wgrid[ok_idx[-1]:][::-1], grid[ok_idx[-1]:][::-1])
            left = grid[ok_idx[0]]
            right = grid[ok_idx[-1]]
            # better: refine edges by local brentq near those grid points
            try:
                left = brentq(f_psi, grid[max(0, ok_idx[0]-2)], grid[ok_idx[0]+2])
            except Exception:
                left = grid[ok_idx[0]]
            try:
                right = brentq(f_psi, grid[max(0, ok_idx[-1]-2)], grid[min(len(grid)-1, ok_idx[-1]+2)])
            except Exception:
                right = grid[ok_idx[-1]]
        else:
            # no finite interval found
            if verbose:
                print("Aucune intersection W(psi)=crit trouvée sur la grille -> intervalle non borné ou extrême")
            left = None
            right = None

    if plot:
        # plot W(psi)
        psi_plot = np.linspace(max(psi_min, Q_hat - 5.0*x_range), min(psi_max, Q_hat + 5.0*x_range), 300)
        Wplot = np.array([2.0 * (loglik_hat - profile_loglik(psi)) for psi in psi_plot])
        plt.figure(figsize=(8,4))
        plt.plot(psi_plot, Wplot, label='W(psi)')
        plt.axhline(crit, color='k', linestyle='--', label=f'chi2 crit = {crit:.3f}')
        plt.axvline(Q_hat, color='C1', linestyle=':', label=f'Q_hat={Q_hat:.3f}')
        if left is not None:
            plt.axvline(left, color='C2', linestyle='-', label=f'CI lower={left:.3f}')
        if right is not None:
            plt.axvline(right, color='C3', linestyle='-', label=f'CI upper={right:.3f}')
        plt.legend()
        plt.xlabel('psi (Q_T)')
        plt.ylabel('W(psi)')
        plt.title(f'Profile likelihood ratio W(psi) (T={T}, alpha={alpha})')
        plt.grid(True)
        plt.show()

    return {'Q_hat': Q_hat, 'lower': left, 'upper': right, 'mle': mle, 'crit': crit}

# ----------------------------
# Class ProfileLikelihood for backward compatibility
# ----------------------------
class ProfileLikelihood:
    """
    Backward compatible class wrapper for profile likelihood analysis.
    """
    def __init__(self, data: np.ndarray, verbose: bool = False):
        self.data = np.asarray(data)
        self.verbose = verbose
        self.n = len(data)
        
    def neg_log_likelihood_gev(self, params):
        """Negative log-likelihood for GEV distribution."""
        mu, sigma, xi = params
        return neg_loglik_gev_from_mu_logsigma_xi(mu, np.log(sigma), xi, self.data)
    
    @staticmethod
    def gev_quantile(p, params):
        """Quantile function of GEV for probability p (0 < p < 1)"""
        if not (0 < p < 1):
            raise ValueError("Probability p must be between 0 and 1.")
        mu, sigma, xi = params
        return gev_quantile(p, mu, sigma, xi)

    def _fit_gev_mle(self):
        """Fit GEV using MLE."""
        mle_result = fit_gev_mle(self.data, verbose=self.verbose)
        params = (mle_result['mu'], mle_result['sigma'], mle_result['xi'])
        loglik_max = mle_result['loglik']
        return params, loglik_max
    
    def profile_ci_quantile(self, T=100, alpha=0.05, plot=False):
        """
        Compute profile likelihood confidence interval for T-year return level.
        
        Parameters:
        -----------
        T : float
            Return period (years)
        alpha : float
            Significance level (default 0.05 for 95% CI)
        plot : bool
            Whether to plot the profile likelihood ratio
            
        Returns:
        --------
        dict : Dictionary containing Q_hat, lower, upper bounds and MLE results
        """
        return profile_ci_for_Q(self.data, T=T, alpha=alpha, verbose=self.verbose, plot=plot)
