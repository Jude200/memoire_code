import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import minimize
from scipy.stats import genextreme, chi2

# === Données ===
data = np.array([...])  # tes maxima annuels

# sort data
data = np.sort(data)[::-1]

# === 1. Estimation MLE des paramètres GEV ===
shape, loc, scale = genextreme.fit(data)
loglik_max = np.sum(genextreme.logpdf(data, shape, loc=loc, scale=scale))

# === 2. Définition période de retour ===
T_list = [2, 5, 10, 20, 50, 100, 200]
alpha = 0.05
chi2_crit = chi2.ppf(1-alpha, df=1)

# === Fonction de log-vraisemblance (paramétrée par Q_T) ===
def gev_loglik(data, Q, T, sigma, xi):
    # Reparamétrisation : mu = f(Q, sigma, xi)
    p = 1 - 1/T
    if abs(xi) > 1e-6:
        mu = Q - (sigma/xi) * ((-np.log(p))**(-xi) - 1)
    else:
        mu = Q - sigma * np.log(-np.log(p))
    return np.sum(genextreme.logpdf(data, xi, loc=mu, scale=sigma))

def profile_loglik(data, Q, T):
    def neg_loglik(params):
        sigma, xi = params
        if sigma <= 0:
            return 1e6
        return -gev_loglik(data, Q, T, sigma, xi)
    res = minimize(neg_loglik, [scale, shape], method="Nelder-Mead")
    return -res.fun

# === 3. Calcul de l’IC pour chaque T ===
results = {}
for T in T_list:
    # Estimation centrale Q_hat
    p = 1 - 1/T
    Q_hat = genextreme.ppf(p, shape, loc=loc, scale=scale)

    # Profil autour de Q_hat
    grid = np.linspace(0.7*Q_hat, 1.3*Q_hat, 50)
    W_vals = []
    for Q in grid:
        ll_p = profile_loglik(data, Q, T)
        W = 2*(loglik_max - ll_p)
        W_vals.append(W)
    W_vals = np.array(W_vals)

    # Trouver bornes IC (points où W(Q)=chi2_crit)
    mask = W_vals <= chi2_crit

    if np.any(mask):
        lower = grid[mask][0]
        upper = grid[mask][-1]
    else:
        lower = upper = Q_hat

    results[T] = (Q_hat, lower, upper)

# === 4. Courbe ajustée + IC ===
T_plot = np.logspace(0.3, 3, 200)
p_plot = 1 - 1/T_plot
Q_plot = genextreme.ppf(p_plot, shape, loc=loc, scale=scale)

# Extraire bandes IC
Q_lower = [results[T][1] for T in T_list]
Q_upper = [results[T][2] for T in T_list]

# === 5. Graphique ===
plt.figure(figsize=(9,6))

# Points empiriques (ordre de Weibull)
T_emp = (len(data)+1)/(np.arange(1, len(data)+1))
Q_emp = np.sort(data)
plt.scatter(T_emp, Q_emp, color="k", label="Crues observées")

# Courbe ajustée
plt.plot(T_plot, Q_plot, "b--", label="Ajustement GEV")

# Bande IC (interpolation)
plt.fill_between(T_list, Q_lower, Q_upper, color="blue", alpha=0.3, label="IC 95%")

plt.xscale("log")
plt.xlabel("Période de retour T (années)")
plt.ylabel("Débit annuel maximal (m³/s)")
plt.title("Analyse fréquentielle avec intervalle de confiance (Profile Likelihood)")
plt.legend()
plt.grid(True, which="both", ls="--", alpha=0.5)
plt.show()
