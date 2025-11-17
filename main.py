import numpy as np
import pandas as pd
from tqdm import tqdm

from libs.profil_likehood import ProfileLikelihood, profile_ci_for_Q
from libs.plot import plot_ic

# Charger les données
annual_max_flow = pd.read_csv('data/csv/annual_max_flows.csv', parse_dates=True)['flow']

# Trier les débits maximaux annuels par ordre décroissant
sorted_flows = annual_max_flow.sort_values(ascending=False)

# n est le nombre total d'années dans notre échantillon
n = len(sorted_flows)

# Créer un tableau pour les rangs, de 1 à n
ranks = np.arange(1, n + 1)

# Calculer la période de retour empirique avec la formule de Weibull T = (n+1)/m
return_periods = (n + 1) / ranks

# Pour un graphique plus lisse, nous allons interpoler les périodes de retour
smooth_return_periods = np.linspace(1.2, 200, 200)

# Périodes de retour cibles pour l'affichage
# Ces valeurs sont souvent utilisées dans les études hydrologiques pour représenter des crues significatives
target_return_periods = np.array([2, 5, 10, 20, 50, 100])

print("Calcul des intervalles de confiance par vraisemblance profile...")
print(f"Nombre de points de données: {n}")
print(f"Période de retour max empirique: {max(return_periods):.1f} ans")

lower_ci = []
upper_ci = []
quantile_estimates = []

pl = ProfileLikelihood(sorted_flows, verbose=True)

# Obtenir les paramètres MLE pour la courbe d'ajustement
mle_result = pl._fit_gev_mle()
mle_params = mle_result[0]  # (mu, sigma, xi)
print(f"\nParamètres MLE GEV:")
print(f"  μ (location) = {mle_params[0]:.3f}")
print(f"  σ (scale) = {mle_params[1]:.3f}")
print(f"  ξ (shape) = {mle_params[2]:.3f}")

for T in tqdm(smooth_return_periods, desc="Calcul des IC"):
    r = profile_ci_for_Q(annual_max_flow.values, T, alpha=0.05)
    
    # {'Q_hat': Q_hat, 'lower': left, 'upper': right, 'mle': mle, 'crit': crit}
    quantile_estimates.append(r['Q_hat'])
    lower_ci.append(r['lower'])
    upper_ci.append(r['upper'])


# Créer le graphique
print("\nCréation du graphique...")
plot_ic(sorted_flows, return_periods, smooth_return_periods, lower_ci, upper_ci, 
        mle_params=mle_params, model_name='GEV', 
        save_path='figures/fig_profile_likelihood_ci.png')

print("Analyse terminée!")
print("Le graphique a été sauvegardé dans 'figures/fig_profile_likelihood_ci.png'")
    
    

# \begin{table}[H]
# \centering
# \caption{Débits de conception avec intervalles de confiance à 95\% (Bootstrap)}
# \label{tab:confidence_intervals_final}
# \begin{tabular}{cccccc}
# \toprule
# \textbf{Période} & \textbf{Débit} & \textbf{Borne} & \textbf{Borne} & \textbf{Largeur} \\
# \textbf{retour} & \textbf{estimé} & \textbf{inf. 95\%} & \textbf{sup. 95\%} & \textbf{IC}  \\
# \textbf{(ans)} & \textbf{(m$^3$/s)} & \textbf{(m$^3$/s)} & \textbf{(m$^3$/s)} & \textbf{(m$^3$/s)}  \\
# \midrule
# 2 & 619.2 & 513.5 & 707.1 & 194.3 \\
# 5 & 814.4 & 726.5 & 887.2 & 160.9 \\
# 10 & 882.3 & 798.4 & 990.1 & 191.5 \\
# 20 & 920.4 & 823.5 & 1073.6 & 247.1 \\
# 50 & 947.1 & 835.5 & 1162.6 & 325.9  \\
# 100 & \textbf{957.8} & \textbf{839.8} & \textbf{1229.2} & \textbf{384.6}  \\
# 200 & 964.1 & 841.4 & 1288.7 & 445.0 \\
# \bottomrule
# \end{tabular}
# \end{table}

latex = r"""
   \begin{table}[H]
        \centering
        \caption{Débits de conception avec intervalles de confiance à 95\% (Bootstrap)}
        \label{tab:confidence_intervals_final}
        \begin{tabular}{cccccc}
        \toprule
        \textbf{Période} & \textbf{Débit} & \textbf{Borne} & \textbf{Borne} & \textbf{Largeur} \\
        \textbf{retour} & \textbf{estimé} & \textbf{inf. 95\%} & \textbf{sup. 95\%} & \textbf{IC}  \\
        \textbf{(ans)} & \textbf{(m$^3$/s)} & \textbf{(m$^3$/s)} & \textbf{(m$^3$/s)} & \textbf{(m$^3$/s)}  \\
        \midrule
"""

def french_format(num, decimals=2):
    return f"{num:,.{decimals}f}".replace(",", " ").replace(".", ",")

for  T in target_return_periods:
    r = profile_ci_for_Q(annual_max_flow.values, T, alpha=0.05)
    # 2 & 619.2 & 513.5 & 707.1 & 194.3 \\
    latex += f"        {T} & {french_format(r['Q_hat'])} & {french_format(r['lower'])} & {french_format(r['upper'])} & {french_format(r['upper'] - r['lower'])} \\\\\n"
    
latex += r"""
    \bottomrule
\end{tabular}
\end{table} """

with open('figures/table_confidence_intervals.tex', 'w') as f:
    f.write(latex)
    