import matplotlib.pyplot as plt
import numpy as np

plt.style.use('ggplot')

def plot_ic(sorted_flows, return_periods, smooth_return_periods, lower_ci, upper_ci, 
           mle_params=None, model_name='GEV', save_path='figures/fig_profile_likelihood_ci.png'):
    """
    Plot frequency analysis with profile likelihood confidence intervals.
    
    Parameters:
    -----------
    sorted_flows : array-like
        Sorted annual maximum flows (descending order)
    return_periods : array-like  
        Empirical return periods for observed data
    smooth_return_periods : array-like
        Smooth return periods for fitted curve
    lower_ci : array-like
        Lower confidence bounds
    upper_ci : array-like
        Upper confidence bounds
    mle_params : tuple, optional
        MLE parameters (mu, sigma, xi) for GEV distribution
    model_name : str
        Name of the fitted model
    save_path : str
        Path to save the figure
    """
    
    plt.figure(figsize=(12, 6))
    
    # Plot empirical data points
    plt.scatter(return_periods, sorted_flows, color='black', s=50, zorder=5, 
                label='Données observées (empiriques)', alpha=0.8)
    
    # If MLE parameters are provided, plot the fitted curve
    if mle_params is not None:
        mu, sigma, xi = mle_params
        # Calculate fitted quantiles for smooth curve
        p_smooth = 1.0 - 1.0 / smooth_return_periods
        if abs(xi) < 1e-12:
            # Gumbel case
            fitted_quantiles = mu - sigma * np.log(-np.log(p_smooth))
        else:
            # GEV case
            fitted_quantiles = mu + (sigma / xi) * ((-np.log(p_smooth)) ** (-xi) - 1.0)
        
        plt.plot(smooth_return_periods, fitted_quantiles, color='blue', linewidth=2,
                linestyle='--', label=f'Ajustement {model_name}')
    
    # Plot confidence intervals
    # Filter out None values
    valid_indices = [i for i, (l, u) in enumerate(zip(lower_ci, upper_ci)) 
                    if l is not None and u is not None]
    
    if valid_indices:
        smooth_T_valid = [smooth_return_periods[i] for i in valid_indices]
        lower_valid = [lower_ci[i] for i in valid_indices]
        upper_valid = [upper_ci[i] for i in valid_indices]
        
        plt.fill_between(smooth_T_valid, lower_valid, upper_valid, 
                        color='red', alpha=0.3, label='Intervalle de confiance à 95% (Profile Likelihood)')
        
        # Plot confidence bound lines
        plt.plot(smooth_T_valid, lower_valid, color='red', linewidth=1, alpha=0.8, linestyle=':')
        plt.plot(smooth_T_valid, upper_valid, color='red', linewidth=1, alpha=0.8, linestyle=':')
    
    # Formatting
    plt.xscale('log')
    plt.yscale('log')
    plt.grid(True, which="both", ls="--", alpha=0.7)
    plt.title(f"Analyse Fréquentielle avec Intervalles de Confiance Profile Likelihood ({model_name})", 
              fontsize=16, pad=20)
    plt.xlabel("Période de Retour T (années)", fontsize=14)
    plt.ylabel("Débit Annuel Maximal (m³/s)", fontsize=14)
    
    # Improve legend
    plt.legend(loc='lower right', fontsize=12, framealpha=0.9)
    
    # Set reasonable limits
    plt.xlim(1, max(smooth_return_periods) * 1.1)
    plt.ylim(min(sorted_flows) * 0.8, max(sorted_flows) * 1.5)
    
    # Add some key return period markers
    key_periods = [2, 5, 10, 20, 50, 100, 200]
    for period in key_periods:
        if period <= max(smooth_return_periods):
            plt.axvline(x=period, color='gray', alpha=0.3, linestyle=':', linewidth=0.8)
    
    plt.tight_layout()
    
    # Save figure
    import os
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
    print(f"Figure sauvegardée: {save_path}")
    
    plt.show()

def plot_profile_likelihood_ratio(x, T, profile_result, save_path='figures/fig_profile_likelihood_ratio.png'):
    """
    Plot the profile likelihood ratio W(psi) for a given return period T.
    
    Parameters:
    -----------
    x : array-like
        Data values
    T : float
        Return period
    profile_result : dict
        Result from profile_ci_for_Q function
    save_path : str
        Path to save the figure
    """
    from profil_likehood import make_profile_loglik_function
    
    plt.figure(figsize=(10, 6))
    
    Q_hat = profile_result['Q_hat']
    lower = profile_result['lower']
    upper = profile_result['upper']
    mle = profile_result['mle']
    crit = profile_result['crit']
    
    # Create profile likelihood function
    profile_loglik = make_profile_loglik_function(x, T, mle)
    loglik_hat = mle['loglik']
    
    # Create plot range
    x_range = max(x) - min(x)
    psi_plot = np.linspace(max(Q_hat - 2*x_range, min(x)), Q_hat + 2*x_range, 300)
    
    # Calculate W(psi) = 2*(loglik_hat - profile_loglik(psi))
    W_plot = []
    for psi in psi_plot:
        prof_ll = profile_loglik(psi)
        W = 2.0 * (loglik_hat - prof_ll)
        W_plot.append(W)
    
    W_plot = np.array(W_plot)
    
    # Plot
    plt.plot(psi_plot, W_plot, 'b-', linewidth=2, label='W(ψ) = -2 log λ(ψ)')
    plt.axhline(crit, color='red', linestyle='--', linewidth=2, 
                label=f'Seuil χ² = {crit:.3f}')
    plt.axvline(Q_hat, color='green', linestyle=':', linewidth=2, 
                label=f'Q̂_{T} = {Q_hat:.2f}')
    
    if lower is not None:
        plt.axvline(lower, color='orange', linestyle='-', linewidth=2, 
                    label=f'Borne inf. = {lower:.2f}')
    if upper is not None:
        plt.axvline(upper, color='orange', linestyle='-', linewidth=2, 
                    label=f'Borne sup. = {upper:.2f}')
    
    plt.xlabel(f'ψ = Q_{T} (m³/s)', fontsize=12)
    plt.ylabel('W(ψ)', fontsize=12)
    plt.title(f'Rapport de Vraisemblance Profile pour T = {T} ans', fontsize=14)
    plt.grid(True, alpha=0.7)
    plt.legend()
    plt.tight_layout()
    
    # Save figure
    import os
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
    
    plt.show()