import pandas as pd

from libs.treat import load_data, split_data
from libs.missing import preprocess_missing_values_pipeline

# # Définition des chemins des fichiers de données
# etp_path = r'data\csv\etp_cotonou_1980_2024.csv'
# precip = r'data\csv\serie_moyenne_pluie_treat_1961_2024_expo.csv'
# flow_obs_path = r'data\csv\athieme_flow_1980-2023.csv'


# df = load_data(etp_path, precip, flow_obs_path)

# df_clean, treatment_stats = preprocess_missing_values_pipeline(df, method='advanced')

# Save cleaned data to a new CSV file
# df_clean.to_csv(r'data\csv\cleaned_data.csv', index=True)

df = pd.read_csv(r'data\csv\cleaned_data.csv', parse_dates=['Date'])
df.set_index('Date', inplace=True)

# Définition des périodes de calage et de validation
calage_period = ("1988-01-01", "2000-12-31")
validation_period = ("2001-01-01", "2023-12-31")

calage_data, validation_data = split_data(df, calage_period, validation_period)


from modhypmahydro import modhypma, criteria, algorithm, cplot


# Exemple d'utilisation de la classe ModHyPMA

# Créer une instance de la classe. Le constructeur de la classe
# prend 3 paramètres : le simple initial, le fichier de calage et 
# le fichier de validation
mod = modhypma.ModHyPMA(
   [1.12,35.58,0.15,0.42], 
    calage_data, 
    validation_data
    )

# Exemple de calage
"""
    Les 10 critères de performances sont implémentés dans le module criteria
    8 sont utilisables pour le calage
    
    La fontion calibrate retourne un dictionnaire qui a trois clés : 
        . 'res'      : Résultat de l'optimisation
        . 'q'        :Un tuple de débits observés et simulés
        . 'perf_val' : Valeur du critère de performance
"""
#resultat_calage = mod.calibrate(criteria.combine, algorithm.nelder_mead)
# resultat_calage = mod.calibrate(criteria.combine_mae, algorithm.nelder_mead)
resultat_calage = mod.calibrate(criteria.nse, algorithm.nelder_mead)
#resultat_calage = mod.calibrate(criteria.clabourMoore, algorithm.nelder_mead)
#resultat_calage = mod.calibrate(criteria.mae, algorithm.nelder_mead)
#resultat_calage = mod.calibrate(criteria.rmse, algorithm.nelder_mead)
#resultat_calage = mod.calibrate(criteria.bias, algorithm.nelder_mead)
#resultat_calage = mod.calibrate(criteria.pbias, algorithm.nelder_mead)
#resultat_calage = mod.calibrate(criteria.bilan, algorithm.nelder_mead)# Pas ce critère en calage
#resultat_calage = mod.calibrate(criteria.r2, algorithm.nelder_mead)



res_opt = resultat_calage['res']
debits = resultat_calage['q']
valeurCritere = resultat_calage['perf_val']
#valeurCritere = 1 - resultat_calage['perf_val'] #Avec le critère nse et r2 il faut prendre 1- resultat_calage['perf_val']
#valeurCritere = resultat_calage['perf_val']
bilC = criteria.bilan(debits[0],debits[1]) # Détermination de la valeur de critère de bilan en calage

# print(res_opt)
# print(debits)
print('Valeur critere en Calage: ' + str(valeurCritere))
print('valeur de critère de Bilan en calage:' +str(bilC)) #Affichage de la valeur du bilan en calage

# Exemple de tracé des courbes à l'issu d'un calage
# Les fonctions de tracé de courbes sont dans le module cplot

cplot.plot(debits)

# Exemple de validation
""" 
    La fonction validate retourne un dictionnaire qui a trois clés
        . 'cal'       : Résultat du précalage
        . 'q'         : Valeur des débits après validation
        . 'perf_val'  : Valeur du critère de performance
"""
#resultat_validation = mod.validate(criteria.combine, algorithm.nelder_mead, criteria.combine)
resultat_validation = mod.validate(criteria.nse, algorithm.nelder_mead, criteria.nse)
#resultat_validation = mod.validate(criteria.nse, algorithm.nelder_mead, criteria.nse)
#resultat_validation = mod.validate(criteria.clabourMoore, algorithm.nelder_mead, criteria.clabourMoore)
#resultat_validation = mod.validate(criteria.mae, algorithm.nelder_mead, criteria.mae)
#resultat_validation = mod.validate(criteria.rmse, algorithm.nelder_mead, criteria.rmse)
#resultat_validation = mod.validate(criteria.bias, algorithm.nelder_mead, criteria.bias)
#resultat_validation = mod.validate(criteria.pbias, algorithm.nelder_mead, criteria.pbias)
#resultat_validation = mod.validate(criteria.r2, algorithm.nelder_mead, criteria.r2)

# print(resultat_validation)
# print('Valeur critere de performance en Validation:' + str(resultat_validation))
#valeurCritereV = 1 - resultat_validation['perf_val']
valeurCritereV = resultat_validation['perf_val']
print('Valeur critere en Validation: ' + str(valeurCritereV))


debits = resultat_validation['q']
bilV = criteria.bilan(debits[0],debits[1]) # Détermination de la valeur de critère de bilan en validation
print('valeur de critère de Bilan en Validation:' +str(bilV)) #Affichage de la valeur du bilan en validation


cplot.plot(resultat_validation['q'])

# Affichage de la courbe de corrélation entre :

cplot.corr_obs(debits) # débits observés
cplot.corr_sim(debits) # débits simulés
cplot.corr_obs_sim(debits) # debits observés et simulés

