import pandas as pd

def load_data(etp_path, precip_path, flow_obs_path, period = ("1980-01-01", "2023-12-31")):
    """ Charge les données depuis les fichiers CSV. """
    etp_data = pd.read_csv(etp_path, parse_dates=['Date'])
    precip_data = pd.read_csv(precip_path, parse_dates=['Date'])
    flow_obs_data = pd.read_csv(flow_obs_path, parse_dates=['Date'])
    
    # Fusionner les données sur la colonne 'Date'
    data = pd.merge(etp_data, precip_data, on='Date', how='inner')
    data = pd.merge(data, flow_obs_data, on='Date', how='inner')
    
    # Renommer les colonnes pour plus de clarté
    data.columns = ['Date', 'ETP', 'Precip', 'Flow_Obs']
    
    # Filtrer les données pour la période spécifiée
    mask = (data['Date'] >= period[0]) & (data['Date'] <= period[1])
    data = data.loc[mask].reset_index(drop=True)
    
    # Set Date as index
    data.set_index('Date', inplace=True)
    
    return data

def split_data(data, calage : tuple, validation : tuple, test : tuple = None):
    """ Divise les données en ensembles de calage, validation et test. """
    calage_data = data[(data.index >= calage[0]) & (data.index <= calage[1])].reset_index(drop=True)
    validation_data = data[(data.index >= validation[0]) & (data.index <= validation[1])].reset_index(drop=True)
    
    if test:
        test_data = data[(data.index >= test[0]) & (data.index <= test[1])].reset_index(drop=True)
        return calage_data, validation_data, test_data
    
    return calage_data, validation_data
