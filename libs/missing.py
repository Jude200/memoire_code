import numpy as np

def analyze_missing_values(df, feature_cols=None):
    """
    Analyse les valeurs manquantes dans le DataFrame.
    
    Arguments:
    - df: DataFrame pandas
    - target_col: nom de la colonne cible
    - feature_cols: liste des colonnes de features (si None, toutes sauf target)
    
    Retourne:
    - dict avec statistiques des valeurs manquantes
    """
    if feature_cols is None:
        feature_cols =  df.columns.tolist()
    
    missing_stats = {}
    
    print("=== ANALYSE DES VALEURS MANQUANTES ===")
    print(f"Période analysée: {df.index.min()} à {df.index.max()}")
    print(f"Nombre total de jours: {len(df)}")
    print()
    
    # Analyse globale
    total_missing = df.isnull().sum()
    missing_percentage = (total_missing / len(df)) * 100
    
    print("Résumé par colonne:")
    for col in df.columns:
        missing_count = total_missing[col]
        missing_pct = missing_percentage[col]
        print(f"  {col}: {missing_count} valeurs manquantes ({missing_pct:.2f}%)")
        missing_stats[col] = {
            'count': missing_count,
            'percentage': missing_pct
        }
    
    # Analyse des périodes consécutives manquantes
    print("\nPériodes consécutives manquantes:")
    for col in df.columns:
        if total_missing[col] > 0:
            missing_mask = df[col].isnull()
            # Trouver les groupes consécutifs de valeurs manquantes
            groups = (missing_mask != missing_mask.shift()).cumsum()
            consecutive_missing = missing_mask.groupby(groups).sum()
            max_consecutive = consecutive_missing.max()
            print(f"  {col}: maximum {max_consecutive} jours consécutifs")
            missing_stats[col]['max_consecutive'] = max_consecutive
    
    return missing_stats

def handle_missing_values(df, method='advanced', 
                         max_gap_days=7, seasonal_period=15):
    """
    Gère les valeurs manquantes dans les données de séries temporelles hydrologiques.
    
    Arguments:
    - df: DataFrame pandas avec index datetime
    - target_col: nom de la colonne cible (ex: 'flow')
    - method: méthode de traitement ('simple', 'advanced', 'interpolation', 'seasonal')
    - max_gap_days: nombre maximum de jours consécutifs à interpoler
    - seasonal_period: période saisonnière pour l'interpolation (365 pour annuel)
    
    Retourne:
    - DataFrame traité
    - dict avec statistiques du traitement
    """
    df_processed = df.copy()
    stats = {
        'original_missing': df.isnull().sum().to_dict(),
        'method_used': method,
        'filled_values': {},
        'removed_periods': []
    }
    
    print(f"=== TRAITEMENT DES VALEURS MANQUANTES (méthode: {method}) ===")
    
    if method == 'simple':
        # Méthode simple: forward fill puis backward fill
        print("Application de forward fill puis backward fill...")
        df_processed = df_processed.fillna(method='ffill')
        df_processed = df_processed.fillna(method='bfill')
        
    elif method == 'interpolation':
        # Interpolation linéaire avec limite sur les gaps
        print(f"Interpolation linéaire (max gap: {max_gap_days} jours)...")
        for col in df_processed.columns:
            # Identifier les gaps trop importants
            missing_mask = df_processed[col].isnull()
            groups = (missing_mask != missing_mask.shift()).cumsum()
            gap_sizes = missing_mask.groupby(groups).sum()
            
            # Interpoler seulement les petits gaps
            df_temp = df_processed[col].copy()
            for group_id, gap_size in gap_sizes.items():
                if gap_size > 0 and gap_size <= max_gap_days:
                    group_mask = groups == group_id
                    df_temp[group_mask] = df_temp[group_mask].interpolate(method='linear')
            
            df_processed[col] = df_temp
            stats['filled_values'][col] = (df[col].isnull() & df_processed[col].notnull()).sum()
        
        # Forward/backward fill pour les valeurs restantes
        df_processed = df_processed.fillna(method='ffill')
        df_processed = df_processed.fillna(method='bfill')
        
    elif method == 'seasonal':
        # Interpolation avec composante saisonnière
        print(f"Interpolation saisonnière (période: {seasonal_period} jours)...")
        for col in df_processed.columns:
            if df_processed[col].isnull().any():
                # Interpolation temporelle
                df_processed[col] = df_processed[col].interpolate(method='time')
                
                # Si encore des valeurs manquantes, utiliser la saisonnalité
                if df_processed[col].isnull().any():
                    # Moyennes mobiles saisonnières
                    seasonal_mean = df_processed[col].groupby(df_processed.index.dayofyear).transform('mean')
                    df_processed[col] = df_processed[col].fillna(seasonal_mean)
        
        # Nettoyage final
        df_processed = df_processed.fillna(method='ffill')
        df_processed = df_processed.fillna(method='bfill')
        
    elif method == 'advanced':
        # Méthode avancée combinant plusieurs approches
        print("Méthode avancée: combinaison d'interpolations...")
        
        for col in df_processed.columns:
            original_missing = df_processed[col].isnull().sum()
            if original_missing > 0:
                print(f"  Traitement de {col} ({original_missing} valeurs manquantes)...")
                
                # 1. Interpolation linéaire pour les petits gaps (≤ 3 jours)
                small_gaps_filled = _fill_small_gaps(df_processed[col], max_days=3)
                
                # 2. Interpolation saisonnière pour les gaps moyens (4-7 jours)
                medium_gaps_filled = _fill_seasonal_gaps(small_gaps_filled, max_days=364)
                
                # 3. Forward/backward fill pour le reste
                final_filled = medium_gaps_filled.fillna(method='ffill')
                final_filled = final_filled.fillna(method='bfill')
                
                df_processed[col] = final_filled
                filled_count = original_missing - df_processed[col].isnull().sum()
                stats['filled_values'][col] = filled_count
                print(f"    → {filled_count} valeurs interpolées")
    
    # Vérification finale
    final_missing = df_processed.isnull().sum()
    stats['final_missing'] = final_missing.to_dict()
    
    print(f"\n=== RÉSULTAT ===")
    print("Valeurs manquantes restantes:")
    for col, missing_count in final_missing.items():
        if missing_count > 0:
            print(f"  {col}: {missing_count} valeurs manquantes")
        else:
            print(f"  {col}: ✓ Aucune valeur manquante")
    
    return df_processed, stats

def _fill_small_gaps(series, max_days=3):
    """Remplit les petits gaps par interpolation linéaire."""
    result = series.copy()
    missing_mask = result.isnull()
    
    if not missing_mask.any():
        return result
    
    # Identifier les groupes de valeurs manquantes consécutives
    groups = (missing_mask != missing_mask.shift()).cumsum()
    gap_sizes = missing_mask.groupby(groups).sum()
    
    # Interpoler seulement les petits gaps
    for group_id, gap_size in gap_sizes.items():
        if gap_size > 0 and gap_size <= max_days:
            group_mask = groups == group_id
            # Interpolation linéaire
            start_idx = result[group_mask].index[0]
            end_idx = result[group_mask].index[-1]
            
            # Trouver les valeurs avant et après le gap
            try:
                before_val = result.loc[result.index < start_idx].iloc[-1]
                after_val = result.loc[result.index > end_idx].iloc[0]
                
                # Interpolation linéaire
                gap_length = len(result[group_mask])
                interpolated_values = np.linspace(before_val, after_val, gap_length + 2)[1:-1]
                result.loc[group_mask] = interpolated_values
            except (IndexError, KeyError):
                # Si pas de valeurs avant/après, on laisse en l'état
                pass
    
    return result

def _fill_seasonal_gaps(series, max_days=7):
    """Remplit les gaps moyens en utilisant la saisonnalité."""
    result = series.copy()
    missing_mask = result.isnull()
    
    if not missing_mask.any():
        return result
    
    # Calculer les moyennes par jour de l'année
    daily_means = result.groupby(result.index.dayofyear).mean()
    
    # Identifier les gaps à remplir
    groups = (missing_mask != missing_mask.shift()).cumsum()
    gap_sizes = missing_mask.groupby(groups).sum()
    
    for group_id, gap_size in gap_sizes.items():
        if gap_size > 0 and gap_size <= max_days:
            group_mask = groups == group_id
            missing_indices = result[group_mask].index
            
            # Utiliser les moyennes saisonnières
            for idx in missing_indices:
                day_of_year = idx.dayofyear
                if day_of_year in daily_means.index:
                    result.loc[idx] = daily_means.loc[day_of_year]
    
    return result

def validate_processed_data(df_original, df_processed):
    """
    Valide les données après traitement des valeurs manquantes.
    
    Arguments:
    - df_original: DataFrame original
    - df_processed: DataFrame après traitement
    - target_col: colonne cible
    
    Retourne:
    - dict avec statistiques de validation
    """
    validation_stats = {}
    
    print("=== VALIDATION DES DONNÉES TRAITÉES ===")
    
    # Vérifier qu'aucune valeur manquante ne subsiste
    remaining_missing = df_processed.isnull().sum()
    validation_stats['remaining_missing'] = remaining_missing.to_dict()
    
    if remaining_missing.sum() == 0:
        print("✓ Aucune valeur manquante restante")
    else:
        print(" Valeurs manquantes restantes:")
        for col, count in remaining_missing.items():
            if count > 0:
                print(f"  {col}: {count}")
    
    # Vérifier les valeurs aberrantes introduites
    for col in df_processed.columns:
        original_std = df_original[col].std()
        processed_std = df_processed[col].std()
        
        # Valeurs extrêmes (> 5 sigma de la moyenne originale)
        mean_orig = df_original[col].mean()
        extreme_mask = np.abs(df_processed[col] - mean_orig) > 5 * original_std
        extreme_count = extreme_mask.sum()
        
        validation_stats[f'{col}_extreme_values'] = extreme_count
        
        if extreme_count > 0:
            print(f"⚠ {col}: {extreme_count} valeurs potentiellement aberrantes détectées")
    
    # Statistiques descriptives comparatives
    print("\nComparaison statistiques descriptives:")
    for col in df_processed.columns:
        orig_mean = df_original[col].mean()
        proc_mean = df_processed[col].mean()
        mean_diff = abs(proc_mean - orig_mean) / orig_mean * 100
        
        validation_stats[f'{col}_mean_change_pct'] = mean_diff
        print(f"  {col}: changement moyenne = {mean_diff:.2f}%")
    
    return validation_stats

# Exemple d'utilisation
def preprocess_missing_values_pipeline(df, method='advanced'):
    """
    Pipeline complet de préprocessing des valeurs manquantes.
    
    Arguments:
    - df: DataFrame avec index datetime
    - target_col: colonne cible
    - method: méthode de traitement
    
    Retourne:
    - df_clean: DataFrame nettoyé
    - report: rapport complet du traitement
    """
    print("🔍 PIPELINE DE TRAITEMENT DES VALEURS MANQUANTES")
    print("="*60)
    
    # 1. Analyse initiale
    missing_analysis = analyze_missing_values(df)
    
    # 2. Traitement
    df_clean, treatment_stats = handle_missing_values(df, method=method)
    
    # 3. Validation
    validation_stats = validate_processed_data(df, df_clean)
    
    # 4. Rapport final
    report = {
        'missing_analysis': missing_analysis,
        'treatment_stats': treatment_stats,
        'validation_stats': validation_stats,
        'method_used': method,
        'success': df_clean.isnull().sum().sum() == 0
    }
    
    print(f"\n✅ Pipeline terminé avec succès: {report['success']}")
    
    return df_clean, report
