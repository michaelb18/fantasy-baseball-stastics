import sys
import unicodedata

import pandas as pd
from scipy import stats
from sklearn.cluster import KMeans
import numpy as np
from sklearn.metrics import silhouette_score
from parse_teams import get_prices
import string
from scipy.optimize import minimize
from sklearn.metrics import mean_absolute_percentage_error, mean_absolute_error
from sklearn.model_selection import train_test_split
from copy import deepcopy

sys.path.append('../anomaly_identification')
from kmeans_bins import kmeans_categorize

SEASON = 2026
MIN_PA = 100
STATUS_COLUMN = 'performance_status'
STATUS_LABELS = ['big underperformer', 'underperformer', 'average', 'overperformer', 'big overperformer']
NAME_SUFFIXES = {'jr', 'sr', 'ii', 'iii', 'iv', 'v'}
STATCAST_DIFFS = {'batter': 'est_woba_minus_woba_diff', 'pitcher': 'era_minus_xera_diff'}

xstats_cache = {}

pd.set_option('display.max_rows', None)
pd.set_option('display.max_columns', None)
pd.set_option('display.width', None)
pd.set_option('display.max_colwidth', None)
np.set_printoptions(suppress=True, precision=2)

#def fit_prices(df, biggest_price, total_dollars):
#    df_truth = get_prices()
#    df_truth = df_truth[df_truth['contract'] == 'FA']
#    df_truth = df_truth[df_truth['price'] > 0]
#
#    df['true_price'] = df['Player'].map(df_truth.set_index('player')['price'])
#
#    test_df = df.dropna(subset = ['true_price'])
#
#    all_z_score = df['total_z_score'].sum()
#
#    x = test_df['total_z_score']/all_z_score * total_dollars
#
#    coeffs = np.polyfit(test_df['total_z_score']/all_z_score * total_dollars, test_df['true_price'], deg=2)
#    
#    test_df['price'] = np.polyval(coeffs, x)
#    print(test_df[['Player', 'price', 'true_price']])
#    print('Mean Error: ', np.mean(np.abs(test_df['price'] - test_df['true_price'])))
#    print('Mape: ', mean_absolute_percentage_error(test_df['true_price'], test_df['price']))

def fit_prices(df, biggest_price, total_dollars, test_size=0.2, random_state=42):
    # 1. Fetch and clean ground truth data
    df_truth = get_prices()
    #df_truth = df_truth[df_truth['contract'] == 'FA']
    df_truth = df_truth[df_truth['price'] > 0]

    orig_df = deepcopy(df)

    df['true_price'] = df['Player'].map(df_truth.set_index('player')['price'])
    
    valid_df = df.dropna(subset=['true_price']).copy()

    all_z_score = df['total_z_score'].sum()
    valid_df['x'] = (valid_df['total_z_score'] / all_z_score) * total_dollars


    train_df, test_df = train_test_split(
        valid_df, 
        test_size=test_size, 
        random_state=random_state
    )

    coeffs = np.polyfit(train_df['x'], train_df['true_price'], deg=2)

    test_df['price'] = np.polyval(coeffs, test_df['x'])
    
    test_df['price'] = test_df['price'].clip(lower=0)

    test_mae = mean_absolute_error(test_df['true_price'], test_df['price'])
    test_mape = mean_absolute_percentage_error(test_df['true_price'], test_df['price']) * 100

    print("=== Test Set Predictions ===")
    print(test_df[['Player', 'price', 'true_price']])
    print(f"\nTest MAE:  ${test_mae:.2f}")
    print(f"Test MAPE: {test_mape:.2f}%")

    all_z_score = orig_df['total_z_score'].sum()
    x = (orig_df['total_z_score'] / all_z_score) * total_dollars
    orig_df['price'] = np.polyval(coeffs, x)

    return orig_df

def strip_accents(name):
    return ''.join(char for char in unicodedata.normalize('NFKD', str(name)) if not unicodedata.combining(char))

def match_key(name):
    tokens = strip_accents(name).lower().replace('.', '').split()

    return ' '.join(token for token in tokens if token not in NAME_SUFFIXES)

def statcast_name(name):
    last, first = [part.strip() for part in name.split(',', 1)]

    return f'{first} {last}'

def get_statcast_diffs(group, season = SEASON):
    if (group, season) not in xstats_cache:
        from pybaseball import statcast_batter_expected_stats, statcast_pitcher_expected_stats

        fetch = {'batter': statcast_batter_expected_stats, 'pitcher': statcast_pitcher_expected_stats}[group]

        xstats = fetch(season, group)
        xstats = xstats.rename(columns = {STATCAST_DIFFS[group]: 'statcast_diff'})

        if group == 'pitcher':
            xstats['statcast_diff'] *= -1

        xstats['match_key'] = xstats['last_name, first_name'].map(statcast_name).map(match_key)

        xstats_cache[(group, season)] = xstats

    return xstats_cache[(group, season)]

def get_performance_status(players, group, season = SEASON):
    xstats = get_statcast_diffs(group, season).dropna(subset = ['statcast_diff'])

    fit = kmeans_categorize(xstats[xstats['pa'] > MIN_PA], 'statcast_diff', n = len(STATUS_LABELS), new_column = 'k')

    centroids = fit.groupby('k')['statcast_diff'].mean()
    cutoffs = (centroids + centroids.shift(-1)) / 2

    xstats = xstats.sort_values('pa', ascending = False).drop_duplicates('match_key')

    statuses = pd.Series(
        np.select(
            [xstats['statcast_diff'] <= cutoff for cutoff in cutoffs[:-1]],
            STATUS_LABELS[:-1],
            STATUS_LABELS[-1]
        ),
        index = xstats['match_key']
    )

    return players.assign(**{STATUS_COLUMN: players['Player'].map(match_key).map(statuses)})

def get_tier_list(path, columns, reverse, statcast_group, num_per_team = 7, num_teams = 16, save_name = 'position_tier_list', budget_factor = 1.0, svhld = False, biggest_price = 45):
    pitchers = pd.read_csv(path)

    for i, col in enumerate(columns):
        if reverse[i]:
            pitchers[col] *= -1

    pitchers = pitchers[:num_per_team * num_teams]

    if svhld:
        pitchers['SVHLD'] = pitchers['SV'] + pitchers['HD']

    z_scores = (pitchers[columns] - pitchers[columns].mean()) / pitchers[columns].std(ddof=0)

    # Rename columns and join back to the original DataFrame
    pitchers = pitchers.join(z_scores.add_suffix("_zscore"))

    pitchers['total_z_score'] = pitchers[[col+'_zscore' for col in columns]].sum(axis = 1)

    pitchers = pitchers.sort_values(by = ["total_z_score"], ascending = False)
    
    silhouette_scores = []
    kmeans = KMeans(n_clusters=6, random_state=42)
    pitchers["raw_cluster"] = kmeans.fit_predict(pitchers[['total_z_score']])

    cluster_means = pitchers.groupby("raw_cluster")["total_z_score"].mean().sort_values(ascending = False)

    tier_mapping = {
        old_cluster: new_tier for new_tier, old_cluster in enumerate(cluster_means.index)
    }

    pitchers["tier"] = pitchers["raw_cluster"].map(tier_mapping)

    pitchers = pitchers.drop(columns=["raw_cluster"]).sort_values(by="total_z_score")

    #get money
    total_dollars = num_teams * 260 * budget_factor
    pitchers['total_z_score'] = pitchers['total_z_score'].clip(lower = 0)

    pitchers = fit_prices(pitchers, biggest_price, total_dollars)

    try:
        pitchers = get_performance_status(pitchers, statcast_group)
    except Exception as e:
        print(f'Could not add {STATUS_COLUMN}: {e}')

    tiers_list = [pitchers[pitchers["tier"] == t].sort_values(by = ["total_z_score"], ascending = False).reset_index() for t in np.unique(pitchers["tier"])]

    #tiers = list(string.ascii_uppercase)
    #tiers.insert(0, tiers.pop(tiers.index('S')))
    #tiers.pop(tiers.index('E'))

    tiers = ['S', 'A', 'B', 'C', 'D', 'F']
    print(tiers)

    for tier, df in zip(tiers, tiers_list):
        #print(tier, f'Price: {df["price"].mean()}', df)
        df.to_csv(f'{save_name}_{tier}_tier.csv')

get_tier_list('hitters.csv', ['OBP', 'RBI', 'R', 'HR', 'SB'], [False, False, False, False, False], 'batter', num_per_team = 48, num_teams = 14, budget_factor = 15/24)
get_tier_list('starters.csv', ['ERA', 'WHIP', 'W', 'K'], [True, True, False, False], 'pitcher', num_per_team = 30, save_name = 'pitchers_tier_list', num_teams = 14, budget_factor = 7/24)
get_tier_list('relievers.csv', ['ERA', 'WHIP', 'W', 'K', 'SVHLD'], [True, True, False, False, False], 'pitcher', num_per_team = 70, save_name = 'relievers_tier_list', num_teams = 14, budget_factor = 2/24, svhld = True, biggest_price = 15)
