import pandas as pd
from scipy import stats
from sklearn.cluster import KMeans
import numpy as np
from sklearn.metrics import silhouette_score
import string

def get_tier_list(path, columns, reverse, num_per_team = 7, num_teams = 16, save_name = 'position_tier_list', budget_factor = 1.0, svhld = False, biggest_price = 45):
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

    all_z_score = pitchers['total_z_score'].sum()

    pitchers['price'] = pitchers['total_z_score']/all_z_score * total_dollars

    pitchers['price'] = biggest_price * np.exp(-12.0 * np.linspace(1, 0, len(pitchers)))

    tiers_list = [pitchers[pitchers["tier"] == t].sort_values(by = ["total_z_score"], ascending = False).reset_index() for t in np.unique(pitchers["tier"])]

    tiers = list(string.ascii_uppercase)
    tiers.insert(0, tiers.pop(tiers.index('S')))
    tiers.pop(tiers.index('E'))

    print(tiers)

    for tier, df in zip(tiers, tiers_list):
        #print(tier, f'Price: {df["price"].mean()}', df)
        df.to_csv(f'{save_name}_{tier}_tier.csv')

get_tier_list('hitters.csv', ['OBP', 'RBI', 'R', 'HR', 'SB'], [False, False, False, False, False], num_per_team = 150, num_teams = 14, budget_factor = 15/24)
get_tier_list('pitchers.csv', ['ERA', 'WHIP', 'W', 'K'], [True, True, False, False], num_per_team = 70, save_name = 'pitchers_tier_list', num_teams = 14, budget_factor = 7/24)
get_tier_list('relievers.csv', ['ERA', 'WHIP', 'W', 'K', 'SVHLD'], [True, True, False, False, False], num_per_team = 70, save_name = 'relievers_tier_list', num_teams = 14, budget_factor = 2/24, svhld = True, biggest_price = 15)
