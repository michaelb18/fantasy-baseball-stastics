from pybaseball import statcast_batter_expected_stats, statcast_pitcher_expected_stats
from kmeans_bins import kmeans_categorize

# Get expected batting stats (including xwOBA) for 2025
batter_xstats = statcast_batter_expected_stats(2026, 'batter')
batter_xstats = batter_xstats[batter_xstats['pa'] > 100]

batter_xstats = kmeans_categorize(batter_xstats, 'est_woba_minus_woba_diff', n = 3, new_column = 'k')

# Get expected pitching stats (including xERA and xwOBA) for 2025
pitcher_xstats = statcast_pitcher_expected_stats(2026, 'pitcher').sort_values(by='era_minus_xera_diff')
pitcher_xstats = pitcher_xstats[pitcher_xstats['pa'] > 100]

pitcher_xstats['era_minus_xera_diff'] *= -1
pitcher_xstats = kmeans_categorize(pitcher_xstats, 'era_minus_xera_diff', n = 3, new_column = 'k')

print('Underperformers:')
print(batter_xstats[batter_xstats['k'] == 1].sort_values(by = 'est_woba', ascending = False).head(int(0.1 * len(batter_xstats))))
print(pitcher_xstats[pitcher_xstats['k'] == 1].sort_values(by = 'xera').head(int(0.1 * len(pitcher_xstats))))

#print(batter_xstats[batter_xstats['k'] == 2].head(20).sort_values(by = 'est_woba'))
#print(pitcher_xstats[pitcher_xstats['k'] == 2].head(20).sort_values(by = 'xera'))

print('Overperformers:')
print(batter_xstats[batter_xstats['k'] == 3].sort_values(by = 'est_woba', ascending = False).head(int(0.1 * len(batter_xstats))))
print(pitcher_xstats[pitcher_xstats['k'] == 3].sort_values(by = 'xera').head(int(0.1 * len(pitcher_xstats))))

print(len(batter_xstats), len(pitcher_xstats))
