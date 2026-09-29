import pandas as pd
import os

def print_stats(path, cats):
    for tier in ["S", "A", "B", "C", "D", "F"]:
        df = pd.read_csv(f'{path}_{tier}_tier.csv')
        print(f'{path}_{tier}_tier.csv')
        print(f'Num players: {len(df)}')
        for cat in cats:
            if cat == 'ERA' or cat == 'WHIP':
                df[cat] *= -1
            #if cat != 'OBP':
            #print(cat, ':', 2 * (df[cat].mean() - df[cat].std()) , '->', 2 * (df[cat].mean() + df[cat].std()))
            #else:
            print(cat, ':', df[cat].mean() - df[cat].std() , '->', df[cat].mean() + df[cat].std())


print_stats("position_tier_list", ['OBP', 'HR', 'R', 'RBI', 'SB', 'price'])
print('-' * 50)
print_stats("pitchers_tier_list", ['K', 'W', 'ERA', 'WHIP', 'price'])
print('-' * 50)
print_stats("relievers_tier_list", ['K', 'W', 'ERA', 'WHIP', 'SVHLD', 'price'])
