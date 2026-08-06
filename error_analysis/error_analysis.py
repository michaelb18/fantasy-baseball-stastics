from pybaseball import playerid_lookup
from pybaseball import statcast_batter
from pybaseball import playerid_reverse_lookup
import pandas as pd
import numpy as np
from tqdm import tqdm
import traceback

def get_stats_from_baseball_reference(first, last, team):
    id_df = playerid_reverse_lookup(playerid_lookup(last, first, fuzzy = True)['key_mlbam'].values, key_type='mlbam')['key_bbref']
    print(id_df)
    for id in id_df.values[:10]:
        url = f"https://baseball-reference.com/{last[0].lower()}/{id}.shtml"
        print(url)
        try:
            df = pd.read_html(url)[1]
            df = df[df['Season'] == '2025']
            if np.any(df['Team'] == team):
                return df.head(1)
        except:
            print(f"url {url} failed:")
            continue

    raise ValueError(f"Player {first} {last} of the {team} has not been found")

def print_actual_vs_predicted(actual_df: pd.DataFrame, predicted_df: pd.DataFrame) -> None:
    """Merges actual and predicted DataFrames and prints a side-by-side comparison
    
       table for HR, RBI, R, SB, and OBP for each player.
    """
    # Merge on Player and Team to align rows correctly
    # Supports both 'Player'/'Team' and lower/upper case naming
    merged = pd.merge(actual_df, predicted_df, on=["Player", "Team"], suffixes=("_actual", "_pred"))

    # Table Header
    header = (f"{'Player':<20} | {'Team':<5} | "f"{'HR (A/P)':<10} | {'RBI (A/P)':<10} | {'R (A/P)':<10} | {'SB (A/P)':<10} | {'OBP (A/P)':<14}")
    print(header)
    print("-" * len(header))

    for _, row in merged.iterrows():
        player = str(row["Player"])
        team = str(row["Team"])

        # Extract Actual / Predicted pairs
        hr_a, hr_p = int(row["HR_actual"]), int(row["HR_pred"])
        rbi_a, rbi_p = int(row["RBI_actual"]), int(row["RBI_pred"])
        r_a, r_p = int(row["R_actual"]), int(row["R_pred"])
        sb_a, sb_p = int(row["SB_actual"]), int(row["SB_pred"])

        obp_a = f"{float(row['OBP_actual']):.3f}"
        obp_p = f"{float(row['OBP_pred']):.3f}"

        # Format strings as "Actual / Predicted"
        hr_str = f"{hr_a}/{hr_p}"
        rbi_str = f"{rbi_a}/{rbi_p}"
        r_str = f"{r_a}/{r_p}"
        sb_str = f"{sb_a}/{sb_p}"
        obp_str = f"{obp_a}/{obp_p}"

        print(
            f"{player:<20} | {team:<5} | "
            f"{hr_str:<10} | {rbi_str:<10} | {r_str:<10} | {sb_str:<10} | {obp_str:<14}"
        )

players = pd.read_csv('FantasyPros_2025_Projections_H.csv')

players['Team'] = players['Team'].replace('SF', 'SFG')
players['Team'] = players['Team'].replace('KC', 'KCR')
players['Team'] = players['Team'].replace('SD', 'SDP')
players['Team'] = players['Team'].replace('TB', 'TBR')

actual_hr = []
actual_r = []
actual_rbi = []
actual_sb = []
actual_obp = []

predicted_hr = []
predicted_r = []
predicted_rbi = []
predicted_sb = []
predicted_obp = []

dfs = []
for player, team in zip(tqdm(players['Player']), players['Team']):
    try:
        if player != 'Shohei Ohtani':
            first = player[:player.find(' ')]
            last = player[player.find(' ') + 1:]
            print('=' * 50)
            print(last, ',', first)
            last = last.replace("Jr.", "")
            actual = get_stats_from_baseball_reference(first, last, team)
            actual['Player'] = [player]

            actual_hr.append(float(actual['HR'].values[0]))
            actual_r.append(float(actual['R'].values[0]))
            actual_rbi.append(float(actual['RBI'].values[0]))
            actual_sb.append(float(actual['SB'].values[0]))
            actual_obp.append(float(actual['OBP'].values[0]))

            predicted_df = players[players['Player'] == player][players['Team'] == team]

            predicted_hr.append(predicted_df['HR'].values[0])
            predicted_r.append(predicted_df['R'].values[0])
            predicted_rbi.append(predicted_df['RBI'].values[0])
            predicted_sb.append(predicted_df['SB'].values[0])
            predicted_obp.append(predicted_df['OBP'].values[0])

            print_actual_vs_predicted(actual, predicted_df)
            merged = pd.merge(actual, predicted_df, on=["Player", "Team"], suffixes=("_actual", "_pred"))
            dfs.append(merged)

            print(np.array(actual_hr).shape, np.array(predicted_hr).shape)

            mae_hr = np.mean(np.abs(np.array(actual_hr) - np.array(predicted_hr)))
            mae_r = np.mean(np.abs(np.array(actual_r) - np.array(predicted_r)))
            mae_rbi = np.mean(np.abs(np.array(actual_rbi) - np.array(predicted_rbi)))
            mae_sb = np.mean(np.abs(np.array(actual_sb) - np.array(predicted_sb)))
            mae_obp = np.mean(np.abs(np.array(actual_obp) - np.array(predicted_obp)))

            print(np.abs(np.array(actual_hr) - np.array(predicted_hr)))
            print('Running Statistics')
            print('-' * 50)
            print(f"N_actual = {len(actual_hr)}, N_predicted = {len(predicted_hr)}")
            print(f"HR MAE:  {mae_hr}")
            print(f"R MAE:   {mae_r}")
            print(f"RBI MAE: {mae_rbi}")
            print(f"SB MAE:  {mae_sb}")
            print(f"OBP MAE: {mae_obp}")


    except:
        print(f"{player} of the {team} failed")
        traceback.print_exc()



pd.concat(dfs).to_csv("pred_v_actual.csv")
