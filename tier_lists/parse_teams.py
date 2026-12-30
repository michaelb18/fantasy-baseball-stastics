import pandas as pd

POSITIONS = {"C", "1B", "2B", "3B", "SS", "OF", "CI", "U", "SP", "RP", "P", "DH"}

SALARY_COL = "c6"
CONTRACT_COL = "c7"
PLAYER_COL = "c1"

def get_prices(path = './teams.csv'):

    def parse_player(field):
        name_part, _, team = field.rpartition("|")
        team = team.strip()
        tokens = name_part.strip().split()
        while tokens:
            parts = [p for p in tokens[-1].split(",") if p]
            if parts and all(p in POSITIONS for p in parts):
                tokens.pop()
            else:
                break
        return " ".join(tokens), team


    cols = [f"c{i}" for i in range(15)]
    df = pd.read_csv("./teams.csv", header=None, names=cols, skipinitialspace=True)
    df[SALARY_COL] = pd.to_numeric(df[SALARY_COL], errors="coerce")

    rows = []
    for _, row in df.iterrows():
        player_field = row[PLAYER_COL]
        salary = row[SALARY_COL]
        if pd.isna(player_field) or pd.isna(salary):
            continue
        name, team = parse_player(player_field)
        rows.append(
            {
                "player": name,
                "team": team,
                "price": float(salary),
                "contract": row[CONTRACT_COL],
            }
        )

    out = pd.DataFrame(rows)
    return out

if __name__ == '__main__':
    print(get_prices())
