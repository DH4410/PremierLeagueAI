import pandas as pd
import numpy as np
from scipy.stats import poisson
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import log_loss, accuracy_score, classification_report
import warnings
import os
import sys

# UI Libraries
from colorama import init, Fore, Back, Style
from tabulate import tabulate

# Initialize Colorama
init(autoreset=True)
warnings.filterwarnings('ignore')

# ==============================================================================
# 1. UI STYLING & UTILS
# ==============================================================================
class UI:
    HEADER = Fore.CYAN + Style.BRIGHT
    TITLE = Fore.WHITE + Back.BLUE + Style.BRIGHT
    SUCCESS = Fore.GREEN + Style.BRIGHT
    WARNING = Fore.YELLOW + Style.BRIGHT
    FAIL = Fore.RED + Style.BRIGHT
    RESET = Style.RESET_ALL

    @staticmethod
    def banner(text):
        print(f"\n{UI.TITLE}{'='*80}")
        print(f"{text.center(80)}")
        print(f"{'='*80}{UI.RESET}\n")

    @staticmethod
    def section(text):
        print(f"\n{UI.HEADER}>>> {text} {UI.RESET}")
        print(f"{Fore.CYAN}{'-'*len(text)}{'-'*4}{UI.RESET}")

# ==============================================================================
# 2. CONFIGURATION & MAPPINGS
# ==============================================================================
TEAM_MAP = {
    "Man Utd": "Manchester United", "Man United": "Manchester United",
    "Man City": "Manchester City", "Manchester City": "Manchester City",
    "Spurs": "Tottenham", "Tottenham": "Tottenham",
    "Nott'm Forest": "Nottingham Forest", "Nottingham Forest": "Nottingham Forest",
    "Wolves": "Wolverhampton Wanderers", "Wolverhampton Wanderers": "Wolverhampton Wanderers",
    "Newcastle": "Newcastle United", "Newcastle Utd": "Newcastle United",
    "Leeds": "Leeds", "Leeds United": "Leeds",
    "West Ham": "West Ham", "West Ham United": "West Ham",
    "Brighton": "Brighton", "Bournemouth": "Bournemouth", "Brentford": "Brentford",
    "Chelsea": "Chelsea", "Arsenal": "Arsenal", "Liverpool": "Liverpool",
    "Everton": "Everton", "Fulham": "Fulham", "Crystal Palace": "Crystal Palace",
    "Aston Villa": "Aston Villa", "Burnley": "Burnley", "Sunderland": "Sunderland",
    "Ipswich": "Ipswich", "Leicester": "Leicester"
}

def normalize(name):
    if not isinstance(name, str): return str(name)
    return TEAM_MAP.get(name.strip(), name.strip())

# ==============================================================================
# 3. DATA LOADING
# ==============================================================================
def load_data():
    print(f"{Fore.YELLOW}Loading data files...{UI.RESET}", end="\r")
    try:
        players = pd.read_csv('league-players.csv', sep=';')
        players.columns = [c.replace('"', '').strip() for c in players.columns]
    except:
        players = None

    try:
        fixtures = pd.read_csv('epl-2025-GMTStandardTime.csv')
        fixtures['Home Team'] = fixtures['Home Team'].apply(normalize)
        fixtures['Away Team'] = fixtures['Away Team'].apply(normalize)
        fixtures['Date'] = pd.to_datetime(fixtures['Date'], dayfirst=True, errors='coerce')
    except:
        return None, None, None

    history_dfs = []
    files = ['2023.csv', '2024.csv', '2025.csv']
    
    for filename in files:
        if os.path.exists(filename):
            df = pd.read_csv(filename, encoding='latin1')
            if 'HomeTeam' in df.columns:
                df['HomeTeam'] = df['HomeTeam'].apply(normalize)
                df['AwayTeam'] = df['AwayTeam'].apply(normalize)
                df['Date'] = pd.to_datetime(df['Date'], dayfirst=True, errors='coerce')
                df = df.dropna(subset=['FTHG', 'FTAG'])
                
                # Weight recent seasons higher
                if '2025' in filename: df['Recency'] = 1.0
                elif '2024' in filename: df['Recency'] = 0.8
                else: df['Recency'] = 0.5
                
                history_dfs.append(df)

    if not history_dfs: return None, None, None
    full_history = pd.concat(history_dfs, ignore_index=True).sort_values('Date')
    print(f"{Fore.GREEN}Data Loaded Successfully!{UI.RESET}             ")
    return players, fixtures, full_history

# ==============================================================================
# 4. ENGINE & MODELS (Same Logic, Cleaner Implementation)
# ==============================================================================
class EnhancedMatchEngine:
    def __init__(self, home_adv=0.35):
        self.elo = {}
        self.home_adv = home_adv
        self.team_stats = {}
        self.training_data = []
        
    def get_form_features(self, team, window=6):
        if team not in self.team_stats or len(self.team_stats[team]['results']) < 3:
            return {
                'goals_scored_avg': 1.4, 'goals_conceded_avg': 1.4,
                'shots_avg': 12.0, 'shots_ot_avg': 4.0, 'corners_avg': 5.0,
                'form_points': 1.5
            }
        
        stats = self.team_stats[team]
        recent = min(window, len(stats['results']))
        
        return {
            'goals_scored_avg': np.mean(stats['goals_scored'][-recent:]),
            'goals_conceded_avg': np.mean(stats['goals_conceded'][-recent:]),
            'shots_avg': np.mean(stats['shots'][-recent:]) if stats['shots'] else 12.0,
            'shots_ot_avg': np.mean(stats['shots_ot'][-recent:]) if stats['shots_ot'] else 4.0,
            'corners_avg': np.mean(stats['corners'][-recent:]) if stats['corners'] else 5.0,
            'form_points': np.mean(stats['results'][-recent:])
        }
    
    def update_stats(self, team, gs, gc, shots=None, shots_ot=None, corners=None, pts=0):
        if team not in self.team_stats:
            self.team_stats[team] = {'goals_scored': [], 'goals_conceded': [], 'shots': [], 'shots_ot': [], 'corners': [], 'results': []}
        
        ts = self.team_stats[team]
        ts['goals_scored'].append(gs); ts['goals_conceded'].append(gc); ts['results'].append(pts)
        if shots is not None: ts['shots'].append(shots)
        if shots_ot is not None: ts['shots_ot'].append(shots_ot)
        if corners is not None: ts['corners'].append(corners)
    
    def process_history(self, history_df):
        all_teams = set(history_df['HomeTeam']) | set(history_df['AwayTeam'])
        self.elo = {t: 1500.0 for t in all_teams}
        self.training_data = []
        
        for idx, row in history_df.iterrows():
            h, a = row['HomeTeam'], row['AwayTeam']
            hg, ag = row['FTHG'], row['FTAG']
            
            h_form = self.get_form_features(h)
            a_form = self.get_form_features(a)
            
            features = {
                'H_Elo': self.elo.get(h, 1500), 'A_Elo': self.elo.get(a, 1500),
                'H_Goals_Avg': h_form['goals_scored_avg'], 'H_Conceded_Avg': h_form['goals_conceded_avg'],
                'A_Goals_Avg': a_form['goals_scored_avg'], 'A_Conceded_Avg': a_form['goals_conceded_avg'],
                'H_Shots_Avg': h_form['shots_avg'], 'A_Shots_Avg': a_form['shots_avg'],
                'H_ShotsOT_Avg': h_form['shots_ot_avg'], 'A_ShotsOT_Avg': a_form['shots_ot_avg'],
                'H_Corners_Avg': h_form['corners_avg'], 'A_Corners_Avg': a_form['corners_avg'],
                'H_Form': h_form['form_points'], 'A_Form': a_form['form_points'],
                'Elo_Diff': self.elo.get(h, 1500) - self.elo.get(a, 1500),
                'Home_Advantage': 1, 'Recency': row.get('Recency', 0.7),
                'Actual_HG': hg, 'Actual_AG': ag
            }
            
            if hg > ag: result = 0 # Home
            elif hg == ag: result = 1 # Draw
            else: result = 2 # Away
            
            features['Result'] = result
            self.training_data.append(features)
            
            # Elo Update
            dr = self.elo[h] - self.elo[a]
            we_h = 1 / (10**(-dr/400) + 1)
            actual = 1 if hg > ag else (0.5 if hg == ag else 0)
            change = 30 * (actual - we_h)
            self.elo[h] += change
            self.elo[a] -= change
            
            # Stats Update
            pts_h = 3 if hg > ag else (1 if hg == ag else 0)
            pts_a = 3 if ag > hg else (1 if ag == hg else 0)
            self.update_stats(h, hg, ag, row.get('HS'), row.get('HST'), row.get('HC'), pts_h)
            self.update_stats(a, ag, hg, row.get('AS'), row.get('AST'), row.get('AC'), pts_a)

def train_models(training_data):
    df = pd.DataFrame(training_data)
    feature_cols = ['H_Elo', 'A_Elo', 'H_Goals_Avg', 'H_Conceded_Avg', 'A_Goals_Avg', 'A_Conceded_Avg', 
                    'H_Shots_Avg', 'A_Shots_Avg', 'H_ShotsOT_Avg', 'A_ShotsOT_Avg', 'H_Corners_Avg', 
                    'A_Corners_Avg', 'H_Form', 'A_Form', 'Elo_Diff', 'Home_Advantage']
    
    X = df[feature_cols]
    y = df['Result']
    weights = df['Recency']
    
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    rf = RandomForestClassifier(n_estimators=200, max_depth=10, random_state=42)
    rf.fit(X_scaled, y, sample_weight=weights)
    
    gb = GradientBoostingClassifier(n_estimators=150, learning_rate=0.1, max_depth=4, random_state=42)
    gb.fit(X_scaled, y, sample_weight=weights)
    
    rf_g_h = RandomForestRegressor(n_estimators=100, max_depth=8, random_state=42)
    rf_g_a = RandomForestRegressor(n_estimators=100, max_depth=8, random_state=42)
    rf_g_h.fit(X_scaled, df['Actual_HG'], sample_weight=weights)
    rf_g_a.fit(X_scaled, df['Actual_AG'], sample_weight=weights)
    
    return {'rf': rf, 'gb': gb, 'gh': rf_g_h, 'ga': rf_g_a, 'scaler': scaler, 'cols': feature_cols}

def predict(h, a, engine, models):
    h_form = engine.get_form_features(h)
    a_form = engine.get_form_features(a)
    
    feats = {
        'H_Elo': engine.elo.get(h, 1500), 'A_Elo': engine.elo.get(a, 1500),
        'H_Goals_Avg': h_form['goals_scored_avg'], 'H_Conceded_Avg': h_form['goals_conceded_avg'],
        'A_Goals_Avg': a_form['goals_scored_avg'], 'A_Conceded_Avg': a_form['goals_conceded_avg'],
        'H_Shots_Avg': h_form['shots_avg'], 'A_Shots_Avg': a_form['shots_avg'],
        'H_ShotsOT_Avg': h_form['shots_ot_avg'], 'A_ShotsOT_Avg': a_form['shots_ot_avg'],
        'H_Corners_Avg': h_form['corners_avg'], 'A_Corners_Avg': a_form['corners_avg'],
        'H_Form': h_form['form_points'], 'A_Form': a_form['form_points'],
        'Elo_Diff': engine.elo.get(h, 1500) - engine.elo.get(a, 1500), 'Home_Advantage': 1
    }
    
    X = pd.DataFrame([feats])[models['cols']]
    X_s = models['scaler'].transform(X)
    
    probs = (models['rf'].predict_proba(X_s)[0] + models['gb'].predict_proba(X_s)[0]) / 2
    xg_h = max(0, models['gh'].predict(X_s)[0])
    xg_a = max(0, models['ga'].predict(X_s)[0])
    
    return int(round(xg_h)), int(round(xg_a)), xg_h, xg_a, probs

def get_scorers(team, xg, players):
    if players is None: return ""
    norm_name = normalize(team)
    roster = players[players['team'].str.contains(norm_name, case=False, na=False)].copy()
    if roster.empty or roster['xG'].sum() == 0: return ""
    
    roster['Prob'] = 1 - np.exp(-(roster['xG'] / roster['xG'].sum()) * xg)
    return ", ".join([f"{r['player']} ({r['Prob']:.0%})" for _, r in roster.sort_values('Prob', ascending=False).head(2).iterrows()])

# ==============================================================================
# 5. UI MODES
# ==============================================================================
def view_predictions(fixtures, engine, models, players):
    UI.section("UPCOMING MATCH PREDICTIONS")
    
    future = fixtures[fixtures['Result'].isna()].sort_values('Date').head(10)
    table_data = []
    
    for _, row in future.iterrows():
        h, a = row['Home Team'], row['Away Team']
        sh, sa, xgh, xga, probs = predict(h, a, engine, models)
        
        # Determine confidence color
        ph, pd_prob, pa = probs
        max_p = max(probs)
        
        if max_p > 0.60: conf_col = Fore.GREEN
        elif max_p > 0.45: conf_col = Fore.YELLOW
        else: conf_col = Fore.RED
        
        outcome = f"{conf_col}{max_p:.0%} "
        if ph == max_p: outcome += f"Home Win{UI.RESET}"
        elif pa == max_p: outcome += f"Away Win{UI.RESET}"
        else: outcome += f"Draw{UI.RESET}"
        
        scorers_h = get_scorers(h, xgh, players)
        
        table_data.append([
            row['Date'].strftime('%d-%b'),
            f"{h} vs {a}",
            f"{Fore.CYAN}{sh} - {sa}{UI.RESET}",
            f"({xgh:.1f} - {xga:.1f})",
            outcome
        ])
    
    print(tabulate(table_data, headers=["Date", "Match", "Pred Score", "xG", "Confidence"], tablefmt="fancy_grid"))

def compare_mode(fixtures, engine, models):
    UI.section("INTERACTIVE COMPARISON MODE")
    print(f"enter the actual score (e.g., '2 1') to compare, or press Enter to skip.")
    print(f"Type 'exit' to return to menu.\n")
    
    future = fixtures[fixtures['Result'].isna()].sort_values('Date')
    
    correct_outcomes = 0
    exact_scores = 0
    total_checked = 0
    
    for _, row in future.iterrows():
        h, a = row['Home Team'], row['Away Team']
        sh, sa, _, _, probs = predict(h, a, engine, models)
        
        # Prediction String
        pred_res = "Home Win" if sh > sa else ("Away Win" if sa > sh else "Draw")
        max_prob = max(probs)
        prob_str = f"{max_prob:.0%}"
        
        print(f"\n{Fore.CYAN}Match: {h} vs {a}{UI.RESET}")
        print(f"🤖 Model Predicts: {Fore.YELLOW}{sh} - {sa}{UI.RESET} ({pred_res} @ {prob_str} conf)")
        
        user_input = input(f"📝 Actual Score (Home Away): ")
        
        if user_input.lower() == 'exit': break
        if not user_input.strip(): continue
        
        try:
            act_h, act_a = map(int, user_input.split())
            total_checked += 1
            
            # Determine Actual Result
            act_res = "Home Win" if act_h > act_a else ("Away Win" if act_a > act_h else "Draw")
            
            # Check Outcome
            outcome_match = (act_res == pred_res)
            score_match = (act_h == sh and act_a == sa)
            
            if outcome_match:
                correct_outcomes += 1
                print(f"   {UI.SUCCESS}✔ Outcome Correct!{UI.RESET}")
            else:
                print(f"   {UI.FAIL}✘ Outcome Wrong (Actual: {act_res}){UI.RESET}")
                
            if score_match:
                exact_scores += 1
                print(f"   {UI.SUCCESS}✔ Exact Score!{UI.RESET}")
            else:
                print(f"   {Fore.WHITE}✘ Score Diff: {act_h-sh} goals (H), {act_a-sa} goals (A){UI.RESET}")
                
        except ValueError:
            print(f"{UI.WARNING}Invalid format. Use '2 1' for scores.{UI.RESET}")

    if total_checked > 0:
        print(f"\n{UI.HEADER}--- Session Summary ---{UI.RESET}")
        print(f"Matches Checked: {total_checked}")
        print(f"Outcome Accuracy: {correct_outcomes/total_checked:.1%}")
        print(f"Exact Score Accuracy: {exact_scores/total_checked:.1%}")

def backtest_report(history, engine, models):
    UI.section("BACKTEST RESULTS (Last 6 Months)")
    
    test_set = history[history['Date'] > '2025-08-01'].copy()
    if test_set.empty:
        test_set = history.tail(50) # Fallback if dates are old

    preds, actuals = [], []
    
    for _, row in test_set.iterrows():
        h, a = row['HomeTeam'], row['AwayTeam']
        _, _, _, _, probs = predict(h, a, engine, models)
        
        pred_idx = np.argmax(probs)
        act_idx = 0 if row['FTHG'] > row['FTAG'] else (2 if row['FTAG'] > row['FTHG'] else 1)
        
        preds.append(pred_idx)
        actuals.append(act_idx)
    
    acc = accuracy_score(actuals, preds)
    print(f"Evaluated on {len(test_set)} matches")
    print(f"Overall Accuracy: {Fore.YELLOW}{acc:.1%}{UI.RESET}")
    print("\nDetailed Report:")
    print(classification_report(actuals, preds, target_names=['Home', 'Draw', 'Away']))

# ==============================================================================
# 6. MAIN EXECUTION
# ==============================================================================
def main():
    UI.banner("PREMIER LEAGUE AI PREDICTOR v2.0")
    
    players, fixtures, history = load_data()
    if history is None:
        print(f"{UI.FAIL}Critical Error: Missing CSV files.{UI.RESET}")
        return

    print(f"{Fore.CYAN}Training AI models...{UI.RESET}")
    engine = EnhancedMatchEngine()
    engine.process_history(history)
    models = train_models(engine.training_data)
    print(f"{UI.SUCCESS}Models Trained Successfully.{UI.RESET}\n")
    
    while True:
        print(f"\n{Back.BLUE}{Fore.WHITE} MAIN MENU {UI.RESET}")
        print("1. View Upcoming Predictions")
        print("2. Interactive Compare Mode (Test vs Reality)")
        print("3. View Backtest Report")
        print("4. Exit")
        
        choice = input(f"\n{Fore.GREEN}Select Option (1-4): {UI.RESET}")
        
        if choice == '1':
            view_predictions(fixtures, engine, models, players)
        elif choice == '2':
            compare_mode(fixtures, engine, models)
        elif choice == '3':
            backtest_report(history, engine, models)
        elif choice == '4':
            print("Exiting...")
            break
        else:
            print("Invalid option.")

if __name__ == "__main__":
    main()