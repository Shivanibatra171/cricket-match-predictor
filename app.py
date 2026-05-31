from flask import Flask, render_template, request, jsonify
import pandas as pd
import numpy as np
import re

app = Flask(__name__)

# ─── Data Load ───────────────────────────────────────
df = pd.read_csv('data/match_summary.csv', dtype=str)

for col in ['match_type','gender','outcome_winner','teams','venue','city','toss_winner','season','player_of_match']:
    if col in df.columns:
        df[col] = df[col].astype(str).str.strip()

df = df[df['match_type'] == 'ODI']
df = df[df['gender'] == 'male']
df = df[~df['outcome_winner'].isin(['nan','None','','NaN'])]

def split_teams(val):
    try:
        val = str(val).strip()
        import ast
        try:
            result = ast.literal_eval(val)
            if isinstance(result, list) and len(result) >= 2:
                return str(result[0]).strip(), str(result[1]).strip()
        except:
            pass
        found = re.findall(r"'([^']+)'|\"([^\"]+)\"", val)
        if len(found) >= 2:
            t1 = (found[0][0] or found[0][1]).strip()
            t2 = (found[1][0] or found[1][1]).strip()
            if t1 and t2:
                return t1, t2
        val_clean = val.strip("[](){}'\" ")
        parts = [p.strip().strip("'\" ") for p in val_clean.split(',')]
        parts = [p for p in parts if p and p not in ('nan','None','')]
        if len(parts) >= 2:
            return parts[0], parts[1]
        return None, None
    except:
        return None, None

df['team1'], df['team2'] = zip(*df['teams'].map(split_teams))
df['team1'] = df['team1'].astype(str).str.strip()
df['team2'] = df['team2'].astype(str).str.strip()
df = df[~df['team1'].isin(['None','nan',''])]
df = df[~df['team2'].isin(['None','nan',''])]

# Dates parse
df['dates'] = pd.to_datetime(df['dates'], errors='coerce')

print(f"✅ Data loaded: {len(df)} matches")

# ─── Helper Functions ─────────────────────────────────

def get_win_rate(team):
    played = df[(df['team1']==team)|(df['team2']==team)]
    won = df[df['outcome_winner']==team]
    if len(played)==0: return 0.5
    return round(len(won)/len(played), 4)

def bayesian_prob(team, venue):
    p_a = get_win_rate(team)
    venue_matches = df[
        ((df['team1']==team)|(df['team2']==team)) &
        (df['venue']==venue)
    ]
    if len(venue_matches)==0: return p_a
    venue_wins = venue_matches[venue_matches['outcome_winner']==team]
    p_b_given_a = len(venue_wins)/len(venue_matches)
    all_venue = df[df['venue']==venue]
    p_b = len(all_venue)/len(df)
    if p_b==0: return p_a
    result = (p_b_given_a * p_a) / p_b
    return round(min(0.95, max(0.05, result)), 4)

def get_recent_form(team, n=10):
    team_matches = df[
        (df['team1']==team)|(df['team2']==team)
    ].sort_values('dates', ascending=False).head(n)
    results = []
    for _, row in team_matches.iterrows():
        results.append('W' if row['outcome_winner']==team else 'L')
    return results

def get_head_to_head(team1, team2):
    h2h = df[
        ((df['team1']==team1)&(df['team2']==team2)) |
        ((df['team1']==team2)&(df['team2']==team1))
    ]
    t1_wins = len(h2h[h2h['outcome_winner']==team1])
    t2_wins = len(h2h[h2h['outcome_winner']==team2])
    total   = len(h2h)
    return {
        'total': total,
        'team1_wins': t1_wins,
        'team2_wins': t2_wins,
        'last_5': h2h.sort_values('dates', ascending=False).head(5)[
            ['dates','outcome_winner','venue']
        ].to_dict('records')
    }

# ─── Routes ───────────────────────────────────────────

@app.route('/')
def index():
    all_teams  = sorted(list(set(df['team1'].tolist()+df['team2'].tolist())))
    all_venues = sorted(df['venue'].dropna().unique().tolist())
    all_venues = [v for v in all_venues if v not in ('nan','None','')]

    top_teams = ['Australia','India','Pakistan','England',
                 'South Africa','New Zealand','Sri Lanka','West Indies']
    win_rates = {}
    for t in top_teams:
        if t in all_teams:
            win_rates[t] = round(get_win_rate(t)*100, 1)

    return render_template('index.html',
                           teams=all_teams,
                           venues=all_venues,
                           win_rates=win_rates)


@app.route('/predict', methods=['POST'])
def predict():
    data   = request.get_json()
    team1  = data['team1']
    team2  = data['team2']
    venue  = data['venue']
    toss_w = data['toss_winner']

    if team1==team2:
        return jsonify({'error':'Same team selected!'}), 400

    p1 = bayesian_prob(team1, venue)
    p2 = bayesian_prob(team2, venue)
    base_p1 = round(p1*100, 1)
    base_p2 = round(p2*100, 1)

    toss_boost = 0.05
    if toss_w==team1: p1 += toss_boost
    else:             p2 += toss_boost

    total = p1+p2
    p1 = round((p1/total)*100, 1)
    p2 = round((p2/total)*100, 1)
    winner = team1 if p1>p2 else team2

    v_matches    = df[df['venue']==venue]
    v_wins_t1    = len(v_matches[v_matches['outcome_winner']==team1])
    v_total      = len(v_matches)

    # Recent form
    form1 = get_recent_form(team1)
    form2 = get_recent_form(team2)

    # Head to head
    h2h = get_head_to_head(team1, team2)

    # Last 5 h2h — dates to string
    for m in h2h['last_5']:
        m['dates'] = str(m['dates'])[:10] if m['dates'] else '—'

    return jsonify({
        'team1': team1, 'team2': team2,
        'prob1': p1,    'prob2': p2,
        'base_prob1': base_p1, 'base_prob2': base_p2,
        'winner': winner,
        'venue_matches': v_total,
        'venue_wins_team1': v_wins_t1,
        'toss_boosted': toss_w,
        'form1': form1, 'form2': form2,
        'h2h': h2h
    })


@app.route('/team-stats/<team>')
def team_stats(team):
    played = df[(df['team1']==team)|(df['team2']==team)]
    won    = played[played['outcome_winner']==team]
    lost   = len(played)-len(won)
    form   = get_recent_form(team, 10)

    # Best venue
    venues = df[df['outcome_winner']==team]['venue'].value_counts()
    best_venue = venues.index[0] if len(venues)>0 else '—'

    # Player of match
    if 'player_of_match' in df.columns:
        pom = df[df['outcome_winner']==team]['player_of_match'].value_counts().head(3)
        top_players = pom.to_dict()
    else:
        top_players = {}

    return jsonify({
        'team': team,
        'played': len(played),
        'won': int(len(won)),
        'lost': int(lost),
        'win_rate': round(get_win_rate(team)*100, 1),
        'form': form,
        'best_venue': best_venue,
        'top_players': top_players
    })


@app.route('/season-stats')
def season_stats():
    top_teams = ['Australia','India','Pakistan','England',
                 'South Africa','New Zealand']
    season_data = {}
    seasons = sorted(df['season'].dropna().unique().tolist())
    seasons = [s for s in seasons if s not in ('nan','None')][-10:]

    for team in top_teams:
        season_data[team] = []
        for s in seasons:
            s_df = df[
                (df['season']==s) &
                ((df['team1']==team)|(df['team2']==team))
            ]
            if len(s_df)==0:
                season_data[team].append(None)
                continue
            wins = len(s_df[s_df['outcome_winner']==team])
            season_data[team].append(round(wins/len(s_df)*100, 1))

    return jsonify({'seasons': seasons, 'data': season_data})


@app.route('/venue-stats')
def venue_stats():
    top_venues = df['venue'].value_counts().head(10).index.tolist()
    result = []
    for v in top_venues:
        v_df = df[df['venue']==v]
        winner_counts = v_df['outcome_winner'].value_counts().head(1)
        dominant = winner_counts.index[0] if len(winner_counts)>0 else '—'
        result.append({
            'venue': v,
            'matches': len(v_df),
            'dominant_team': dominant,
            'dominant_wins': int(winner_counts.iloc[0]) if len(winner_counts)>0 else 0
        })
    return jsonify(result)


@app.route('/player-stats')
def player_stats():
    if 'player_of_match' not in df.columns:
        return jsonify([])
    pom = df[
        ~df['player_of_match'].isin(['nan','None',''])
    ]['player_of_match'].value_counts().head(10)
    return jsonify([
        {'player': p, 'awards': int(c)}
        for p, c in pom.items()
    ])


if __name__ == '__main__':
    app.run(debug=True)