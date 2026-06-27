import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import requests
import os
from dotenv import load_dotenv
import spotipy
from spotipy.oauth2 import SpotifyOAuth
from recommender import load_artifacts, hybrid_recommend

# Load environment variables
load_dotenv()

# ── Spotify Auth ───────────────────────────────────────────────────
def get_spotify_oauth():
    client_id = os.getenv("SPOTIPY_CLIENT_ID")
    client_secret = os.getenv("SPOTIPY_CLIENT_SECRET")
    redirect_uri = os.getenv("SPOTIPY_REDIRECT_URI", "http://127.0.0.1:8501")
    
    if not client_id or not client_secret:
        return None
        
    return SpotifyOAuth(
        client_id=client_id,
        client_secret=client_secret,
        redirect_uri=redirect_uri,
        scope="playlist-modify-public playlist-modify-private user-read-private user-read-email",
        show_dialog=True,
        open_browser=False,
        cache_handler=spotipy.cache_handler.MemoryCacheHandler()
    )

# Check for admin secret in query parameters
if 'admin' in st.query_params and st.query_params['admin'].lower() == 'true':
    st.session_state['is_admin'] = True

# Check for explore parameter to start app from pure HTML landing CTA
if 'explore' in st.query_params:
    st.session_state['app_started'] = True
    st.query_params.clear()

# Check if redirected from Spotify with a code
if 'code' in st.query_params:
    st.session_state['spotify_auth_code'] = st.query_params['code']
    st.session_state['app_started'] = True
    # Clear the query params so we don't keep authenticating
    st.query_params.clear()

def check_spotify_auth():
    sp_oauth = get_spotify_oauth()
    if not sp_oauth:
        return None
        
    # Check if we have a token in session state
    token_info = st.session_state.get('spotify_token_info', None)
    
    # If not, check if we just got an auth code
    if not token_info and 'spotify_auth_code' in st.session_state:
        try:
            token_info = sp_oauth.get_access_token(st.session_state['spotify_auth_code'])
            st.session_state['spotify_token_info'] = token_info
            st.session_state.pop('spotify_auth_code', None)
        except Exception as e:
            st.error(f"Spotify authentication failed: {e}")
            st.session_state.pop('spotify_auth_code', None)
            
    # Check if token is expired and refresh if needed
    if token_info:
        if sp_oauth.is_token_expired(token_info):
            try:
                token_info = sp_oauth.refresh_access_token(token_info['refresh_token'])
                st.session_state['spotify_token_info'] = token_info
            except Exception as e:
                token_info = None
                st.session_state.pop('spotify_token_info', None)
                st.session_state.pop('spotify_auth_code', None)
                st.error(f"Failed to refresh token: {e}")
                
    if token_info:
        return spotipy.Spotify(auth=token_info['access_token'])
    return None

# ── Spotify API Helper ─────────────────────────────────────────────
@st.cache_data(show_spinner=False, ttl=86400)
def get_spotify_metadata(track_id):
    try:
        url = f"https://open.spotify.com/oembed?url=https://open.spotify.com/track/{track_id}"
        response = requests.get(url, timeout=1.5)
        if response.status_code == 200:
            return response.json()
    except Exception:
        pass
    return None


# ── Page config ────────────────────────────────────────────────────
st.set_page_config(
    page_title="Music Recommender",
    page_icon="🎵",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── Custom CSS ─────────────────────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700&family=JetBrains+Mono:wght@400;600&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
        background-color: #0F0F0F;
        color: #EAEAEA;
    }

    .main { background-color: #0F0F0F; }

    .stApp { background-color: #0F0F0F; }

    /* Sidebar */
    section[data-testid="stSidebar"] {
        background-color: #1A1A2E;
        border-right: 1px solid #2A2A4A;
    }

    /* Cards */
    .rec-card {
        background: #1A1A2E;
        border: 1px solid #2A2A4A;
        border-radius: 12px;
        padding: 16px 20px;
        margin-bottom: 12px;
        transition: border-color 0.2s;
    }
    .rec-card:hover { border-color: #E94560; }

    .track-title {
        font-size: 16px;
        font-weight: 700;
        color: #EAEAEA;
        margin: 0;
    }

    .track-artist {
        font-size: 13px;
        color: #888888;
        margin: 2px 0 10px 0;
    }

    .genre-badge {
        display: inline-block;
        background: #16213E;
        border: 1px solid #2A2A4A;
        border-radius: 20px;
        padding: 2px 10px;
        font-size: 11px;
        color: #888888;
        margin-right: 6px;
    }

    /* Score bars */
    .score-bar-container {
        margin-top: 10px;
    }
    .score-label {
        font-family: 'JetBrains Mono', monospace;
        font-size: 10px;
        color: #888888;
        margin-bottom: 2px;
    }
    .score-bar {
        height: 4px;
        border-radius: 2px;
        margin-bottom: 4px;
    }

    /* Scenario badge */
    .scenario-badge {
        display: inline-block;
        background: #16213E;
        border: 1px solid #E94560;
        border-radius: 20px;
        padding: 6px 16px;
        font-size: 13px;
        color: #E94560;
        font-weight: 600;
        margin-bottom: 24px;
    }

    /* Section headers */
    .section-header {
        font-size: 11px;
        font-weight: 600;
        letter-spacing: 0.15em;
        text-transform: uppercase;
        color: #888888;
        margin: 24px 0 12px 0;
        padding-bottom: 8px;
        border-bottom: 1px solid #2A2A4A;
    }

    /* Rank number */
    .rank-num {
        font-family: 'JetBrains Mono', monospace;
        font-size: 24px;
        font-weight: 600;
        color: #E94560;
        min-width: 36px;
    }

    /* Album Art */
    .album-art {
        width: 80px;
        height: 80px;
        border-radius: 8px;
        object-fit: cover;
        box-shadow: 0 4px 10px rgba(0,0,0,0.3);
        border: 1px solid #2A2A4A;
    }

    /* Spotify button link */
    .spotify-link {
        display: inline-flex;
        align-items: center;
        background-color: #1DB954;
        color: #FFFFFF !important;
        font-size: 11px;
        font-weight: 700;
        text-decoration: none !important;
        border-radius: 20px;
        padding: 4px 12px;
        margin-top: 6px;
        transition: background-color 0.2s, transform 0.1s;
    }
    .spotify-link:hover {
        background-color: #1ed760;
        transform: scale(1.03);
    }
    .spotify-icon {
        margin-right: 6px;
        font-size: 12px;
    }

    /* Input overrides */
    .stTextInput input {
        background: #1A1A2E !important;
        border: 1px solid #2A2A4A !important;
        color: #EAEAEA !important;
        border-radius: 8px !important;
    }
    .stTextInput input:focus {
        border-color: #E94560 !important;
    }

    .stButton button {
        background: #E94560 !important;
        color: white !important;
        border: none !important;
        border-radius: 8px !important;
        font-weight: 600 !important;
        width: 100% !important;
        padding: 12px !important;
    }
    .stButton button:hover {
        background: #C73652 !important;
    }

    .stSelectbox > div > div {
        background: #1A1A2E !important;
        border: 1px solid #2A2A4A !important;
        color: #EAEAEA !important;
    }

    h1 { color: #EAEAEA !important; }
    h2, h3 { color: #EAEAEA !important; }
</style>
""", unsafe_allow_html=True)

# ── Spotify Auth Check ─────────────────────────────────────────────
sp_oauth = get_spotify_oauth()
sp = None
sp_user = None

if sp_oauth:
    sp = check_spotify_auth()
    if sp:
        try:
            sp_user = sp.current_user()
        except Exception:
            sp = None

# ── Load artifacts definition ──────────────────────────────────────
@st.cache_resource(show_spinner="Initializing Recommendation Engine...")
def get_artifacts():
    return load_artifacts()

# ── Landing Page View ──────────────────────────────────────────────
def render_landing_page(sp_oauth):
    show_spotify = st.session_state.get('is_admin', False)

    # Combined CSS and HTML landing page block
    st.markdown("""
    <style>
        .landing-container {
            max-width: 1000px;
            margin: 0 auto;
            padding: 40px 20px;
            text-align: center;
        }
        .landing-hero {
            padding: 60px 20px 40px 20px;
            background: radial-gradient(circle at center, rgba(233, 69, 96, 0.1) 0%, rgba(15, 15, 15, 0) 70%);
        }
        .landing-title {
            font-size: clamp(36px, 8vw, 56px);
            font-weight: 800;
            margin-bottom: 20px;
            background: linear-gradient(135deg, #FF6B8B 0%, #E94560 50%, #4A90E2 100%);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            letter-spacing: -0.02em;
        }
        .landing-tagline {
            font-size: clamp(15px, 2.5vw, 19px);
            color: #AAAAAA;
            max-width: 700px;
            margin: 0 auto 48px auto;
            line-height: 1.6;
            font-weight: 300;
        }
        .feature-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(280px, 1fr));
            gap: 24px;
            margin: 0 auto 60px auto;
            width: 100%;
        }
        .feature-card {
            background: rgba(26, 26, 46, 0.6);
            backdrop-filter: blur(10px);
            border: 1px solid rgba(42, 42, 74, 0.6);
            border-radius: 16px;
            padding: 32px 24px;
            text-align: left;
            transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1);
        }
        .feature-card:hover {
            transform: translateY(-5px);
            border-color: #E94560;
            background: rgba(26, 26, 46, 0.8);
            box-shadow: 0 12px 30px rgba(233, 69, 96, 0.15);
        }
        .feature-icon {
            font-size: 36px;
            margin-bottom: 20px;
            display: inline-block;
        }
        .feature-h3 {
            font-size: 18px;
            font-weight: 600;
            color: #EAEAEA;
            margin-bottom: 12px;
        }
        .feature-p {
            font-size: 13px;
            color: #888888;
            line-height: 1.6;
            margin: 0;
        }
        .landing-cta-container {
            display: flex;
            justify-content: center;
            align-items: center;
            gap: 20px;
            flex-wrap: wrap;
            margin: 0 auto 40px auto;
            max-width: 600px;
        }
        .landing-btn {
            display: inline-flex;
            align-items: center;
            justify-content: center;
            padding: 14px 36px;
            border-radius: 30px;
            font-size: 16px;
            font-weight: 700;
            transition: all 0.2s ease;
            text-decoration: none !important;
            min-width: 200px;
            box-sizing: border-box;
            height: 52px;
        }
        .landing-btn-primary {
            background: linear-gradient(135deg, #E94560 0%, #C73652 100%);
            color: #FFFFFF !important;
            border: none;
            box-shadow: 0 4px 20px rgba(233, 69, 96, 0.4);
        }
        .landing-btn-primary:hover {
            transform: translateY(-2px);
            box-shadow: 0 6px 24px rgba(233, 69, 96, 0.6);
            color: #FFFFFF !important;
        }
        .landing-btn-secondary {
            background: rgba(26, 26, 46, 0.8);
            color: #EAEAEA !important;
            border: 1px solid rgba(42, 42, 74, 1);
        }
        .landing-btn-secondary:hover {
            border-color: #E94560;
            background: #22223B;
            color: #FFFFFF !important;
            transform: translateY(-2px);
        }
        .spotify-icon-span {
            margin-right: 8px;
            font-size: 16px;
        }
    </style>
    """, unsafe_allow_html=True)

    # Build the HTML content
    cta_html = ""
    if show_spotify:
        if sp_oauth:
            auth_url = sp_oauth.get_authorize_url()
            cta_html = f"""<div class="landing-cta-container">
<a href="?explore=true" class="landing-btn landing-btn-primary" target="_self">🚀 Start Exploring</a>
<a href="{auth_url}" class="landing-btn landing-btn-secondary" target="_self"><span class="spotify-icon-span">🔊</span> Connect Spotify</a>
</div>"""
        else:
            cta_html = """<div class="landing-cta-container">
<a href="?explore=true" class="landing-btn landing-btn-primary" target="_self">🚀 Start Exploring</a>
<a href="#" class="landing-btn landing-btn-secondary" style="opacity: 0.5; pointer-events: none;"><span class="spotify-icon-span">🔊</span> Spotify Disabled</a>
</div>"""
    else:
        cta_html = """<div class="landing-cta-container">
<a href="?explore=true" class="landing-btn landing-btn-primary" target="_self">🚀 Start Exploring</a>
</div>"""

    features_html = ""
    if show_spotify:
        features_html = """<div class="feature-grid">
<div class="feature-card">
<div class="feature-icon">🧠</div>
<div class="feature-h3">Hybrid ML Engine</div>
<div class="feature-p">Combines ALS Collaborative Filtering (user behavior) with deep Audio Embeddings (instrumentalness, energy, valence) for highly accurate recommendations.</div>
</div>
<div class="feature-card">
<div class="feature-icon">🎭</div>
<div class="feature-h3">Taste Personas</div>
<div class="feature-p">Explore listening profiles ranging from indie discoverers and metalheads to pop lovers. Match their vibes or search from the entire database.</div>
</div>
<div class="feature-card">
<div class="feature-icon">🔌</div>
<div class="feature-h3">Spotify Integration</div>
<div class="feature-p">Connect your Spotify account to listen to previews inside the widget and instantly export custom recommendations to your private playlists.</div>
</div>
</div>"""
    else:
        features_html = """<div class="feature-grid">
<div class="feature-card">
<div class="feature-icon">🧠</div>
<div class="feature-h3">Hybrid ML Engine</div>
<div class="feature-p">Combines ALS Collaborative Filtering (user behavior) with deep Audio Embeddings (instrumentalness, energy, valence) for highly accurate recommendations.</div>
</div>
<div class="feature-card">
<div class="feature-icon">🎭</div>
<div class="feature-h3">Taste Personas</div>
<div class="feature-p">Explore listening profiles ranging from indie discoverers and metalheads to pop lovers. Match their vibes or search from the entire database.</div>
</div>
</div>"""

    st.markdown(f"""<div class="landing-container">
<div class="landing-hero">
<div class="landing-title">Music Recommender</div>
<div class="landing-tagline">Discover new tracks matching your music taste using collaborative filtering and audio analysis.</div>
</div>
{features_html}
{cta_html}
<div style="height:40px"></div>
<div style="text-align:center;color:#444;font-size:12px;padding:8px">
Built with ALS Collaborative Filtering + Audio Embeddings · 
16,294 tracks · 14,472 users · 834K interactions
</div>
</div>""", unsafe_allow_html=True)

# ── Route View ─────────────────────────────────────────────────────
if 'app_started' not in st.session_state:
    st.session_state['app_started'] = False

if st.session_state['app_started']:
    artifacts = get_artifacts()
    personas = artifacts['personas']

    # Initialize session state for track inputs
    if 'track_name' not in st.session_state:
        st.session_state['track_name'] = ""
    if 'artist_name' not in st.session_state:
        st.session_state['artist_name'] = ""

    # ── Sidebar ────────────────────────────────────────────────────────
    with st.sidebar:
        st.markdown("## 🎵 Music Recommender")
        st.markdown("<p style='color:#888;font-size:13px'>Hybrid ML · ALS + Audio Embeddings</p>",
                    unsafe_allow_html=True)
        st.markdown("---")
        
        # Spotify Profile (Admin Only)
        if st.session_state.get('is_admin', False):
            if sp_user:
                st.markdown("<div class='section-header'>Logged In As</div>", unsafe_allow_html=True)
                profile_img = sp_user['images'][0]['url'] if sp_user.get('images') and len(sp_user['images']) > 0 else "https://via.placeholder.com/40"
                st.markdown(f"""
                <div style='display:flex;align-items:center;gap:12px;margin-bottom:16px'>
                    <img src='{profile_img}' style='width:40px;height:40px;border-radius:50%;border:1px solid #2A2A4A;object-fit:cover;'>
                    <div>
                        <div style='font-weight:600;color:#EAEAEA;font-size:14px'>{sp_user.get('display_name', 'Spotify User')}</div>
                        <div style='font-size:11px;color:#888'>Email: {sp_user.get('email', 'N/A')}</div>
                    </div>
                </div>
                """, unsafe_allow_html=True)
                
                # Debug scopes
                token_info = st.session_state.get('spotify_token_info')
                if token_info and 'scope' in token_info:
                    st.markdown(f"<div style='font-size:10px;color:#888;margin-top:-8px;margin-bottom:12px;font-family:monospace'>Scopes: {token_info['scope']}</div>", unsafe_allow_html=True)
                if st.button("Logout from Spotify", key="spotify_logout_btn"):
                    st.session_state.pop('spotify_token_info', None)
                    st.session_state.pop('spotify_auth_code', None)
                    st.rerun()
            elif sp_oauth:
                st.markdown("<div class='section-header'>Spotify Export</div>", unsafe_allow_html=True)
                auth_url = sp_oauth.get_authorize_url()
                st.markdown(f"<a href='{auth_url}' class='spotify-link' style='width:100%;justify-content:center;margin-bottom:16px'><span class='spotify-icon'>🔊</span> Login to Export Playlists</a>", unsafe_allow_html=True)

            st.markdown("---")

        st.markdown("<div class='section-header'>Select Your Taste Profile</div>",
                    unsafe_allow_html=True)

        persona_names = list(personas.keys())
        selected_persona = st.selectbox(
            "Who are you?",
            persona_names,
            label_visibility="collapsed"
        )

        persona = personas[selected_persona]
        user_id = persona['user_id']

        # Show persona details
        st.markdown(f"""
        <div style='background:#16213E;border-radius:8px;padding:12px;margin-top:8px'>
            <div style='font-size:13px;color:#EAEAEA;font-weight:600'>{selected_persona}</div>
            <div style='font-size:12px;color:#888;margin-top:4px'>{persona['description']}</div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("---")
        st.markdown("<div class='section-header'>How It Works</div>",
                    unsafe_allow_html=True)
        st.markdown("""
        <div style='font-size:12px;color:#888;line-height:1.8'>
            1. Pick a taste persona<br>
            2. Enter a seed track<br>
            3. Hybrid model combines<br>
            &nbsp;&nbsp;&nbsp;• Collaborative filtering (ALS)<br>
            &nbsp;&nbsp;&nbsp;• Audio embeddings (cosine sim)<br>
            4. Get 10 personalized recs
        </div>
        """, unsafe_allow_html=True)

    # ── Main area ──────────────────────────────────────────────────────
    st.markdown("# Find Your Next Favourite Track")
    st.markdown("<p style='color:#888;margin-top:-12px'>Choose a seed song from the persona's library, search the database, or enter manually.</p>",
                unsafe_allow_html=True)

    # Get tracks for the selected persona
    @st.cache_data(show_spinner=False)
    def get_persona_tracks(user_id):
        tf = artifacts['tf']
        utc = artifacts['utc']
        
        # Filter user history and join with track features to get track details
        user_history = utc[utc['user_id'] == user_id]
        merged = pd.merge(user_history, tf, on='track_id', how='inner')
        
        # Sort by play count descending
        merged = merged.sort_values(by='play_count', ascending=False)
        
        # Get unique list of track names and artists
        tracks = merged[['track_name', 'artists']].drop_duplicates().to_dict('records')
        return tracks

    # Get all tracks in the database
    @st.cache_data(show_spinner=False)
    def get_all_tracks():
        tf = artifacts['tf']
        sorted_tf = tf.sort_values(by='track_name')
        tracks = sorted_tf[['track_name', 'artists']].drop_duplicates().to_dict('records')
        return tracks

    # Radio to select seed track source
    seed_source = st.radio(
        "How would you like to choose your seed song?",
        options=["Persona's Listening History 📚", "Search Entire Database 🔍", "Enter Manually ✍️"],
        horizontal=True
    )

    # Handle switching source clears/sets inputs
    if st.session_state.get('last_seed_source') != seed_source:
        st.session_state['last_seed_source'] = seed_source
        if seed_source == "Enter Manually ✍️":
            st.session_state['track_name'] = ""
            st.session_state['artist_name'] = ""

    if seed_source == "Persona's Listening History 📚":
        persona_tracks = get_persona_tracks(user_id)
        track_options = [f"{t['track_name']} — {t['artists']}" for t in persona_tracks]
        if track_options:
            selected_song = st.selectbox(
                "Select a track from this persona's listening history",
                options=track_options,
                index=0,
                key="history_selectbox"
            )
            sel_idx = track_options.index(selected_song)
            chosen_track = persona_tracks[sel_idx]['track_name']
            chosen_artist = persona_tracks[sel_idx]['artists']
            
            if st.session_state.get('last_history_selection') != selected_song:
                st.session_state['track_name'] = chosen_track
                st.session_state['artist_name'] = chosen_artist
                st.session_state['last_history_selection'] = selected_song
        else:
            st.info("This persona has no listening history. Please use search or enter manually.")
            st.session_state['track_name'] = ""
            st.session_state['artist_name'] = ""

    elif seed_source == "Search Entire Database 🔍":
        all_tracks = get_all_tracks()
        all_track_options = [f"{t['track_name']} — {t['artists']}" for t in all_tracks]
        if all_track_options:
            selected_song = st.selectbox(
                "Search and select a track from database (type to search)",
                options=all_track_options,
                index=0,
                key="db_selectbox"
            )
            sel_idx = all_track_options.index(selected_song)
            chosen_track = all_tracks[sel_idx]['track_name']
            chosen_artist = all_tracks[sel_idx]['artists']
            
            if st.session_state.get('last_db_selection') != selected_song:
                st.session_state['track_name'] = chosen_track
                st.session_state['artist_name'] = chosen_artist
                st.session_state['last_db_selection'] = selected_song

    col1, col2, col3 = st.columns([2, 2, 1])

    with col1:
        track_name_val = st.text_input("Track name", value=st.session_state['track_name'], placeholder="e.g. Creep")
        st.session_state['track_name'] = track_name_val

    with col2:
        artist_name_val = st.text_input("Artist name", value=st.session_state['artist_name'], placeholder="e.g. Radiohead")
        st.session_state['artist_name'] = artist_name_val

    # Assign local variable values for subsequent logic
    track_name = st.session_state['track_name']
    artist_name = st.session_state['artist_name']

    with col3:
        st.markdown("<div style='height:28px'></div>", unsafe_allow_html=True)
        get_recs = st.button("Get Recommendations")

    # ── Auto-suggestions/Autofill ──────────────────────────────────────
    tf = artifacts['tf']

    # Suggestions for track name when typing
    if track_name and len(track_name) >= 2:
        exact_match = tf[tf['track_name'].str.lower() == track_name.lower()]
        if exact_match.empty:
            matches = tf[tf['track_name'].str.lower().str.contains(track_name.lower(), na=False)]
            if not matches.empty:
                unique_matches = matches[['track_name', 'artists']].drop_duplicates().head(5)
                # Only show if the suggestions aren't exactly matching the input
                if not (len(unique_matches) == 1 and unique_matches.iloc[0]['track_name'].lower() == track_name.lower()):
                    st.markdown("<p style='font-size:12px;color:#E94560;margin-bottom:6px;font-weight:600'>💡 Suggested Tracks (click to autofill):</p>", unsafe_allow_html=True)
                    cols = st.columns(len(unique_matches))
                    for idx, (_, row) in enumerate(unique_matches.iterrows()):
                        with cols[idx]:
                            btn_label = f"🎵 {row['track_name']}\n({row['artists']})"
                            if st.button(btn_label, key=f"sug_track_{idx}", width="stretch"):
                                st.session_state['track_name'] = row['track_name']
                                st.session_state['artist_name'] = row['artists']
                                st.rerun()

    # Suggestions for artist name when typing
    if artist_name and len(artist_name) >= 2:
        exact_match_artist = tf[tf['artists'].str.lower() == artist_name.lower()]
        if exact_match_artist.empty:
            matches_artist = tf[tf['artists'].str.lower().str.contains(artist_name.lower(), na=False)]
            if not matches_artist.empty:
                unique_artists = matches_artist['artists'].drop_duplicates().head(5)
                # Only show if the suggestions aren't exactly matching the input
                if not (len(unique_artists) == 1 and unique_artists.iloc[0].lower() == artist_name.lower()):
                    st.markdown("<p style='font-size:12px;color:#4A90E2;margin-bottom:6px;font-weight:600'>🎤 Suggested Artists (click to autofill):</p>", unsafe_allow_html=True)
                    cols = st.columns(len(unique_artists))
                    for idx, artist in enumerate(unique_artists):
                        with cols[idx]:
                            if st.button(f"👤 {artist}", key=f"sug_art_{idx}", width="stretch"):
                                st.session_state['artist_name'] = artist
                                st.rerun()

    # ── Results ────────────────────────────────────────────────────────
    if get_recs:
        if not track_name or not artist_name:
            st.warning("Please enter both a track name and artist name.")
            st.session_state['show_recs'] = False
        else:
            with st.spinner("Finding recommendations..."):
                result, seed_info, suggestion, scenario = hybrid_recommend(
                    user_id=user_id,
                    track_name=track_name,
                    artist_name=artist_name,
                    artifacts=artifacts
                )
                st.session_state['rec_result'] = result
                st.session_state['rec_seed_info'] = seed_info
                st.session_state['rec_suggestion'] = suggestion
                st.session_state['rec_scenario'] = scenario
                st.session_state['show_recs'] = True

    if st.session_state.get('show_recs', False):
        result = st.session_state.get('rec_result')
        seed_info = st.session_state.get('rec_seed_info')
        suggestion = st.session_state.get('rec_suggestion')
        scenario = st.session_state.get('rec_scenario')

        if result is None and suggestion:
            st.error(f"Track not found. Did you mean: **{suggestion}**?")

        elif result is None:
            st.error("Track not found in our database. Try a different spelling.")

        else:
            # Scenario badge
            st.markdown(f"<div class='scenario-badge'>{scenario}</div>",
                        unsafe_allow_html=True)

            # Two column layout
            left_col, right_col = st.columns([3, 2])

            with left_col:
                st.markdown("<div class='section-header'>Recommendations</div>",
                            unsafe_allow_html=True)

                for i, (_, row) in enumerate(result.iterrows()):
                    als_pct = int(row['als_norm'] * 100)
                    content_pct = int(row['content_norm'] * 100)
                    hybrid_pct = int(row['hybrid_score'] * 100)
                    track_id = row['track_id']

                    # Fetch Spotify OEmbed metadata (cached)
                    sp_metadata = get_spotify_metadata(track_id)
                    img_html = ""
                    spotify_url = f"https://open.spotify.com/track/{track_id}"
                    
                    if sp_metadata and 'thumbnail_url' in sp_metadata:
                        img_html = f'<img class="album-art" src="{sp_metadata["thumbnail_url"]}" alt="Album Art"/>'
                    else:
                        # Fallback default music notes placeholder icon or style
                        img_html = f'<div class="album-art" style="display:flex;align-items:center;justify-content:center;background:#16213E;color:#E94560;font-size:28px">🎵</div>'

                    st.markdown(f"""
                    <div class='rec-card'>
                        <div style='display:flex;align-items:flex-start;gap:16px'>
                            <div class='rank-num'>#{i+1:02d}</div>
                            {img_html}
                            <div style='flex:1'>
                                <div class='track-title'>{row['track_name']}</div>
                                <div class='track-artist'>{row['artists']}</div>
                                <span class='genre-badge'>{row['track_genre']}</span>
                                <span class='genre-badge' style='color:#E94560;border-color:#E94560'>
                                    {hybrid_pct}% match
                                </span>
                                <br>
                                <a href='{spotify_url}' target='_blank' class='spotify-link'>
                                    <span class='spotify-icon'>🔊</span> Listen on Spotify
                                </a>
                                <div class='score-bar-container'>
                                    <div class='score-label'>COLLABORATIVE · {als_pct}%</div>
                                    <div class='score-bar' style='width:{als_pct}%;background:#E94560'></div>
                                    <div class='score-label'>AUDIO SIMILARITY · {content_pct}%</div>
                                    <div class='score-bar' style='width:{content_pct}%;background:#4A90E2'></div>
                                </div>
                            </div>
                        </div>
                    </div>
                    """, unsafe_allow_html=True)
                    
                    # Embed Player
                    with st.expander("▶️ Play Preview Widget"):
                        embed_url = f"https://open.spotify.com/embed/track/{track_id}?utm_source=generator&theme=0"
                        st.iframe(embed_url, height=80)
                        st.markdown("<p style='font-size:11px;color:#888;margin-top:-5px;margin-bottom:5px'>💡 <b>Note:</b> Make sure you are logged into Spotify in this browser to hear the preview. Free accounts play a 30-second preview, while Premium accounts play full songs.</p>", unsafe_allow_html=True)

            with right_col:
                st.markdown("<div class='section-header'>Audio Profile</div>",
                            unsafe_allow_html=True)

                # Radar chart — seed vs top 3 recs
                audio_cols = ['danceability', 'energy', 'valence',
                              'acousticness', 'instrumentalness']

                tf = artifacts['tf']
                seed_row = tf[tf['track_id'] == seed_info['track_id']]

                fig = go.Figure()

                if not seed_row.empty:
                    seed_vals = seed_row.iloc[0][audio_cols].values.tolist()
                    seed_vals += [seed_vals[0]]
                    labels = [c.capitalize() for c in audio_cols] + [audio_cols[0].capitalize()]

                    fig.add_trace(go.Scatterpolar(
                        r=seed_vals,
                        theta=labels,
                        fill='toself',
                        name=f"🎵 {seed_info['track_name']}",
                        line_color='#E94560',
                        fillcolor='rgba(233,69,96,0.15)'
                    ))

                # Top 3 recommendations average
                top3_ids = result.head(3)['track_id'].values
                top3_rows = tf[tf['track_id'].isin(top3_ids)]

                if not top3_rows.empty:
                    rec_vals = top3_rows[audio_cols].mean().values.tolist()
                    rec_vals += [rec_vals[0]]

                    fig.add_trace(go.Scatterpolar(
                        r=rec_vals,
                        theta=labels,
                        fill='toself',
                        name='Top 3 Recs (avg)',
                        line_color='#4A90E2',
                        fillcolor='rgba(74,144,226,0.15)'
                    ))

                fig.update_layout(
                    polar=dict(
                        bgcolor='#1A1A2E',
                        radialaxis=dict(
                            visible=True,
                            range=[0, 1],
                            gridcolor='#2A2A4A',
                            tickfont=dict(color='#888888', size=9)
                        ),
                        angularaxis=dict(
                            gridcolor='#2A2A4A',
                            tickfont=dict(color='#EAEAEA', size=11)
                        )
                    ),
                    paper_bgcolor='#0F0F0F',
                    plot_bgcolor='#0F0F0F',
                    font=dict(color='#EAEAEA'),
                    legend=dict(
                        font=dict(color='#EAEAEA', size=11),
                        bgcolor='#1A1A2E',
                        bordercolor='#2A2A4A'
                    ),
                    margin=dict(l=40, r=40, t=40, b=40),
                    height=350
                )

                st.plotly_chart(fig, width="stretch")

                # Score breakdown
                st.markdown("<div class='section-header'>Score Breakdown</div>",
                            unsafe_allow_html=True)

                avg_als = result['als_norm'].mean()
                avg_content = result['content_norm'].mean()

                st.markdown(f"""
                <div style='background:#1A1A2E;border-radius:8px;padding:16px'>
                    <div style='display:flex;justify-content:space-between;margin-bottom:8px'>
                        <span style='font-size:12px;color:#888'>Collaborative (ALS)</span>
                        <span style='font-family:monospace;font-size:12px;color:#E94560'>
                            {avg_als:.2f}
                        </span>
                    </div>
                    <div style='height:6px;background:#16213E;border-radius:3px;margin-bottom:12px'>
                        <div style='height:6px;background:#E94560;border-radius:3px;
                            width:{int(avg_als*100)}%'></div>
                    </div>
                    <div style='display:flex;justify-content:space-between;margin-bottom:8px'>
                        <span style='font-size:12px;color:#888'>Audio Similarity</span>
                        <span style='font-family:monospace;font-size:12px;color:#4A90E2'>
                            {avg_content:.2f}
                        </span>
                    </div>
                    <div style='height:6px;background:#16213E;border-radius:3px'>
                        <div style='height:6px;background:#4A90E2;border-radius:3px;
                            width:{int(avg_content*100)}%'></div>
                    </div>
                </div>
                """, unsafe_allow_html=True)

            # --- Export to Spotify (Admin Only) ---
            if st.session_state.get('is_admin', False):
                st.markdown("---")
                st.markdown("<div class='section-header'>Export Playlist</div>", unsafe_allow_html=True)
                
                if not sp_oauth:
                    st.info("⚠️ Spotify Export is not configured. Please set `SPOTIPY_CLIENT_ID` and `SPOTIPY_CLIENT_SECRET` in the `.env` file.")
                elif not sp:
                    auth_url = sp_oauth.get_authorize_url()
                    st.markdown(f"To export these recommendations, please [**Login with Spotify**]({auth_url}).")
                else:
                    playlist_name = st.text_input("Playlist Name", value=f"Recommendations for {seed_info['track_name']}")
                    if st.button("Export to Spotify Playlist"):
                        with st.spinner("Creating playlist..."):
                            try:
                                playlist = sp._post("me/playlists", payload={
                                    "name": playlist_name,
                                    "public": True,
                                    "description": "Recommendations generated by Music Recommender"
                                })
                                
                                # Spotify track URIs
                                track_uris = [f"spotify:track:{row['track_id']}" for _, row in result.iterrows()]
                                
                                sp.playlist_add_items(playlist['id'], track_uris)
                                st.success(f"✅ Playlist '{playlist_name}' created successfully!")
                                st.markdown(f"[Open in Spotify]({playlist['external_urls']['spotify']})")
                            except Exception as e:
                                err_msg = str(e)
                                st.error(f"Failed to create playlist: {err_msg}")
                                if "403" in err_msg or "Forbidden" in err_msg:
                                    st.info("""
                                    💡 **Why did this happen?**
                                    This is a Spotify API permissions error (403 Forbidden).
                                    
                                    **How to fix:**
                                    1. **Developer App Mode**: If your Spotify application is in **Development Mode** on the Spotify Developer Dashboard, you **must** manually add your Spotify account email to the **Users and Access** section of your app settings.
                                    2. **Re-authenticate**: Try logging out and logging back in to ensure your access token requests the updated write permissions (`playlist-modify-private`).
                                    """)

    # ── Footer ─────────────────────────────────────────────────────────
    st.markdown("---")
    st.markdown("""
    <div style='text-align:center;color:#444;font-size:12px;padding:8px'>
        Built with ALS Collaborative Filtering + Audio Embeddings · 
        16,294 tracks · 14,472 users · 834K interactions
    </div>
    """, unsafe_allow_html=True)
else:
    render_landing_page(sp_oauth)