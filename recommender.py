import numpy as np
import pandas as pd
import joblib
import scipy.sparse as sparse
from implicit.als import AlternatingLeastSquares
from sklearn.neighbors import NearestNeighbors
from rapidfuzz import process
import os

# ── Load all artifacts ─────────────────────────────────────────────
BASE = os.path.dirname(os.path.abspath(__file__))
MODELS = os.path.join(BASE, 'models')
DATA = os.path.join(BASE, 'data', 'processed')

def load_artifacts():
    artifacts = {}
    
    artifacts['user_encoder'] = joblib.load(f'{MODELS}/user_encoder.pkl')
    artifacts['track_encoder'] = joblib.load(f'{MODELS}/track_encoder.pkl')
    artifacts['scaler'] = joblib.load(f'{MODELS}/content_scaler.pkl')
    artifacts['nn_model'] = joblib.load(f'{MODELS}/nn_model.pkl')
    artifacts['sparse_user_item'] = sparse.load_npz(f'{MODELS}/sparse_user_item.npz')
    artifacts['feature_matrix_scaled'] = np.load(f'{MODELS}/feature_matrix_scaled.npy')
    artifacts['cold_start_pool'] = joblib.load(f'{MODELS}/cold_start_pool.pkl')
    artifacts['personas'] = joblib.load(f'{MODELS}/personas.pkl')
    
    # Load ALS model
    model = AlternatingLeastSquares(factors=50, iterations=20, 
                                     regularization=0.1, alpha=40)
    model = model.load(f'{MODELS}/als_model')
    artifacts['model'] = model
    
    # Load data
    tf_path = f'{DATA}/track_features.csv.gz' if os.path.exists(f'{DATA}/track_features.csv.gz') else f'{DATA}/track_features.csv'
    utc_path = f'{DATA}/user_track_counts.csv.gz' if os.path.exists(f'{DATA}/user_track_counts.csv.gz') else f'{DATA}/user_track_counts.csv'
    artifacts['tf'] = pd.read_csv(tf_path)
    artifacts['utc'] = pd.read_csv(utc_path)
    
    # Pre-build lookup dictionary for track features (with indices) to optimize hybrid_recommend
    tf_with_idx = artifacts['tf'].copy()
    tf_with_idx['tf_idx'] = tf_with_idx.index
    artifacts['tf_dict'] = tf_with_idx.set_index('track_id')[['track_name', 'artists', 'track_genre', 'tf_idx']].to_dict('index')
    
    return artifacts

# ── Audio feature columns ──────────────────────────────────────────
AUDIO_COLS = ['danceability', 'energy', 'valence', 
              'acousticness', 'instrumentalness', 'tempo', 'loudness']

# ── Find track ─────────────────────────────────────────────────────
def find_track(track_name, artist_name, tf, cold_start_pool, 
               feature_matrix_scaled, scaler):
    # Layer 1 — working dataset
    mask = (
        tf['track_name'].str.lower() == track_name.lower()
    ) & (
        tf['artists'].str.lower().str.contains(artist_name.lower(), na=False)
    )
    matches = tf[mask]
    
    if not matches.empty:
        idx = matches.index[0]
        vector = feature_matrix_scaled[idx].reshape(1, -1)
        return vector, matches.iloc[0], True, idx
    
    # Layer 2 — cold start pool
    mask2 = (
        cold_start_pool['track_name'].str.lower() == track_name.lower()
    ) & (
        cold_start_pool['artists'].str.lower().str.contains(artist_name.lower(), na=False)
    )
    matches2 = cold_start_pool[mask2]
    
    if not matches2.empty:
        row = matches2.iloc[0]
        fv = np.array([[row['danceability'], row['energy'], row['valence'],
                        row['acousticness'], row['instrumentalness'],
                        row['tempo'], row['loudness']]])
        vector = scaler.transform(fv)
        return vector, row, False, None
    
    # Layer 3 — fuzzy match
    all_names = pd.concat([
        tf[['track_name', 'artists']],
        cold_start_pool[['track_name', 'artists']]
    ]).drop_duplicates()
    
    search_strings = (all_names['track_name'] + ' ' + all_names['artists']).tolist()
    query = f"{track_name} {artist_name}"
    result = process.extractOne(query, search_strings)
    
    if result and result[1] >= 70:
        return None, None, None, result[0]  # return suggestion
    
    return None, None, None, None

# ── Main recommendation function ───────────────────────────────────
def hybrid_recommend(user_id, track_name, artist_name, artifacts, n=10, alpha=0.5):
    tf = artifacts['tf']
    utc = artifacts['utc']
    model = artifacts['model']
    nn_model = artifacts['nn_model']
    user_encoder = artifacts['user_encoder']
    track_encoder = artifacts['track_encoder']
    sparse_user_item = artifacts['sparse_user_item']
    feature_matrix_scaled = artifacts['feature_matrix_scaled']
    cold_start_pool = artifacts['cold_start_pool']
    scaler = artifacts['scaler']
    
    # Get pre-built lookup dict for O(1) track lookup
    tf_dict = artifacts.get('tf_dict')
    if tf_dict is None:
        tf_with_idx = tf.copy()
        tf_with_idx['tf_idx'] = tf_with_idx.index
        tf_dict = tf_with_idx.set_index('track_id')[['track_name', 'artists', 'track_genre', 'tf_idx']].to_dict('index')

    # Find seed track
    seed_vector, seed_info, in_working_set, fuzzy_suggestion = find_track(
        track_name, artist_name, tf, cold_start_pool, 
        feature_matrix_scaled, scaler
    )

    if seed_vector is None:
        return None, None, fuzzy_suggestion, None

    scenario = None

    # Content candidates
    distances, indices = nn_model.kneighbors(seed_vector, n_neighbors=51)
    content_pool = {}
    seen_ids = set()

    # Precalculate seed index value before loop to avoid repeated pandas lookups
    seed_idx = seed_idx_val(seed_info, tf) if in_working_set else -1

    for idx, dist in zip(indices[0], distances[0]):
        if in_working_set and idx == seed_idx:
            continue
        row = tf.iloc[idx]
        tid = row['track_id']
        if tid in seen_ids:
            continue
        seen_ids.add(tid)
        content_pool[tid] = {
            'track_id': tid,
            'artists': row['artists'],
            'track_name': row['track_name'],
            'track_genre': row['track_genre'],
            'content_score': float(1 - dist),
            'tf_idx': idx
        }

    # ALS candidates
    is_known_user = user_id in user_encoder.classes_
    als_pool = {}
    track_idx_to_als = {}
    
    # Fast class array lookup instead of slow inverse_transform on scalar elements
    track_classes = track_encoder.classes_

    if is_known_user and in_working_set:
        scenario = "🔀 Full Hybrid Mode"
        user_idx = user_encoder.transform([user_id])[0]
        user_row = sparse_user_item[user_idx]
        all_recs = model.recommend(user_idx, user_row, N=100,
                                   filter_already_liked_items=True)
        track_idx_to_als = dict(zip(all_recs[0].tolist(), all_recs[1].tolist()))

        for t_idx, score in zip(all_recs[0], all_recs[1]):
            tid = track_classes[t_idx]
            row = tf_dict.get(tid)
            if row is None or tid in seen_ids:
                continue
            seen_ids.add(tid)
            als_pool[tid] = {
                'track_id': tid,
                'artists': row['artists'],
                'track_name': row['track_name'],
                'track_genre': row['track_genre'],
                'content_score': 0.0,
                'tf_idx': row['tf_idx']
            }

    elif in_working_set:
        scenario = "🎵 Item-Based CF + Content"
        seed_track_idx = track_encoder.transform([seed_info['track_id']])[0]
        similar_items = model.similar_items(seed_track_idx, N=100)
        track_idx_to_als = dict(zip(similar_items[0].tolist(), similar_items[1].tolist()))

        for t_idx, score in zip(similar_items[0], similar_items[1]):
            tid = track_classes[t_idx]
            row = tf_dict.get(tid)
            if row is None or tid in seen_ids:
                continue
            seen_ids.add(tid)
            als_pool[tid] = {
                'track_id': tid,
                'artists': row['artists'],
                'track_name': row['track_name'],
                'track_genre': row['track_genre'],
                'content_score': 0.0,
                'tf_idx': row['tf_idx']
            }
    else:
        scenario = "🎼 Content-Based Only (Cold Start)"

    # Compute content scores for ALS-only candidates
    if als_pool:
        als_indices = [v['tf_idx'] for v in als_pool.values()]
        als_vectors = feature_matrix_scaled[als_indices]
        cos_sim = (als_vectors @ seed_vector.T).flatten() / (
            np.linalg.norm(als_vectors, axis=1) * 
            np.linalg.norm(seed_vector) + 1e-9
        )
        for i, tid in enumerate(als_pool.keys()):
            als_pool[tid]['content_score'] = float(cos_sim[i])

    # Merge pools
    all_pool = {**als_pool, **content_pool}
    candidates_df = pd.DataFrame(list(all_pool.values()))

    # ALS scores for all candidates
    trackid_to_idx = {tid: i for i, tid in enumerate(track_encoder.classes_)}

    def get_als_score(tid):
        idx = trackid_to_idx.get(tid, -1)
        return track_idx_to_als.get(idx, 0.0)

    candidates_df['als_score'] = candidates_df['track_id'].apply(get_als_score)

    # Normalize
    for col, norm_col in [('als_score', 'als_norm'), 
                           ('content_score', 'content_norm')]:
        mn, mx = candidates_df[col].min(), candidates_df[col].max()
        candidates_df[norm_col] = (candidates_df[col] - mn) / (mx - mn + 1e-9)

    # Hybrid score
    candidates_df['hybrid_score'] = (
        alpha * candidates_df['als_norm'] +
        (1 - alpha) * candidates_df['content_norm']
    )

    # Filter listened + seed
    user_listened = set(utc[utc['user_id'] == user_id]['track_id'].values)
    candidates_df = candidates_df[~candidates_df['track_id'].isin(user_listened)]
    candidates_df = candidates_df[
        candidates_df['track_id'] != seed_info['track_id']
    ]

    # Diversity — max 2 per artist
    result = (
        candidates_df
        .sort_values('hybrid_score', ascending=False)
        .groupby('artists').head(2)
        .sort_values('hybrid_score', ascending=False)
        .head(n)
    )

    return result, seed_info, None, scenario


def seed_idx_val(seed_info, tf):
    matches = tf[tf['track_id'] == seed_info['track_id']]
    if matches.empty:
        return -1
    return matches.index[0]