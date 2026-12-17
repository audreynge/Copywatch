import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

SIMILARITY_THRESHOLD = 0.85

def flag_infringements(crop_embeddings, reference_embeddings, crops, reference_ids, threshold=SIMILARITY_THRESHOLD):
    """
    Matches each candidate crop to its single most similar reference and flags it
    if the similarity meets the threshold. Returns one match per (candidate, reference)
    pair, keeping its best-scoring crop.

    crops has one row per crop embedding, with candidate_id and crop columns.
    """
    # Mama Elephant photos all share one style, so a tile scores high against many products:
    # only the best reference per crop counts
    sim_matrix = cosine_similarity(crop_embeddings, reference_embeddings)
    best_refs = sim_matrix.argmax(axis=1)
    best_scores = sim_matrix[np.arange(len(sim_matrix)), best_refs]

    best_by_pair = {}
    for i in np.flatnonzero(best_scores >= threshold):
        pair = (crops['candidate_id'].iloc[i], reference_ids[best_refs[i]])
        if pair not in best_by_pair or best_scores[i] > best_by_pair[pair]['similarity']:
            best_by_pair[pair] = {
                'candidate_id': pair[0],
                'reference_id': pair[1],
                'crop': crops['crop'].iloc[i],
                'similarity': float(best_scores[i]),
            }

    return sorted(best_by_pair.values(), key=lambda x: x['similarity'], reverse=True)


if __name__ == '__main__':
    import db

    conn = db.connect()
    crops, crop_embeddings = db.load_crops(conn)
    reference_ids, reference_embeddings = db.load_reference_embeddings(conn)
    if not len(crops) or not reference_ids:
        raise SystemExit('Nothing to compare yet: run the full pipeline first')

    flagged = flag_infringements(crop_embeddings, reference_embeddings, crops, reference_ids)
    new_pairs = set(db.record_matches(conn, flagged))
    conn.commit()

    new_matches = [m for m in db.list_matches(conn) if (m['listing_id'], m['reference_id']) in new_pairs]
    print(f'{len(flagged)} match(es) at similarity >= {SIMILARITY_THRESHOLD}, {len(new_matches)} new:\n')
    for match in new_matches:
        print(db.format_match(match))
    print(f"{len(db.list_matches(conn, 'new'))} match(es) waiting for review: copywatch matches --status new")
