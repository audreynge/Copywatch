import os
import numpy as np
import pandas as pd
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
    crop_embeddings = np.load('data/candidate_embeddings.npy')
    reference_embeddings = np.load('data/reference_embeddings.npy')
    crops = pd.read_csv('data/candidate_crops.csv', dtype=str)
    reference_ids = [os.path.splitext(f)[0] for f in sorted(os.listdir('data/reference_images'))]

    flagged = flag_infringements(crop_embeddings, reference_embeddings, crops, reference_ids)

    candidates = pd.read_csv('data/candidate_products.csv', dtype=str).set_index('product_id')
    references = pd.read_csv('data/reference_products.csv', dtype=str).set_index('product_id')

    if not flagged:
        print(f'No infringements found above threshold {SIMILARITY_THRESHOLD}')
    else:
        print(f'Found {len(flagged)} potential infringement(s):\n')
        for match in flagged:
            candidate = candidates.loc[match['candidate_id']]
            reference = references.loc[match['reference_id']]
            print(f"  {reference['title']}  (similarity: {match['similarity']:.4f}, crop: {match['crop']})")
            print(f"    original: {reference['url']}")
            print(f"    listing:  {candidate['url'].split('?')[0]}\n")
