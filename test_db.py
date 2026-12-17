import unittest
import numpy as np
import db


def reference(product_id, image_url):
  return {'product_id': product_id, 'title': f'Stamp {product_id}', 'url': f'https://shop/{product_id}', 'image_url': image_url}


def listing(listing_id, image_url):
  return {'product_id': listing_id, 'title': f'Listing {listing_id}', 'url': f'https://ali/{listing_id}', 'image_url': image_url}


class DbTest(unittest.TestCase):
  def setUp(self):
    self.conn = db.connect(':memory:')

  def test_reference_keeps_embedding_for_same_image_and_clears_it_for_new_one(self):
    db.upsert_references(self.conn, [reference('1', 'a.png?v=1'), reference('2', 'b.png?v=1')])
    db.save_reference_embedding(self.conn, '1', [1.0, 0.0])
    db.save_reference_embedding(self.conn, '2', [0.0, 1.0])

    db.upsert_references(self.conn, [reference('1', 'a.png?v=1'), reference('2', 'b.png?v=2')])

    ids, embeddings = db.load_reference_embeddings(self.conn)
    self.assertEqual(ids, ['1'])
    np.testing.assert_array_equal(embeddings, [[1.0, 0.0]])
    self.assertEqual([r['product_id'] for r in db.references_needing_embeddings(self.conn)], ['2'])

  def test_listing_keeps_first_seen_and_needs_crops_again_when_image_changes(self):
    db.upsert_listings(self.conn, [listing('L1', 'x.jpg')], 'search-1')
    db.save_listing_crops(self.conn, 'L1', 'x.jpg', ['whole', '2x2 r0c0'], np.eye(2))
    self.conn.execute("UPDATE listings SET first_seen = '2026-01-01T00:00:00+00:00'")
    self.assertEqual(db.listings_needing_crops(self.conn), [])

    db.upsert_listings(self.conn, [listing('L1', 'y.jpg')], 'search-2')

    row = self.conn.execute('SELECT first_seen, last_seen, search_url FROM listings').fetchone()
    self.assertEqual(row['first_seen'], '2026-01-01T00:00:00+00:00')
    self.assertNotEqual(row['last_seen'], row['first_seen'])
    self.assertEqual(row['search_url'], 'search-2')
    self.assertEqual([r['listing_id'] for r in db.listings_needing_crops(self.conn)], ['L1'])

  def test_crop_embeddings_round_trip(self):
    db.upsert_listings(self.conn, [listing('L1', 'x.jpg')], 'search')
    db.save_listing_crops(self.conn, 'L1', 'x.jpg', ['whole', '2x2 r0c0'], [[0.25, -1.5], [3.0, 0.125]])

    crops, embeddings = db.load_crops(self.conn)

    self.assertEqual(list(crops['crop']), ['2x2 r0c0', 'whole'])
    self.assertEqual(list(crops['candidate_id']), ['L1', 'L1'])
    np.testing.assert_array_equal(embeddings, [[3.0, 0.125], [0.25, -1.5]])

  def test_record_matches_keeps_status_and_best_score(self):
    db.upsert_references(self.conn, [reference('R1', 'a.png')])
    db.upsert_listings(self.conn, [listing('L1', 'x.jpg')], 'search')
    match = {'candidate_id': 'L1', 'reference_id': 'R1', 'crop': 'whole', 'similarity': 0.9}

    self.assertEqual(db.record_matches(self.conn, [match]), [('L1', 'R1')])
    db.set_match_status(self.conn, 'L1', 'R1', 'confirmed')
    self.assertEqual(db.record_matches(self.conn, [{**match, 'crop': '3x3 r1c1', 'similarity': 0.95}]), [])
    self.assertEqual(db.record_matches(self.conn, [{**match, 'crop': '2x2 r0c0', 'similarity': 0.87}]), [])

    [row] = db.list_matches(self.conn)
    self.assertEqual((row['status'], row['crop'], row['similarity']), ('confirmed', '3x3 r1c1', 0.95))

  def test_set_match_status_rejects_unknown_match_and_status(self):
    with self.assertRaises(ValueError):
      db.set_match_status(self.conn, 'L1', 'R1', 'confirmed')
    with self.assertRaises(ValueError):
      db.set_match_status(self.conn, 'L1', 'R1', 'maybe')


if __name__ == '__main__':
  unittest.main()
