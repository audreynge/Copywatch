import os
import sqlite3
from datetime import datetime, timezone
import numpy as np
import pandas as pd

DB_PATH = 'data/copywatch.db'
MATCH_STATUSES = ('new', 'confirmed', 'false_positive')

SCHEMA = '''
CREATE TABLE IF NOT EXISTS reference_products (
  product_id TEXT PRIMARY KEY,
  title TEXT,
  url TEXT,
  image_url TEXT,
  embedding BLOB  -- NULL until embedded, and again whenever the image URL changes
);
CREATE TABLE IF NOT EXISTS listings (
  listing_id TEXT PRIMARY KEY,
  title TEXT,
  url TEXT,
  image_url TEXT,
  search_url TEXT,  -- the search that last found it
  first_seen TEXT,
  last_seen TEXT
);
CREATE TABLE IF NOT EXISTS listing_crops (
  listing_id TEXT REFERENCES listings ON DELETE CASCADE,
  crop TEXT,
  image_url TEXT,  -- the image these crops came from, so a changed listing image is embedded again
  embedding BLOB,
  PRIMARY KEY (listing_id, crop)
);
CREATE TABLE IF NOT EXISTS matches (
  listing_id TEXT REFERENCES listings ON DELETE CASCADE,
  reference_id TEXT REFERENCES reference_products ON DELETE CASCADE,
  crop TEXT,
  similarity REAL,
  first_found TEXT,
  status TEXT NOT NULL DEFAULT 'new' CHECK (status IN ('new', 'confirmed', 'false_positive')),
  PRIMARY KEY (listing_id, reference_id)
);
'''


def connect(path: str = DB_PATH) -> sqlite3.Connection:
  """
  Opens the database, creating it and its tables if needed.
  """
  if path != ':memory:':
    os.makedirs(os.path.dirname(path), exist_ok=True)
  conn = sqlite3.connect(path)
  conn.row_factory = sqlite3.Row
  conn.execute('PRAGMA foreign_keys = ON')
  conn.executescript(SCHEMA)
  return conn


def _now() -> str:
  return datetime.now(timezone.utc).isoformat(timespec='seconds')


def _to_blob(embedding) -> bytes:
  return np.asarray(embedding, dtype=np.float32).tobytes()


def _from_blobs(blobs) -> np.ndarray:
  return np.array([np.frombuffer(b, dtype=np.float32) for b in blobs])


def upsert_references(conn: sqlite3.Connection, rows: list[dict]) -> None:
  """
  Adds or updates reference products. An unchanged image URL keeps its embedding;
  a new one clears it so the replaced photo is embedded again.
  Products no longer in the shop are kept, since copies of them still count.
  """
  conn.executemany('''
    INSERT INTO reference_products (product_id, title, url, image_url)
    VALUES (:product_id, :title, :url, :image_url)
    ON CONFLICT (product_id) DO UPDATE SET
      title = excluded.title,
      url = excluded.url,
      embedding = CASE WHEN image_url = excluded.image_url THEN embedding END,
      image_url = excluded.image_url
  ''', [{**row, 'product_id': str(row['product_id'])} for row in rows])


def references_needing_embeddings(conn: sqlite3.Connection) -> list[sqlite3.Row]:
  return conn.execute('SELECT product_id, image_url FROM reference_products WHERE embedding IS NULL').fetchall()


def save_reference_embedding(conn: sqlite3.Connection, product_id: str, embedding) -> None:
  conn.execute('UPDATE reference_products SET embedding = ? WHERE product_id = ?', (_to_blob(embedding), product_id))


def load_reference_embeddings(conn: sqlite3.Connection) -> tuple[list[str], np.ndarray]:
  rows = conn.execute('SELECT product_id, embedding FROM reference_products WHERE embedding IS NOT NULL ORDER BY product_id').fetchall()
  return [r['product_id'] for r in rows], _from_blobs(r['embedding'] for r in rows)


def upsert_listings(conn: sqlite3.Connection, products: list[dict], search_url: str) -> None:
  """
  Adds or updates scraped listings. first_seen is kept; last_seen moves to now.
  """
  now = _now()
  conn.executemany('''
    INSERT INTO listings (listing_id, title, url, image_url, search_url, first_seen, last_seen)
    VALUES (:product_id, :title, :url, :image_url, :search_url, :now, :now)
    ON CONFLICT (listing_id) DO UPDATE SET
      title = excluded.title,
      url = excluded.url,
      image_url = excluded.image_url,
      search_url = excluded.search_url,
      last_seen = excluded.last_seen
  ''', [{**p, 'search_url': search_url, 'now': now} for p in products])


def listings_needing_crops(conn: sqlite3.Connection) -> list[sqlite3.Row]:
  """
  Listings with no crops yet, or whose image changed since their crops were embedded.
  """
  return conn.execute('''
    SELECT listing_id, image_url FROM listings l
    WHERE NOT EXISTS (
      SELECT 1 FROM listing_crops c WHERE c.listing_id = l.listing_id AND c.image_url = l.image_url
    )
  ''').fetchall()


def save_listing_crops(conn: sqlite3.Connection, listing_id: str, image_url: str, labels: list[str], embeddings) -> None:
  conn.execute('DELETE FROM listing_crops WHERE listing_id = ?', (listing_id,))
  conn.executemany(
    'INSERT INTO listing_crops (listing_id, crop, image_url, embedding) VALUES (?, ?, ?, ?)',
    [(listing_id, label, image_url, _to_blob(e)) for label, e in zip(labels, embeddings)],
  )


def load_crops(conn: sqlite3.Connection) -> tuple[pd.DataFrame, np.ndarray]:
  """
  Returns one row per crop (candidate_id, crop) and the matching embeddings.
  """
  rows = conn.execute('SELECT listing_id, crop, embedding FROM listing_crops ORDER BY listing_id, crop').fetchall()
  crops = pd.DataFrame({'candidate_id': [r['listing_id'] for r in rows], 'crop': [r['crop'] for r in rows]})
  return crops, _from_blobs(r['embedding'] for r in rows)


def record_matches(conn: sqlite3.Connection, flagged: list[dict]) -> list[tuple[str, str]]:
  """
  Saves flagged matches and returns the (listing_id, reference_id) pairs not seen before.
  A status you've set is never overwritten; a better-scoring crop replaces a worse one.
  """
  new_pairs = []
  for match in flagged:
    pair = (match['candidate_id'], match['reference_id'])
    exists = conn.execute('SELECT 1 FROM matches WHERE listing_id = ? AND reference_id = ?', pair).fetchone()
    if not exists:
      new_pairs.append(pair)
    conn.execute('''
      INSERT INTO matches (listing_id, reference_id, crop, similarity, first_found)
      VALUES (?, ?, ?, ?, ?)
      ON CONFLICT (listing_id, reference_id) DO UPDATE SET
        crop = CASE WHEN excluded.similarity > similarity THEN excluded.crop ELSE crop END,
        similarity = MAX(similarity, excluded.similarity)
    ''', (*pair, match['crop'], match['similarity'], _now()))
  return new_pairs


def list_matches(conn: sqlite3.Connection, status: str | None = None) -> list[sqlite3.Row]:
  return conn.execute('''
    SELECT m.listing_id, m.reference_id, m.crop, m.similarity, m.first_found, m.status,
           r.title AS reference_title, r.url AS reference_url, l.url AS listing_url
    FROM matches m
    JOIN reference_products r ON r.product_id = m.reference_id
    JOIN listings l ON l.listing_id = m.listing_id
    WHERE ? IS NULL OR m.status = ?
    ORDER BY m.similarity DESC
  ''', (status, status)).fetchall()


def set_match_status(conn: sqlite3.Connection, listing_id: str, reference_id: str, status: str) -> None:
  if status not in MATCH_STATUSES:
    raise ValueError(f'status must be one of {MATCH_STATUSES}')
  updated = conn.execute(
    'UPDATE matches SET status = ? WHERE listing_id = ? AND reference_id = ?', (status, listing_id, reference_id),
  ).rowcount
  if not updated:
    raise ValueError(f'no match for listing {listing_id} and reference {reference_id}')


def format_match(row: sqlite3.Row) -> str:
  return (
    f"  {row['reference_title']}  (similarity: {row['similarity']:.4f}, crop: {row['crop']}, status: {row['status']})\n"
    f"    original: {row['reference_url']}\n"
    f"    listing:  {row['listing_url'].split('?')[0]}\n"
    f"    ids:      {row['listing_id']} {row['reference_id']}\n"
  )
