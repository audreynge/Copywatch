import unittest
from unittest import mock
import numpy as np
from ml.preprocessing import generate_embeddings


class EmbedReferencesTest(unittest.TestCase):
  def test_reuses_saved_embeddings_and_embeds_only_new_urls(self):
    saved = {'https://shop/a.png?v=1': np.array([1.0, 0.0])}
    with mock.patch.object(generate_embeddings, 'download_image', side_effect=lambda url: url) as download, \
         mock.patch.object(generate_embeddings, 'generate_embedding', return_value=np.array([0.0, 1.0])):
      embeddings, new = generate_embeddings.embed_references(
        ['https://shop/a.png?v=1', 'https://shop/a.png?v=2'], saved)

    # v=2 is a replaced photo for the same product, so it is embedded again
    download.assert_called_once_with('https://shop/a.png?v=2')
    self.assertEqual(new, 1)
    np.testing.assert_array_equal(embeddings, [[1.0, 0.0], [0.0, 1.0]])


if __name__ == '__main__':
  unittest.main()
