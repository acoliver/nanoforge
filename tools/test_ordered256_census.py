import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ordered256_census as census_module


class _Column:
    def __init__(self, values):
        self.values = values

    def to_pylist(self):
        return list(self.values)


class _Table:
    def __init__(self, values):
        self.values = values

    def column(self, name):
        if name != 'text':
            raise AssertionError(name)
        return _Column(self.values)


class _ParquetFile:
    sources = {}

    def __init__(self, path):
        self.groups = self.sources[str(path)]
        self.num_row_groups = len(self.groups)
        self.metadata = types.SimpleNamespace(
            num_rows=sum(map(len, self.groups)),
            row_group=lambda group: types.SimpleNamespace(num_rows=len(self.groups[group])))

    def read_row_group(self, group, columns):
        if columns != ['text']:
            raise AssertionError(columns)
        return _Table(self.groups[group])


class _Tokenizer:
    def __init__(self, mapping):
        self.mapping = mapping

    @classmethod
    def from_directory(cls, directory):
        return cls(_TOKEN_IDS)

    def get_vocab_size(self):
        return census_module.VOCAB

    def get_special_tokens(self):
        return ['<special>']

    def encode_special(self, token):
        return 0

    def encode(self, texts, num_threads=1):
        if num_threads != 1:
            raise AssertionError(num_threads)
        return [self.mapping[text] for text in texts]


_TOKEN_IDS = {}


def _document(index):
    text = f'document-{index}'
    _TOKEN_IDS[text] = [index + 1] * 65
    return text


class Ordered256CensusTests(unittest.TestCase):
    def setUp(self):
        _TOKEN_IDS.clear()
        self.tempdir = tempfile.TemporaryDirectory()
        root = Path(self.tempdir.name)
        self.data_root = root / 'data'
        self.holdout = root / 'holdout'
        # Group 60 includes short, empty, and duplicate rows before enough valid
        # rows. Group 61 repeats a training prefix and has its own short row.
        train = ['short-train', ''] + [_document(i) for i in range(512)]
        _TOKEN_IDS['short-train'] = [10] * 64
        _TOKEN_IDS[''] = []
        train.insert(3, train[2])
        train.append(_document(999))
        evaluate = ['short-eval', _document(999), _document(0)] + [
            _document(i + 512) for i in range(257)]
        _TOKEN_IDS['short-eval'] = [11] * 64
        _ParquetFile.sources = {
            str(self.data_root / 'base_data_climbmix/shard_00000.parquet'): [['prior-only']],
            str(self.data_root / 'base_data_climbmix/shard_06542.parquet'): [['another-prior']],
            str(self.holdout / 'shard_00001.parquet'): [[], *([[]] * 59), train, evaluate],
        }
        _TOKEN_IDS['prior-only'] = [30000] * 65
        _TOKEN_IDS['another-prior'] = [30001] * 65
        self.expected = dict(census_module.EXPECTED)

    def tearDown(self):
        self.tempdir.cleanup()

    def _run(self, *, tokenizer=None, deadline=None):
        fake_arrow = types.ModuleType('pyarrow')
        fake_arrow.__path__ = []
        fake_parquet = types.ModuleType('pyarrow.parquet')
        fake_parquet.ParquetFile = _ParquetFile
        fake_arrow.parquet = fake_parquet
        fake_nanochat = types.ModuleType('nanochat')
        fake_nanochat.__path__ = []
        fake_tokenizer_module = types.ModuleType('nanochat.tokenizer')
        fake_tokenizer_module.RustBPETokenizer = tokenizer or _Tokenizer
        fake_nanochat.tokenizer = fake_tokenizer_module
        fingerprints = dict(self.expected)
        with mock.patch.dict(sys.modules, {
                'pyarrow': fake_arrow, 'pyarrow.parquet': fake_parquet,
                'nanochat': fake_nanochat, 'nanochat.tokenizer': fake_tokenizer_module}), \
                mock.patch.object(census_module.subprocess, 'run',
                                  return_value=types.SimpleNamespace(stdout=census_module.PIN + '\n')), \
                mock.patch.object(census_module, '_file_sha',
                                  side_effect=lambda path: fingerprints[Path(path).name]), \
                mock.patch.object(census_module, 'EXPECTED', fingerprints), \
                mock.patch.object(census_module.torch, 'load',
                                  return_value=torch.tensor([0] + [1] * (census_module.VOCAB - 1))):
            return census_module.census(self.data_root, self.holdout,
                                        float('inf') if deadline is None else deadline)

    def test_returns_deterministic_hash_only_receipt_and_cpu_tensor_contract(self):
        first = self._run()
        second = self._run()
        receipt, train, evaluate, token_bytes = first
        self.assertEqual(receipt, second[0])
        self.assertEqual((train.shape, evaluate.shape, token_bytes.shape),
                         (torch.Size([512, 65]), torch.Size([256, 65]), torch.Size([32768])))
        self.assertTrue(all(t.device.type == 'cpu' and t.dtype == torch.long
                            for t in (train, evaluate, token_bytes)))
        self.assertEqual(receipt['selectors']['train']['row_group'], 60)
        self.assertEqual(receipt['selectors']['eval']['row_group'], 61)
        self.assertEqual(receipt['ordered_selection']['train'][0]['row_index'], 2)
        self.assertEqual(receipt['ordered_selection']['eval'][0]['row_index'], 3)
        self.assertEqual(receipt['selected_identities']['train'], receipt['ordered_selection']['train'])
        self.assertEqual(receipt['selected_identities']['eval'], receipt['ordered_selection']['eval'])
        self.assertEqual(receipt['ordered_identities']['train'][1]['reasons'],
                         ['shorter_than_token_width'])
        serialized = str(receipt)
        self.assertNotIn('document-', serialized)
        self.assertNotIn('short-train', serialized)
        self.assertNotIn('short-eval', serialized)
        self.assertEqual(receipt['exclusion_census_complete'], True)
        self.assertEqual(receipt['ordered_identities']['train'][0]['reasons'],
                         ['shorter_than_token_width'])
        self.assertIn('duplicate_candidate_text',
                      receipt['ordered_identities']['train'][3]['reasons'])
        self.assertIn('earlier_split_text_overlap',
                      receipt['ordered_identities']['eval'][1]['reasons'])

    def test_every_row_group_other_than_candidates_is_censused(self):
        receipt, *_ = self._run()
        coverage = receipt['exclusion_census']['shard_00001_other_groups']
        self.assertEqual(coverage['row_groups'], 62)
        self.assertEqual(coverage['row_groups_censused'], 60)
        self.assertEqual(set(receipt['exclusion_census']), {
            'shard_00000.parquet', 'shard_06542.parquet', 'shard_00001_other_groups'})

    def test_tokenizer_batch_row_count_must_match_parquet_rows(self):
        class ShortBatch(_Tokenizer):
            def encode(self, texts, num_threads=1):
                return super().encode(texts[:-1], num_threads)

        with self.assertRaisesRegex(RuntimeError, 'batch row count'):
            self._run(tokenizer=ShortBatch)

    def test_candidate_token_bounds_are_checked_even_after_target_is_met(self):
        # There are extra candidate rows after the target; their IDs still must
        # be validated, rather than being skipped after selecting the prefix.
        bad = 'late-out-of-range'
        _TOKEN_IDS[bad] = [census_module.VOCAB] * 65
        _ParquetFile.sources[str(self.holdout / 'shard_00001.parquet')][60].append(bad)
        with self.assertRaisesRegex(ValueError, 'token ID out of bounds'):
            self._run()

    def test_exclusion_token_bounds_are_checked(self):
        _TOKEN_IDS['prior-only'] = [-1] * 65
        with self.assertRaisesRegex(ValueError, 'token ID out of bounds'):
            self._run()

    def test_non_integer_token_id_is_rejected(self):
        _TOKEN_IDS['prior-only'] = [1.5] * 65
        with self.assertRaisesRegex(ValueError, 'non-integer'):
            self._run()

    def test_short_read_of_overlapping_other_group_fails_before_candidates(self):
        _ParquetFile.sources[str(self.holdout / 'shard_00001.parquet')][0] = ['document-0']
        original = census_module._read_group
        candidate_groups = _ParquetFile.sources[str(self.holdout / 'shard_00001.parquet')]
        reads = []

        def short_read(parquet, group):
            reads.append(group)
            rows = original(parquet, group)
            if parquet.groups is candidate_groups and group == 0:
                return []
            return rows

        with mock.patch.object(census_module, '_read_group', side_effect=short_read):
            with self.assertRaisesRegex(RuntimeError, 'row group 0 row count'):
                self._run()
        self.assertNotIn(60, reads)
        self.assertNotIn(61, reads)

    def test_late_candidate_short_read_fails_against_group_metadata(self):
        original = census_module._read_group

        def short_read(parquet, group):
            rows = original(parquet, group)
            if group == census_module.TRAIN_GROUP:
                return rows[:-1]
            return rows

        with mock.patch.object(census_module, '_read_group', side_effect=short_read):
            with self.assertRaisesRegex(RuntimeError, 'row group 60 row count'):
                self._run()

    def test_host_process_memory_cap_is_checked_during_census(self):
        usage = types.SimpleNamespace(ru_maxrss=census_module.MAX_HOST_BYTES + 1)
        with mock.patch.object(census_module.resource, 'getrusage', return_value=usage):
            with self.assertRaisesRegex(RuntimeError, '64-GiB host process memory limit'):
                self._run()

    def test_expired_monotonic_deadline_fails_closed(self):
        with mock.patch.object(census_module.time, 'monotonic', return_value=10.0):
            with self.assertRaisesRegex(TimeoutError, 'deadline'):
                self._run(deadline=9.0)


if __name__ == '__main__':
    unittest.main()
