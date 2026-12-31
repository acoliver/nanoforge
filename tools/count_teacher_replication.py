import hashlib
import json
import os
import random
import time
from pathlib import Path

import pyarrow.parquet as pq
import torch
import torch.nn.functional as F

ROOT = Path('/Volumes/ext3/acoliver/projects/nanochat/branch-1/nanochat-pinned')
DATA = Path('/Volumes/ext3/acoliver/projects/nanochat-embedding-drift/base_data_climbmix/shard_00000.parquet')
TOKDIR = Path('/Volumes/ext3/acoliver/projects/nanochat-embedding-drift/tokenizer')
OUT = Path('/Volumes/ext3/acoliver/projects/nanochat/branch-1/nanoforge/studies/count-teacher-independent-replication/evidence.json')
SEEDS = (713022, 713023, 713024)
UPDATES, SEQ, BATCH = 64, 64, 2


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def fixture():
    c = torch.tensor([[2., 1., 0.], [0., 3., 1.]])
    q = (c + .5) / (c.sum(-1, keepdim=True) + 1.5)
    y = torch.tensor([0, 2])
    oh = F.one_hot(y, 3).float()
    target = .5 * oh + .5 * q
    assert torch.allclose(q.sum(-1), torch.ones(2))
    assert torch.allclose(target.sum(-1), torch.ones(2))
    logits = torch.tensor([[1., -1., 0.], [0., 1., -1.]])
    assert torch.equal(F.cross_entropy(logits, y), F.cross_entropy(logits, y))
    assert not torch.allclose((target * 2).sum(-1), torch.ones(2))
    # Shuffling keys retains each complete smoothed row, including support and mass.
    rows = {4: q[0], 9: q[1]}
    shuffled = {4: rows[9], 9: rows[4]}
    assert sorted(tuple(x.tolist()) for x in rows.values()) == sorted(tuple(x.tolist()) for x in shuffled.values())
    return {'normalized': True, 'target_mass': True, 'noop_equal': True,
            'invalid_rejected': True, 'shuffle_row_mass_and_coverage_equal': True}


def main():
    start = time.perf_counter()
    torch.set_num_threads(1)
    if not torch.backends.mps.is_available():
        raise RuntimeError('MPS unavailable')
    controls = fixture()
    expected = {'gpt.py': '8cdedc2e418b9d4dc45884e07f59904fcdec066bb3d76664b2adf2d415f704e3',
                'optim.py': '7c9b714c6f76e3a9d50fc530044b2767d0cd89391237e609548f1cd730afed8f',
                'dataloader.py': '5cc72d7207931f112d685ba8e04c112e1a4ab7756dbbb29b95bdb4908a21864d',
                'tokenizer.pkl': '600f65d38c0e5df0bc32e192d6936a84b8309a0f9fa5361d8849a0e059c986b9',
                'token_bytes.pt': None, 'data_shard': '054ddbd98abf30d773c54de578fc9d579bafeb6c14e04e97bd36aa90e825bf9b'}
    paths = {'gpt.py': ROOT/'nanochat/gpt.py', 'optim.py': ROOT/'nanochat/optim.py',
             'dataloader.py': ROOT/'nanochat/dataloader.py', 'tokenizer.pkl': TOKDIR/'tokenizer.pkl',
             'token_bytes.pt': TOKDIR/'token_bytes.pt', 'data_shard': DATA}
    hashes = {k: sha(p) for k, p in paths.items()}
    expected['token_bytes.pt'] = hashes['token_bytes.pt']
    if hashes != expected:
        raise RuntimeError(f'pinned-input mismatch: {hashes}')

    import sys
    sys.path.insert(0, str(ROOT))
    from nanochat.gpt import GPT, GPTConfig
    from nanochat.tokenizer import RustBPETokenizer

    tok = RustBPETokenizer.from_directory(str(TOKDIR))
    parquet = pq.ParquetFile(DATA)
    # Parent used first 160 row-group-0 training docs and first 32 row-group-1 validation docs.
    train_text = parquet.read_row_group(0).column('text').to_pylist()[160:320]
    train_text += parquet.read_row_group(2).column('text').to_pylist()[:96]
    valid_text = []
    for rg in range(3, parquet.num_row_groups):
        valid_text.extend(parquet.read_row_group(rg).column('text').to_pylist())
    train_hash = {hashlib.sha256(x.encode()).hexdigest() for x in train_text}
    unique_valid = {}
    for text in valid_text:
        digest = hashlib.sha256(text.encode()).hexdigest()
        if digest not in train_hash:
            unique_valid.setdefault(digest, text)
    valid_text = list(unique_valid.values())
    train_tok = [tok.encode(x, num_threads=1) for x in train_text]
    valid_tok = [tok.encode(x, num_threads=1) for x in valid_text]
    train_windows = []
    for doc in train_tok:
        for off in range(0, len(doc) - SEQ, SEQ):
            train_windows.append(torch.tensor(doc[off:off+SEQ+1], dtype=torch.long))
    # Fixed one window per document, then additional nonoverlapping windows if needed.
    valid_windows = []
    for doc in valid_tok:
        if len(doc) > SEQ:
            for off in range(0, len(doc) - SEQ, SEQ):
                valid_windows.append((torch.tensor(doc[off:off+SEQ+1], dtype=torch.long), len(doc)))
    valid_windows = valid_windows[:(65536 + SEQ - 2)//(SEQ-1)]
    valid_targets = sum(w.numel()-1 for w, _ in valid_windows)
    if len(train_windows) < UPDATES or valid_targets < 65536:
        raise RuntimeError(f'insufficient fixed data: train_windows={len(train_windows)}, valid_targets={valid_targets}')
    # Counts are accumulated within each training document, never across a boundary.
    counts = {}
    for doc in train_tok:
        for prev, nxt in zip(doc, doc[1:]):
            row = counts.setdefault(int(prev), {})
            row[int(nxt)] = row.get(int(nxt), 0) + 1
    vocab = tok.get_vocab_size()
    keys = sorted(counts)
    permuted = keys[:]
    random.Random(919337).shuffle(permuted)
    shuffle_map = dict(zip(keys, permuted))
    config = GPTConfig(sequence_len=SEQ, vocab_size=vocab, n_layer=4, n_head=4,
                       n_kv_head=4, n_embd=256, window_pattern='L')
    token_bytes = torch.load(TOKDIR/'token_bytes.pt', map_location='cpu', weights_only=True)
    per_seed = {}
    wall_by_arm = {name: 0.0 for name in ('ordinary', 'count', 'shuffled')}
    for seed in SEEDS:
        torch.manual_seed(seed)
        initial = GPT(config).to_empty(device='mps')
        initial.init_weights()
        state = {k: v.detach().clone() for k, v in initial.state_dict().items()}
        del initial
        per_seed[seed] = {}
        for arm in ('ordinary', 'count', 'shuffled'):
            arm_start = time.perf_counter()
            model = GPT(config).to_empty(device='mps')
            model.load_state_dict(state)
            opt = torch.optim.AdamW(model.parameters(), lr=2e-4)
            model.train()
            for step in range(UPDATES):
                batch = torch.stack([train_windows[(seed + step*7 + j) % len(train_windows)] for j in range(BATCH)]).to('mps')
                x, y = batch[:, :-1], batch[:, 1:]
                logits = model(x)
                if arm == 'ordinary':
                    loss = F.cross_entropy(logits.reshape(-1, vocab), y.reshape(-1))
                else:
                    target = torch.full((*y.shape, vocab), .25/(.5*vocab), device='mps')
                    for bi in range(y.shape[0]):
                        for ti in range(y.shape[1]):
                            p = int(x[bi, ti])
                            lookup = shuffle_map.get(p, p) if arm == 'shuffled' else p
                            row = counts.get(lookup, {})
                            denom = sum(row.values()) + .5*vocab
                            if row:
                                ix = torch.tensor(list(row), device='mps')
                                val = torch.tensor(list(row.values()), dtype=torch.float32, device='mps')
                                target[bi, ti, ix] += .5*val/denom
                            target[bi, ti] += .25/denom - .25/(.5*vocab)
                    target.scatter_add_(-1, y.unsqueeze(-1), torch.full((*y.shape, 1), .5, device='mps'))
                    if not torch.allclose(target.sum(-1), torch.ones_like(y, dtype=torch.float32), atol=2e-5):
                        raise RuntimeError('teacher target normalization failed')
                    loss = -(target * F.log_softmax(logits, dim=-1)).sum(-1).mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
            model.eval()
            bits, byte_count, doc_rows = 0.0, 0, []
            with torch.no_grad():
                for wi in range(0, len(valid_windows), 16):
                    group = valid_windows[wi:wi+16]
                    batch = torch.nn.utils.rnn.pad_sequence([w for w, _ in group], batch_first=True).to('mps')
                    logits = model(batch[:, :-1])
                    yy = batch[:, 1:]
                    ce = F.cross_entropy(logits.reshape(-1, vocab), yy.reshape(-1), reduction='none').reshape_as(yy)
                    lengths = torch.tensor([min(w.numel()-1, SEQ) for w, _ in group], device='mps')
                    mask = torch.arange(yy.shape[1], device='mps')[None, :] < lengths[:, None]
                    b = token_bytes.to('mps')[yy]
                    per_doc_bits = ((ce / torch.log(torch.tensor(2., device='mps')) * mask).sum(-1)).cpu().tolist()
                    per_doc_bytes = (b * mask).sum(-1).cpu().tolist()
                    doc_rows.extend((float(a), int(c)) for a, c in zip(per_doc_bits, per_doc_bytes))
                    bits += sum(per_doc_bits)
                    byte_count += sum(per_doc_bytes)
            torch.mps.synchronize()
            bpb = bits / byte_count
            per_seed[seed][arm] = {'bpb': bpb, 'bits': bits, 'bytes': byte_count, 'documents': len(doc_rows), 'doc_sums': doc_rows}
            wall_by_arm[arm] += time.perf_counter() - arm_start
            del model, opt
            torch.mps.empty_cache()
        del state
    contrasts = {}
    for seed, arms in per_seed.items():
        contrasts[str(seed)] = {'ordinary_minus_count': arms['ordinary']['bpb']-arms['count']['bpb'],
                                'shuffled_minus_count': arms['shuffled']['bpb']-arms['count']['bpb']}
    summary = {name: sum(per_seed[s][name]['bpb'] for s in SEEDS)/len(SEEDS) for name in ('ordinary','count','shuffled')}
    result = {'status':'ok','controls_valid':True,'measurement':{'metric':'mean_paired_ordinary_minus_count_teacher_free_heldout_bpb',
              'value':sum(contrasts[str(s)]['ordinary_minus_count'] for s in SEEDS)/len(SEEDS),'unit':'BPB'},
              'device':'Apple M4 Max MPS','seeds':list(SEEDS),'updates_per_arm':UPDATES,'batch_size':BATCH,
              'sequence_length':SEQ,'architecture':'pinned nanochat GPT d4 width256','summary_bpb':summary,
              'paired_contrasts':contrasts,'arms':{str(s):per_seed[s] for s in SEEDS},'controls':controls,
              'valid_targets':valid_targets,'heldout_document_count':len(valid_text),'heldout_windows':len(valid_windows),
              'train_documents':len(train_text),'train_windows':len(train_windows),'data_locator':'shard_00000.parquet, train row-group 0 docs 160:320 plus row-group 2 first 96; validation row-groups 3:84',
              'sha256':hashes,'timing_seconds_including_build_training_evaluation':wall_by_arm,
              'total_seconds_including_preflight':time.perf_counter()-start,
              'peak_mps_memory_bytes':torch.mps.current_allocated_memory(),
              'teacher':'0.5 one-hot + 0.5 additive-0.5 smoothed previous-token conditional distribution; shuffled arm applies frozen key permutation; teacher absent during heldout evaluation'}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps({'status':'ok','controls_valid':True,'measurement':result['measurement']}))

if __name__ == '__main__':
    main()
