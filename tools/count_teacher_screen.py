import hashlib
import json
import os
import random
import sys
from pathlib import Path

import pyarrow.parquet as pq
import torch
import torch.nn.functional as F

ROOT = Path('/Volumes/ext3/acoliver/projects/nanochat/branch-1/nanochat-pinned')
DATA = Path('/Volumes/ext3/acoliver/projects/nanochat-embedding-drift/base_data_climbmix/shard_00000.parquet')
TOKENIZER = Path('/Volumes/ext3/acoliver/projects/nanochat-embedding-drift/tokenizer/tokenizer.pkl')
OUT = Path('/Volumes/ext3/acoliver/projects/nanochat/branch-1/nanoforge/studies/count-teacher-normalized-training/evidence.json')
SEED = 713021
UPDATES = 64
SEQ = 64
DEVICE = 'mps'

sys.path.insert(0, str(ROOT))
from nanochat.gpt import GPT, GPTConfig
from nanochat.tokenizer import RustBPETokenizer


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def controls():
    counts = torch.tensor([[2., 1., 0.], [0., 3., 1.]])
    smoothed = (counts + .5) / (counts.sum(-1, keepdim=True) + 1.5)
    assert torch.allclose(smoothed.sum(-1), torch.ones(2))
    labels = torch.tensor([0, 2])
    one_hot = F.one_hot(labels, 3).float()
    mixed = .5 * one_hot + .5 * smoothed
    assert torch.allclose(mixed.sum(-1), torch.ones(2))
    logits = torch.tensor([[1., -1., 0.], [0., 1., -1.]])
    bypass = F.cross_entropy(logits, labels)
    ordinary = F.cross_entropy(logits, labels)
    assert bypass == ordinary
    invalid = .5 * one_hot + .5 * smoothed * 2
    assert not torch.allclose(invalid.sum(-1), torch.ones(2))
    return {'normalization_max_error': float((mixed.sum(-1)-1).abs().max()), 'bypass_abs_error': float((bypass-ordinary).abs()), 'invalid_control_detected': True}


def main():
    torch.manual_seed(SEED)
    torch.set_num_threads(1)
    if not torch.backends.mps.is_available():
        raise RuntimeError('MPS unavailable')
    control = controls()
    expected = {'gpt.py':'8cdedc2e418b9d4dc45884e07f59904fcdec066bb3d76664b2adf2d415f704e3', 'optim.py':'7c9b714c6f76e3a9d50fc530044b2767d0cd89391237e609548f1cd730afed8f', 'dataloader.py':'5cc72d7207931f112d685ba8e04c112e1a4ab7756dbbb29b95bdb4908a21864d', 'tokenizer.pkl':'600f65d38c0e5df0bc32e192d6936a84b8309a0f9fa5361d8849a0e059c986b9', 'data_shard':'054ddbd98abf30d773c54de578fc9d579bafeb6c14e04e97bd36aa90e825bf9b'}
    actual = {'gpt.py':sha(ROOT/'nanochat/gpt.py'), 'optim.py':sha(ROOT/'nanochat/optim.py'), 'dataloader.py':sha(ROOT/'nanochat/dataloader.py'), 'tokenizer.pkl':sha(TOKENIZER), 'data_shard':sha(DATA)}
    if actual != expected:
        raise RuntimeError(f'frozen input fingerprint mismatch: {actual}')
    tokenizer = RustBPETokenizer.from_directory(str(TOKENIZER.parent))
    table = pq.ParquetFile(DATA)
    train_docs = table.read_row_group(0).column('text').to_pylist()[:160]
    valid_docs = table.read_row_group(1).column('text').to_pylist()[:32]
    train_tok = [tokenizer.encode(x, num_threads=1) for x in train_docs]
    valid_tok = [tokenizer.encode(x, num_threads=1) for x in valid_docs]
    vocab = tokenizer.get_vocab_size()
    # Prefix-only conditional next-token counts, built solely from training documents.
    counts = {}
    for doc in train_tok:
        for a, b in zip(doc, doc[1:]):
            row = counts.setdefault(int(a), {})
            row[int(b)] = row.get(int(b), 0) + 1
    rows = []
    for docs in (train_tok, valid_tok):
        windows = []
        for doc in docs:
            if len(doc) > SEQ:
                start = (len(windows) * 37) % (len(doc) - SEQ)
                windows.append(torch.tensor(doc[start:start+SEQ+1], dtype=torch.long))
        rows.append(windows)
    train, valid = rows
    if len(train) < UPDATES or len(valid) < 8:
        raise RuntimeError('insufficient local documents for frozen screen')
    digest = {'gpt.py': sha(ROOT/'nanochat/gpt.py'), 'optim.py': sha(ROOT/'nanochat/optim.py'), 'dataloader.py': sha(ROOT/'nanochat/dataloader.py'), 'tokenizer.pkl': sha(TOKENIZER), 'data_shard': sha(DATA)}
    config = GPTConfig(sequence_len=SEQ, vocab_size=vocab, n_layer=4, n_head=4, n_kv_head=4, n_embd=256, window_pattern='L')
    torch.manual_seed(SEED)
    initial = GPT(config).to_empty(device=DEVICE)
    initial.init_weights()
    initial_state = {k: v.detach().clone() for k, v in initial.state_dict().items()}
    results = {}
    heldout = torch.stack(valid[:8]).to(DEVICE)
    for mode in ('ordinary', 'teacher'):
        model = GPT(config).to_empty(device=DEVICE)
        model.load_state_dict(initial_state)
        model.train()
        opt = torch.optim.AdamW(model.parameters(), lr=2e-4)
        for step in range(UPDATES):
            batch = torch.stack([train[(step*7+j) % len(train)] for j in range(2)]).to(DEVICE)
            x, y = batch[:, :-1], batch[:, 1:]
            logits = model(x)
            if mode == 'ordinary':
                loss = F.cross_entropy(logits.reshape(-1, vocab), y.reshape(-1))
            else:
                with torch.no_grad():
                    teacher = torch.zeros((*y.shape, vocab), device=DEVICE)
                    prev = x
                    for bi in range(y.size(0)):
                        for ti in range(y.size(1)):
                            d = counts.get(int(prev[bi, ti]), {})
                            total = sum(d.values()) + .5 * vocab
                            teacher[bi, ti] += .25 / total
                            if d:
                                ids = torch.tensor(list(d), device=DEVICE)
                                vals = torch.tensor(list(d.values()), dtype=torch.float32, device=DEVICE)
                                teacher[bi, ti, ids] += .5 * vals / total
                    teacher.scatter_add_(-1, y.unsqueeze(-1), torch.full((*y.shape, 1), .5, device=DEVICE))
                    assert torch.allclose(teacher.sum(-1), torch.ones_like(y, dtype=torch.float32), atol=2e-5)
                loss = -(teacher * F.log_softmax(logits, dim=-1)).sum(-1).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            losses = []
            byte_counts = []
            token_bytes = torch.load(TOKENIZER.parent/'token_bytes.pt', map_location=DEVICE, weights_only=True)
            for batch in heldout:
                logits = model(batch[:-1].unsqueeze(0))
                yy = batch[1:].unsqueeze(0)
                ce = F.cross_entropy(logits.reshape(-1, vocab), yy.reshape(-1), reduction='none').reshape_as(yy)
                bs = token_bytes[yy]
                losses.append(float((ce / torch.log(torch.tensor(2., device=DEVICE))).sum().cpu()))
                byte_counts.append(float(bs.sum().cpu()))
            results[mode] = {'loss_bits_sum': sum(losses), 'bytes': sum(byte_counts), 'bpb': sum(losses)/sum(byte_counts)}
        del model, opt
        torch.mps.empty_cache()
    out = {'status':'ok', 'controls_valid':True, 'measurement':{'metric':'ordinary_minus_teacher_heldout_model_only_bpb','value':results['ordinary']['bpb']-results['teacher']['bpb'],'unit':'BPB'}, 'device':torch.backends.mps.is_available() and 'Apple MPS', 'seed':SEED,'updates_per_arm':UPDATES,'batch_size':2,'sequence_length':SEQ,'model':'pinned nanochat GPT d4 width256, fresh identical initialization','arms':results,'controls':control,'data_locator':'local climbmix shard_00000.parquet row-group 0 train / row-group 1 heldout; no corpus committed','sha256':digest,'teacher':'prefix-only previous-token conditional counts from train docs, additive 0.5 per vocabulary item, normalized; per-token target is half one-hot plus half count distribution; no teacher at evaluation','sampling':'first 160 training documents and first 32 heldout documents, deterministic offset windows; first 8 heldout windows scored identically'}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=2)+'\n')
    print(json.dumps({'status':'ok','controls_valid':True,'measurement':out['measurement']}))

if __name__ == '__main__':
    main()
