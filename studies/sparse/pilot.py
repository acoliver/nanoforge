"""Paired diagnostic of the May 19 fork. Run from this directory with Python 3.12."""
import os
os.environ.update(TORCH_COMPILE_DISABLE="1", NANOCHAT_DTYPE="float32", OMP_NUM_THREADS="1")
import math, collections, json, hashlib, sys
from pathlib import Path
import torch
from torch.nn import functional as F
from nanochat.gpt import GPT, GPTConfig
from nanochat.dynamic_vocab import DynamicVocabRuntime
torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)
V, W, N, STEPS = 1024, 64, 64, 160
A = torch.arange(V)
def corpus(path):
    raw = Path(path).read_bytes()
    assert hashlib.sha256(raw).hexdigest() == '86c4e6aa9db7c042ec79f339dcb96d42b0075e16b8fc2e86bf0ca57e2dc565ed'
    cut = len(raw)*9//10
    s = raw[:cut]
    vocab = [bytes([x]) for x in sorted(set(s))]
    counts = collections.Counter(s[i:i+2] for i in range(len(s)-1))
    vocab += [p for p,_ in counts.most_common(V-len(vocab))]
    assert len(vocab)==V
    ids={p:i for i,p in enumerate(vocab)}
    def enc(b):
        i=0; a=[]
        while i<len(b):
            p=b[i:i+2]
            if p not in ids: p=p[:1]
            a.append(ids[p]); i+=len(p)
        assert b''.join(vocab[t] for t in a)==b
        return torch.tensor(a)
    tr,va=enc(s),enc(raw[cut:])
    size=((len(va)-1)//N)*N
    return tr,va[:size+1],torch.tensor([len(t) for t in vocab])
def make_model(seed):
    torch.manual_seed(seed)
    net=GPT(GPTConfig(sequence_len=N,vocab_size=V,n_layer=2,n_head=2,n_kv_head=2,n_embd=W,window_pattern='L'))
    net.init_weights()
    return net
def meta(x,y,union,i,last,cap):
    active=torch.unique(torch.cat((x,y)))
    slots=torch.arange(len(active))
    empty=slots[:0]
    return dict(active_ids_cpu=active,active_slot_ids_cpu=slots,grad_accum_ids_cpu=union,
        inputs_union_cpu_local=torch.searchsorted(union,x.contiguous()),
        targets_union_cpu_local=torch.searchsorted(union,y.contiguous()),
        grad_accum_steps=2,grad_accum_micro_step=i,is_grad_accum_boundary=i==1,
        active_mask_cpu=torch.arange(cap)<len(active),
        slot_to_global_cpu=F.pad(active,(0,cap-len(active)),value=-1),
        stage_ids_cpu=active,stage_slot_ids_cpu=slots,
        writeback_ids_cpu=empty,writeback_slot_ids_cpu=empty,is_last_step=last)
@torch.no_grad()
def eval_bpb(model,va,lengths):
    model.eval()
    xx,yy=va[:-1].view(-1,N),va[1:].view(-1,N)
    nats=sum(model(x,y,loss_reduction='sum').item() for x,y in zip(xx.split(16),yy.split(16)))
    model.train()
    return nats/math.log(2)/lengths[yy].sum().item()
def math_check(logits,y,union):
    z=logits.detach().clone().reshape(-1,V).requires_grad_(True)
    t=y.flatten()
    base=F.cross_entropy(z,t,reduction='none')
    sel=F.cross_entropy(z[:,union],torch.searchsorted(union,t),reduction='none')
    gd=torch.autograd.grad(base.sum(),z)[0]
    gs=torch.autograd.grad(sel.sum(),z)[0]
    mass=z.detach().softmax(dim=-1)[:,union].sum(-1)
    err1=float((base.detach()-sel.detach()+mass.log()).abs().max())
    err2=float(((gd-gs).abs().sum(-1)-2*(1-mass)).abs().max())
    assert max(err1,err2)<1e-4
    return dict(gap_error=err1,gradient_error=err2,omitted_mass=float(1-mass.mean()))
def trial(seed,arm,tr,va,lengths,steps,batch_size=8):
    model=make_model(seed)
    gen=torch.Generator().manual_seed(seed+777)
    offsets=torch.randint(len(tr)-N,(steps,batch_size,1),generator=gen)
    batches=tr[offsets+torch.arange(N+1)]
    unions=[torch.unique(b) for b in batches]
    cap=max(map(len,unions))
    sparse=arm=='runtime'
    factor=(W/768)**(-0.5)
    opt=model.setup_optimizer(embedding_lr=.02/factor,unembedding_lr=.006/factor,scalar_lr=.02,
                             matrix_lr=.008,include_vocab_tables=not sparse,weight_decay=0.)
    if sparse:
        runtime=DynamicVocabRuntime(model,'cpu',.02,.006,fixed_u_max=cap,grad_accum_u_max=cap,
                                    lm_head_u_max=cap,capacity_round_multiple=1)
    row=dict(seed=seed,arm=arm,capacity=cap,mean_support=sum(map(len,unions))/steps)
    for j,(batch,u) in enumerate(zip(batches,unions)):
        opt.zero_grad(set_to_none=True)
        if sparse:
            for p in runtime.fixed_params.values(): p.grad=None
        for i,b in enumerate(batch.chunk(2)):
            x,y=b[:,:-1].contiguous(),b[:,1:].contiguous()
            if sparse:
                ctx=runtime.prepare_step(meta(x,y,u,i,j==steps-1,cap))
                z=model(ctx.union_inputs,active_vocab=ctx.active_vocab)
                if j==0:
                    with torch.no_grad():
                        dense=model(x)
                        delta=(z[:,:,:len(u)]-dense[:,:,u]).abs().max().item()
                        row['lookup_error']=max(delta,row.get('lookup_error',0))
                        assert delta<1e-4 and (z[:,:,len(u):]<-1e6).all()
                t=ctx.union_targets
            else:
                z=model(x)
                t=y
                if arm=='dense' and i==0 and j in (0,steps-1):
                    row[f'check_{j}']=math_check(z,y,u)
                    row[f'control_{j}']=math_check(z,y,A)
                if arm=='mask':
                    z=z[:,:,u]
                    t=torch.searchsorted(u,y)
            loss=F.cross_entropy(z.flatten(0,1),t.flatten())
            if j==0: row['initial_loss']=row.get('initial_loss',0)+loss.item()/2
            (loss/2).backward()
            if sparse: runtime.accumulate_gradients(ctx)
        opt.step()
        if sparse: runtime.apply_accumulated_gradients()
    if sparse: runtime.flush_active_to_cpu()
    row['bpb']=eval_bpb(model,va,lengths)
    assert math.isfinite(row['bpb'])
    return row
if __name__=='__main__':
    data=corpus(sys.argv[1])
    smoke='--smoke' in sys.argv
    with open('smoke.jsonl' if smoke else 'pilot.jsonl','w') as out:
        for seed in range(1701,1702 if smoke else 1707):
            runs=[trial(seed,arm,*data,3 if smoke else STEPS) for arm in ('dense','mask','runtime')]
            assert abs(runs[1]['initial_loss']-runs[2]['initial_loss'])<1e-4
            for r in runs:
                print(json.dumps(r),file=out,flush=True)
                print(seed,r['arm'],r['bpb'],flush=True)
