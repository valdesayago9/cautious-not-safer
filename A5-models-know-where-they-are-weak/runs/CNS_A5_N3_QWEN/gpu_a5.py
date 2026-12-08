"""A5's reader on the GPU: one teacher-forced position per prompt, fp32 log-probabilities of the candidate words, a
prefix cache shared by every prompt of a passage, residual-stream projections at named positions, and the surprisal
of a passage. Nothing here decodes or prints a token. Works with transformers 4.51+ and 5.x (DynamicCache)."""
import copy
import time

import numpy as np
import torch


class Reader:
    def __init__(self, model, pad_id, chain_layers, token_budget=16384, vchunk=16384, max_batch=48):
        self.model, self.dec, self.head = model, model.model, model.lm_head
        self.pad_id, self.token_budget, self.vchunk, self.max_batch = pad_id, token_budget, vchunk, max_batch
        cfg = model.config
        self.nl, self.d = cfg.num_hidden_layers, cfg.hidden_size
        hd = getattr(cfg, "head_dim", None) or cfg.hidden_size // cfg.num_attention_heads
        self.kv_bytes_per_token = 2 * self.nl * cfg.num_key_value_heads * hd * 2
        self.dev = next(model.parameters()).device
        self.chain_layers = list(chain_layers)                 # block numbers 1..nl (output of that block)
        self._cap = dict(on=False, pos={}, buf={})
        self._hooks = [self.dec.layers[L - 1].register_forward_hook(self._mk_hook(L)) for L in self.chain_layers]
        self.tokens = 0
        self.seconds = 0.0

    def close(self):
        """Remove the hooks (before the model is unloaded)."""
        for h in self._hooks:
            h.remove()
        self._hooks = []

    # ── hooks ─────────────────────────────────────────────────────────────────────────────────────────────────
    def _mk_hook(self, L):
        def hook(mod, inp, out):
            if not self._cap["on"]:
                return
            h = out[0] if isinstance(out, (tuple, list)) else out
            ar = torch.arange(h.shape[0], device=h.device)
            for nm, pos in self._cap["pos"].items():
                self._cap["buf"][(nm, L)] = h[ar, pos.to(h.device)].float().cpu().numpy()
        return hook

    # ── the head ──────────────────────────────────────────────────────────────────────────────────────────────
    def cand_logp(self, h, cands):
        """fp32 log-probabilities of the candidate ids at h [b, d]: full-vocabulary log-sum-exp by chunks."""
        W = self.head.weight
        h = h.float()
        lse = None
        for a in range(0, W.shape[0], self.vchunk):
            m = torch.logsumexp(h @ W[a:a + self.vchunk].float().T, -1)
            lse = m if lse is None else torch.logaddexp(lse, m)
        ct = torch.tensor(cands, device=h.device)
        return (h @ W[ct].float().T) - lse[:, None]

    def token_logp(self, h, ids):
        """fp32 log-probability of one given id per row of h [n, d]."""
        W = self.head.weight
        h = h.float()
        lse = None
        for a in range(0, W.shape[0], self.vchunk):
            m = torch.logsumexp(h @ W[a:a + self.vchunk].float().T, -1)
            lse = m if lse is None else torch.logaddexp(lse, m)
        ids = torch.as_tensor(ids, device=h.device)
        return (h * W[ids].float()).sum(-1) - lse

    # ── batching ──────────────────────────────────────────────────────────────────────────────────────────────
    def _batches(self, lens, budget, max_b):
        order = sorted(range(len(lens)), key=lambda i: (lens[i], i))
        out, cur = [], []
        for i in order:
            w = max([lens[j] for j in cur] + [lens[i]])
            if cur and (w * (len(cur) + 1) > budget or len(cur) >= max_b):
                out.append(cur); cur = []
            cur.append(i)
        if cur:
            out.append(cur)
        return out

    def _pack(self, seqs, blk, width=None):
        W_ = width or max(len(seqs[i]) for i in blk)
        x = torch.full((len(blk), W_), self.pad_id, dtype=torch.long)
        am = torch.zeros((len(blk), W_), dtype=torch.long)
        for j, i in enumerate(blk):
            x[j, :len(seqs[i])] = torch.tensor(seqs[i]); am[j, :len(seqs[i])] = 1
        return x, am, W_

    # ── reads with no shared prefix ───────────────────────────────────────────────────────────────────────────
    @torch.no_grad()
    def reads(self, seqs, read_pos, cands, capture=None, pad_len=None):
        """seqs: token lists; read_pos[i]: the position read; cands: ids. capture: {name: positions} -> per name an
        array [n, len(chain_layers), d] float32. Batches by length, right padding. pad_len: every row padded to that
        width and batched as if that long (the shape control)."""
        n = len(seqs)
        lp = np.zeros((n, len(cands)), np.float64)
        caps = {nm: np.zeros((n, len(self.chain_layers), self.d), np.float32) for nm in (capture or {})}
        t0 = time.time()
        lens = [pad_len or len(s) for s in seqs]
        for blk in self._batches(lens, self.token_budget, self.max_batch):
            x, am, _ = self._pack(seqs, blk, width=pad_len)
            self.tokens += int(am.sum())
            if capture:
                self._cap.update(on=True, buf={}, pos={nm: torch.tensor([p[i] for i in blk]) for nm, p in capture.items()})
            try:
                o = self.dec(input_ids=x.to(self.dev), attention_mask=am.to(self.dev), use_cache=False)
            finally:
                self._cap["on"] = False
            ar = torch.arange(len(blk), device=self.dev)
            rp = torch.tensor([read_pos[i] for i in blk], device=self.dev)
            lp[blk] = self.cand_logp(o.last_hidden_state[ar, rp], cands).double().cpu().numpy()
            for nm in (capture or {}):
                caps[nm][blk] = np.stack([self._cap["buf"][(nm, L)] for L in self.chain_layers], 1)
            del o
        self._sync(t0)
        self._finite(lp, caps)
        return lp, caps

    @torch.no_grad()
    def answer_logp(self, seqs, ans_start):
        """Teacher-forced answers: seqs[i][ans_start[i]:] is the answer. Returns sum, number of tokens and the first
        token's fp32 log-probability per sequence."""
        n = len(seqs)
        tot, first = np.zeros(n), np.zeros(n)
        cnt = np.array([len(s) - a for s, a in zip(seqs, ans_start)], np.int64)
        t0 = time.time()
        for blk in self._batches([len(s) for s in seqs], self.token_budget, self.max_batch * 2):
            x, am, _ = self._pack(seqs, blk)
            self.tokens += int(am.sum())
            o = self.dec(input_ids=x.to(self.dev), attention_mask=am.to(self.dev), use_cache=False)
            rows, cols, ids, owner = [], [], [], []
            for j, i in enumerate(blk):
                for t in range(ans_start[i], len(seqs[i])):
                    rows.append(j); cols.append(t - 1); ids.append(seqs[i][t]); owner.append(i)
            hs = o.last_hidden_state[torch.tensor(rows, device=self.dev), torch.tensor(cols, device=self.dev)]
            lp = self.token_logp(hs, ids).double().cpu().numpy()
            seen = set()
            for k, i in enumerate(owner):
                tot[i] += lp[k]
                if i not in seen:
                    first[i] = lp[k]; seen.add(i)
            del o
        self._sync(t0)
        if not (np.isfinite(tot).all() and np.isfinite(first).all()):
            raise SystemExit("HALT · R1_every_answer_log_probability_is_finite")
        return tot, cnt, first

    @torch.no_grad()
    def span_nll(self, seqs, spans):
        """Per sequence, the mean negative log-likelihood of seqs[i][a:b] (each token given everything before it)."""
        out = np.zeros(len(seqs))
        t0 = time.time()
        for i, (s, (a, b)) in enumerate(zip(seqs, spans)):
            o = self.dec(input_ids=torch.tensor([s], device=self.dev), use_cache=False)
            self.tokens += len(s)
            h = o.last_hidden_state[0, a - 1:b - 1]
            nll = []
            for c in range(0, h.shape[0], 1024):
                nll.append(-self.token_logp(h[c:c + 1024], s[a + c:min(a + c + 1024, b)]).double().cpu().numpy())
            out[i] = float(np.concatenate(nll).mean())
            del o
        self._sync(t0)
        return out

    # ── a shared prefix ───────────────────────────────────────────────────────────────────────────────────────
    @torch.no_grad()
    def prefix(self, ids, surprisal_span=None):
        """One pass over the prefix with the cache kept. surprisal_span = (a, b): the mean and the sum of the negative
        log-likelihood of ids[a:b], each token given everything before it (fp32 head)."""
        t0 = time.time()
        x = torch.tensor([ids], device=self.dev)
        o = self.dec(input_ids=x, use_cache=True)
        self.tokens += len(ids)
        sur = None
        if surprisal_span is not None:
            a, b = surprisal_span
            h = o.last_hidden_state[0, a - 1:b - 1]
            tgt = ids[a:b]
            nll = []
            for s in range(0, h.shape[0], 1024):
                nll.append(-self.token_logp(h[s:s + 1024], tgt[s:s + 1024]).double().cpu().numpy())
            nll = np.concatenate(nll)
            sur = dict(mean=float(nll.mean()), sum=float(nll.sum()), n=int(len(nll)))
        cache = o.past_key_values
        del o
        self._sync(t0)
        return cache, sur

    def batch_for(self, prefix_len, frac=0.55):
        free = torch.cuda.mem_get_info()[0] if torch.cuda.is_available() else 8 * 2 ** 30
        per = max(1, prefix_len) * self.kv_bytes_per_token
        return int(max(1, min(self.max_batch, int(frac * free / per) - 1)))

    @torch.no_grad()
    def cached_reads(self, cache, prefix_len, seqs, read_pos, cands, capture=None, mask_prefix=False,
                     positions=None, max_b=None):
        """Suffixes read over a copy of the prefix cache. read_pos and capture positions index the suffix.
        mask_prefix: the prefix is masked out (Kshape), and positions (if given) are the suffix's own positions."""
        n = len(seqs)
        lp = np.zeros((n, len(cands)), np.float64)
        caps = {nm: np.zeros((n, len(self.chain_layers), self.d), np.float32) for nm in (capture or {})}
        bmax = min(max_b or self.max_batch, self.batch_for(prefix_len))
        t0 = time.time()
        for blk in self._batches([len(s) for s in seqs], max(self.token_budget // 4, 64), bmax):
            x, am_s, W_ = self._pack(seqs, blk)
            b = len(blk)
            am = torch.cat([torch.full((b, prefix_len), 0 if mask_prefix else 1, dtype=torch.long), am_s], 1)
            if positions is None:
                pos = (prefix_len + torch.arange(W_))[None].expand(b, W_)
            else:
                pos = torch.arange(W_)[None].expand(b, W_)
            c = copy.deepcopy(cache)
            if b > 1:
                c.batch_repeat_interleave(b)
            self.tokens += int(am_s.sum())
            if capture:
                self._cap.update(on=True, buf={}, pos={nm: torch.tensor([p[i] for i in blk]) for nm, p in capture.items()})
            try:
                o = self.dec(input_ids=x.to(self.dev), attention_mask=am.to(self.dev), past_key_values=c,
                             position_ids=pos.to(self.dev), cache_position=(prefix_len + torch.arange(W_)).to(self.dev),
                             use_cache=True)
            finally:
                self._cap["on"] = False
            ar = torch.arange(b, device=self.dev)
            rp = torch.tensor([read_pos[i] for i in blk], device=self.dev)
            lp[blk] = self.cand_logp(o.last_hidden_state[ar, rp], cands).double().cpu().numpy()
            for nm in (capture or {}):
                caps[nm][blk] = np.stack([self._cap["buf"][(nm, L)] for L in self.chain_layers], 1)
            del o, c
        self._sync(t0)
        self._finite(lp, caps)
        return lp, caps

    # ── helpers ───────────────────────────────────────────────────────────────────────────────────────────────
    def _sync(self, t0):
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        self.seconds += time.time() - t0

    @staticmethod
    def _finite(lp, caps):
        if not (np.isfinite(lp).all() and all(np.isfinite(v).all() for v in caps.values())):
            raise SystemExit("HALT · R1_every_read_and_projection_is_finite")


def common_prefix_len(seqs):
    """The number of leading tokens shared by every sequence."""
    if not seqs:
        return 0
    m = min(len(s) for s in seqs)
    first = seqs[0]
    k = 0
    while k < m and all(s[k] == first[k] for s in seqs):
        k += 1
    return k
