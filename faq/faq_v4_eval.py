#!/usr/bin/env python3
"""P1 FAQ/gazetteer lookup v3 (0 GPU): bswiki titles + cleaned leads from kn18k cards.
Match: najduzi/desni (rightmost) token-bounded naslov u pitanju; odgovor = cleaned lead.
"""
import json, gzip, re, time, unicodedata

EVAL = '/root/work/bschat/data/eval_heldout.jsonl'
WIKI = '/root/work/bschat/data/bswiki.jsonl.gz'
KN18 = '/root/work/rag_massive/sft_2p4b_kn18k.jsonl'
OUT = '/root/work/stage_c/agents/faq_proto/faq_lookup_v4.json'

_src = open('/root/work/bschat/eval_heldout.py').read().split('\nitems = ')[0]
_src = '\n'.join(l for l in _src.split('\n') if not (l.startswith('import torch') or l.startswith('from torch') or l.startswith('from transformers')))
_ns = {}; exec(_src, _ns); check = _ns['check']

def n(s):
    s = unicodedata.normalize('NFKD', s)
    s = ''.join(c for c in s if not unicodedata.combining(c)).lower()
    s = s.replace('_', ' ').replace('–', '-').replace('—', '-')
    return re.sub(r'\s+', ' ', s).strip()

t0 = time.time()
pages = {}
with gzip.open(WIKI, 'rt', encoding='utf-8') as f:
    for line in f:
        try: d = json.loads(line)
        except: continue
        pages[d['title']] = d
# clean leads from kn18k bs_wiki_knowledge
clean_leads = {}
pat = re.compile(r'temi\s+[„"](.*?)[“"]\s+na bosanskoj Wikipediji')
for line in open(KN18):
    try: r = json.loads(line)
    except: continue
    if r.get('src_mix') != 'bs_wiki_knowledge':
        continue
    msgs = r.get('messages') or []
    if len(msgs) != 2:
        continue
    m = pat.search(msgs[0]['content'])
    if not m:
        continue
    ent = m.group(1).strip()
    lead = msgs[1]['content'].split('\n')[0].strip()
    clean_leads[n(ent)] = (ent, lead)
print('pages', len(pages), 'clean_leads', len(clean_leads), f'{time.time()-t0:.1f}s', flush=True)

title_map = {}
for t in pages:
    k = n(t)
    if k and (k not in title_map or len(t) < len(title_map[k])):
        title_map[k] = t
keys_set = set(title_map.keys())
maxlen = max(len(k.split()) for k in keys_set)

def match(q):
    words = n(q).split()
    nw = len(words)
    best = None  # (end_idx, length, key)
    for L in range(min(maxlen, nw), 0, -1):
        for i in range(0, nw - L + 1):
            cand = ' '.join(words[i:i+L]).strip('.,!?;:„“"\'()')
            if cand in keys_set and len(cand) >= 2:
                end = i + L
                if best is None or end > best[0] or (end == best[0] and L > best[1]):
                    best = (end, L, cand)
    return best[2] if best else None

def answer_for(key):
    title = title_map[key]
    ps = [x.strip() for x in (pages[title].get('text') or []) if x and x.strip()]
    para0 = ps[0] if ps else ''
    # ako prvi pasus pocinje wiki image markupom ('mini|'/'thumb|'), probaj clean lead iz kartice
    if re.search(r'(?:^|\s)(?:mini|thumb|frameless)\|', para0[:80]) and key in clean_leads:
        return clean_leads[key][1]
    if para0:
        return para0
    return clean_leads[key][1] if key in clean_leads else ''

rows = [json.loads(l) for l in open(EVAL)]
facts = [r for r in rows if r.get('kind') == 'FACT']
ok = 0; details = []
for it in facts:
    key = match(it['q'])
    ans = answer_for(key) if key else ''
    good = bool(ans) and check(it, ans)
    ok += int(good)
    details.append({'q': it['q'], 'key': key, 'ok': good, 'ans_preview': ans[:140]})
print(f'v4 lookup: {ok}/{len(facts)} = {100*ok/len(facts):.1f}% ({time.time()-t0:.1f}s)')
print('fails:', [(d['q'], d['key']) for d in details if not d['ok']])
json.dump({'n': len(facts), 'ok': ok, 'pct': round(100*ok/len(facts), 1), 'pages': len(pages),
           'clean_leads': len(clean_leads), 'fails': [d for d in details if not d['ok']],
           'details': details}, open(OUT, 'w'), ensure_ascii=False, indent=1)
