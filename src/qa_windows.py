import os,sys,json,pickle,time,math,random,warnings,bisect
warnings.filterwarnings('ignore')
import numpy as np,pandas as pd,torch,torch.nn as nn,torch.nn.functional as F
from torch.utils.data import Dataset,DataLoader
from transformers import AutoTokenizer,AutoModel

MODEL_NAME=os.environ.get('MODEL_NAME','ai-forever/ruRoberta-large')
TAG=os.environ.get('TAG','qa_roberta')
ROOT=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA=os.environ.get('DATA',os.path.join(ROOT,'data','neural_data_refined_clean_v2.pkl'))
OUT=os.environ.get('OUT',os.path.join(ROOT,'artifacts'))
WINDOW=int(os.environ.get('WINDOW','190'))
CONTENT=WINDOW-2
STRIDE=int(os.environ.get('STRIDE','128'))
MAX_SPAN=int(os.environ.get('MAX_SPAN','12'))
BATCH=int(os.environ.get('BATCH','24'))
EPOCHS=int(os.environ.get('EPOCHS','2'))
LR=float(os.environ.get('LR','1.5e-5'))
SVC_REPEAT=int(os.environ.get('SVC_REPEAT','3'))
REALTY_REPEAT=int(os.environ.get('REALTY_REPEAT','2'))
SPAN_POS_W=float(os.environ.get('SPAN_POS_W','1.5'))
HAS_W=float(os.environ.get('HAS_W','0.5'))
VERTICALS=['Goods','Realty','Services','Transport']; V2I={v:i for i,v in enumerate(VERTICALS)}
EDGE_CHARS=' \t\n\r"\'.,;:!?()[]{}«»—–-'

def build_text(row):
    vert=row.vertical; msgs=json.loads(row.payload)
    header=f"Раздел: {vert}. "
    parts=[header]; pos=len(header); buyer=[]
    for i,m in enumerate(msgs):
        side=bool(m.get('side',False))
        role="Продавец: " if side else "Покупатель: "
        parts.append(role); pos+=len(role)
        txt=str(m.get('text','') or '').replace('\n',' ')
        s=pos; parts.append(txt); pos+=len(txt); e=pos
        if not side and e>s: buyer.append((s,e,i))
        parts.append('\n'); pos+=1
    return ''.join(parts),buyer

def classify_tokens(offs,buyer):
    msg=[]
    for a,b in offs:
        if b<=a: msg.append(-1); continue
        mid=(a+b)/2.0; found=-1
        for s,e,idx in buyer:
            if s<=mid<e: found=idx; break
        msg.append(found)
    return msg

def find_occurrences(text,target,buyer):
    out=[]; st=0; L=len(target)
    while True:
        p=text.find(target,st)
        if p<0: break
        for s,e,idx in buyer:
            if p>=s and p+L<=e:
                out.append((p,p+L,idx)); break
        st=p+1
    return out

def make_windows(n):
    if n<=CONTENT: return [0]
    starts=list(range(0,n,STRIDE))
    starts=[s for s in starts if s<n]
    last=max(0,n-CONTENT)
    if not starts: starts=[last]
    if starts[-1]!=last: starts.append(last)

    out=[]; seen=set()
    for s in starts:
        if s not in seen: seen.add(s); out.append(s)
    return out

def prepare_dialog(row,tok,is_train=True,target=''):
    text,buyer=build_text(row)
    enc=tok(text,add_special_tokens=False,return_offsets_mapping=True)
    ids=enc['input_ids']; offs=enc['offset_mapping']
    n=len(ids); msgids=classify_tokens(offs,buyer)

    gold_occ=[]
    if target and target!='NONE':
        for ts,te,mi in find_occurrences(text,target,buyer):
            toks=[j for j,(a,b) in enumerate(offs) if b>ts and a<te and msgids[j]==mi]
            if not toks: continue
            if len(toks)<=MAX_SPAN:
                gold_occ.append((toks[0],toks[-1],mi))

        seen=set(); g2=[]
        for x in gold_occ:
            if x not in seen: seen.add(x); g2.append(x)
        gold_occ=g2
    starts=make_windows(n)
    if is_train:
        pos_starts=[]; neg_starts=[]
        for st in starts:
            en=min(n,st+CONTENT)
            has_pos=False
            for s_g,e_g,mi in gold_occ:
                if st<=s_g and e_g<en: has_pos=True; break
            (pos_starts if has_pos else neg_starts).append(st)
        chosen=[]
        if pos_starts:
            chosen.extend(pos_starts[:2])

            if neg_starts:
                chosen.extend(neg_starts[:1])
                if len(neg_starts)>1: chosen.append(neg_starts[-1])
        else:
            if neg_starts: chosen.append(neg_starts[0])
            if len(neg_starts)>1: chosen.append(neg_starts[-1])
        chosen=sorted(set(chosen))
        exs=[]
        for st in chosen:
            en=min(n,st+CONTENT)
            sel_ids=ids[st:en]; sel_offs=offs[st:en]; sel_msg=msgids[st:en]
            seq_ids=[tok.cls_token_id]+sel_ids+[tok.sep_token_id]
            seq_offs=[(0,0)]+list(sel_offs)+[(0,0)]
            seq_msg=[-1]+sel_msg+[-1]
            start=end=0; has=0
            for s_g,e_g,mi in gold_occ:
                if st<=s_g and e_g<en:
                    start=s_g-st+1; end=e_g-st+1; has=1; break
            exs.append({'ids':np.array(seq_ids,dtype=np.int32),'offs':np.array(seq_offs,dtype=np.int32),
                        'msg':np.array(seq_msg,dtype=np.int32),'start':start,'end':end,'has':has,
                        'vert':V2I[row.vertical]})
        return exs
    else:

        wins=[]
        for st in starts:
            en=min(n,st+CONTENT)
            sel_ids=ids[st:en]; sel_offs=offs[st:en]; sel_msg=msgids[st:en]
            seq_ids=[tok.cls_token_id]+sel_ids+[tok.sep_token_id]
            seq_offs=[(0,0)]+list(sel_offs)+[(0,0)]
            seq_msg=[-1]+sel_msg+[-1]
            wins.append({'ids':np.array(seq_ids,dtype=np.int32),'offs':np.array(seq_offs,dtype=np.int32),
                         'msg':np.array(seq_msg,dtype=np.int32),'gstart':st,'gend':en})
        return {'cid':str(row.chat_id),'vertical':row.vertical,'target':str(getattr(row,'target','') or '').strip(),
                'text':text,'buyer':buyer,'ids':ids,'offs':offs,'msgids':msgids,'windows':wins}

def build_candidate_positions(dialog,cand_texts):
    text=dialog['text']; buyer=dialog['buyer']; offs=dialog['offs']; msgids=dialog['msgids']
    cs={}
    for c in cand_texts:
        if not c: continue
        occs=find_occurrences(text,c,buyer)
        best=None
        for cs0,ce0,mi in occs:
            toks=[j for j,(a,b) in enumerate(offs) if b>cs0 and a<ce0 and msgids[j]==mi]
            if toks:
                best=(toks[0],toks[-1],mi); break
        if best is not None: cs[c]=best
    return cs

class TrainDS(Dataset):
    def __init__(self,examples,order): self.ex=examples; self.order=order
    def __len__(self): return len(self.order)
    def __getitem__(self,i):
        ex=self.ex[self.order[i]]
        return ex['ids'],ex['msg'],ex['start'],ex['end'],ex['has'],ex['vert']

def collate_train(batch,pad_id):
    B=len(batch); m=max(len(x[0]) for x in batch)
    ids=np.full((B,m),pad_id,dtype=np.int64); att=np.zeros((B,m),dtype=np.int64)
    msg=np.full((B,m),-1,dtype=np.int64)
    st=np.zeros(B,dtype=np.int64); en=np.zeros(B,dtype=np.int64)
    has=np.zeros(B,dtype=np.float32); vert=np.zeros(B,dtype=np.int64)
    for j,(ii,mm,a,b,h,v) in enumerate(batch):
        L=len(ii); ids[j,:L]=ii; att[j,:L]=1; msg[j,:L]=mm; st[j]=a; en[j]=b; has[j]=h; vert[j]=v
    return torch.tensor(ids),torch.tensor(att),torch.tensor(st),torch.tensor(en),torch.tensor(has),torch.tensor(vert)

class QAModel(nn.Module):
    def __init__(self,model_name):
        super().__init__()
        self.encoder=AutoModel.from_pretrained(model_name,add_pooling_layer=False)
        h=self.encoder.config.hidden_size
        self.start_head=nn.Linear(h,1); self.end_head=nn.Linear(h,1); self.has_head=nn.Linear(h,1)
        nn.init.xavier_uniform_(self.start_head.weight); nn.init.zeros_(self.start_head.bias)
        nn.init.xavier_uniform_(self.end_head.weight); nn.init.zeros_(self.end_head.bias)
    def forward(self,ids,att):
        out=self.encoder(input_ids=ids,attention_mask=att)
        seq=out.last_hidden_state; cls=seq[:,0]
        return self.start_head(seq).squeeze(-1), self.end_head(seq).squeeze(-1), self.has_head(cls).squeeze(-1)

def decode_span(text,seq_offs,s,e):
    if s<=0 or e<=0 or e<s or s>=len(seq_offs) or e>=len(seq_offs): return ''
    a,b=int(seq_offs[s][0]),int(seq_offs[e][1])
    if a>=b: return ''
    return text[a:b].strip(EDGE_CHARS)

def infer_split(model,tok,df,cand_map,batch=64,save_top=8):

    dialogs=[]; win_items=[]
    for r in df.itertuples(index=False):
        d=prepare_dialog(r,tok,False,'')
        d['cand_pos']=build_candidate_positions(d,cand_map.get(str(r.chat_id),[]))
        wid=len(dialogs); dialogs.append(d)
        for w in d['windows']:
            win_items.append((wid,w))
    print('infer dialogs',len(dialogs),'windows',len(win_items),flush=True)
    model.eval(); t0=time.time()
    win_out=[None]*len(win_items)
    order=sorted(range(len(win_items)),key=lambda i:len(win_items[i][1]['ids']))
    with torch.no_grad():
        for b in range(0,len(order),batch):
            idxs=order[b:b+batch]; chunk=[win_items[i][1] for i in idxs]
            m=max(len(x['ids']) for x in chunk)
            ids=np.full((len(chunk),m),tok.pad_token_id,dtype=np.int64); att=np.zeros((len(chunk),m),dtype=np.int64)
            for j,w in enumerate(chunk):
                L=len(w['ids']); ids[j,:L]=w['ids']; att[j,:L]=1
            ids_t=torch.tensor(ids).cuda(); att_t=torch.tensor(att).cuda()
            with torch.amp.autocast('cuda',dtype=torch.float16):
                sl,el,hl=model(ids_t,att_t)
            sl=sl.float().cpu().numpy(); el=el.float().cpu().numpy(); hl=hl.float().cpu().numpy()
            for j,idx in enumerate(idxs):
                L=len(chunk[j]['ids'])
                win_out[idx]=(sl[j,:L].copy(),el[j,:L].copy(),hl[j].copy())
            if b%(batch*20)==0: print('infer',b,'/',len(order),'elapsed',round(time.time()-t0,1),flush=True)

    records=[]
    ranges=[]; off=0
    for d in dialogs:
        nw=len(d['windows']); ranges.append((off,off+nw)); off+=nw
    for di,d in enumerate(dialogs):
        a,b=ranges[di]; top={}; none_best=-1e18; has_best=-1e18; cand_scores={}
        text=d['text']; buyer=d['buyer']; offs_full=d['offs']; msg_full=d['msgids']; cand_pos=d['cand_pos']
        for wi in range(a,b):
            w=d['windows'][wi-a]; sl,el,hl=win_out[wi]
            none_score=float(sl[0]+el[0])
            none_best=max(none_best,none_score)
            has_best=max(has_best,float(hl))

            bpos=np.where(w['msg']>=0)[0]
            if len(bpos)>0:

                for c,(gs,ge,mi) in cand_pos.items():
                    ls=gs-w['gstart']+1; le=ge-w['gstart']+1
                    if 0<=ls<len(sl) and 0<=le<len(el) and w['msg'][ls]>=0 and w['msg'][le]>=0 and w['msg'][ls]==w['msg'][le]:
                        sc=float(sl[ls]+el[le])-none_score
                        if c not in cand_scores or sc>cand_scores[c]: cand_scores[c]=sc
                k=min(14,len(bpos))
                s_top=bpos[np.argsort(-sl[bpos])[:k]]
                e_top=bpos[np.argsort(-el[bpos])[:k]]
                local=[]
                for s in s_top:
                    for e in e_top:
                        if e<s or (e-s+1)>MAX_SPAN: continue
                        if w['msg'][s]<0 or w['msg'][s]!=w['msg'][e]: continue
                        score=float(sl[s]+el[e]); margin=score-none_score
                        txt=decode_span(text,w['offs'],int(s),int(e))
                        if not txt or len(txt)>80: continue
                        local.append((margin,score,txt))
                local.sort(reverse=True)
                for margin,score,txt in local[:12]:
                    if txt not in top or margin>top[txt]: top[txt]=margin
        top_items=sorted([(t,float(m)) for t,m in top.items()],key=lambda x:-x[1])[:save_top]
        has_prob=float(1/(1+np.exp(-has_best)))
        records.append({'cid':d['cid'],'vertical':d['vertical'],'target':d['target'],
                        'top':top_items,'none_score':float(none_best),'has_prob':has_prob,'has_logit':float(has_best),
                        'cand_scores':cand_scores})
    return records
