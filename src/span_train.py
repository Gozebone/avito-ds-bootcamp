import os,sys,json,pickle,time,math,random,warnings
warnings.filterwarnings('ignore')
import numpy as np,pandas as pd,torch,torch.nn as nn,torch.nn.functional as F
from torch.utils.data import Dataset,DataLoader
from transformers import AutoTokenizer,AutoModel

HERE=os.path.dirname(os.path.abspath(__file__))
ROOT=os.path.dirname(HERE)
MODEL_NAME=os.environ.get('MODEL_NAME','ai-forever/ruRoberta-large')
DATA=os.environ.get('DATA',os.path.join(ROOT,'data','neural_data_refined_clean_v2.pkl'))
TRAIN=os.environ.get('TRAIN',os.path.join(ROOT,'data','train_clean_v2.csv'))
VAL=os.environ.get('VAL',os.path.join(ROOT,'data','val.csv'))
OUT=os.environ.get('OUT',os.path.join(ROOT,'artifacts'))
TAG=os.environ.get('TAG','span_roberta_large')
MAX_LEN=int(os.environ.get('MAX_LEN','512'))
SUB_BUDGET=MAX_LEN-2
BATCH=int(os.environ.get('BATCH','16'))
EPOCHS=int(os.environ.get('EPOCHS','3'))
LR=float(os.environ.get('LR','1.5e-5'))
SVC_REPEAT=int(os.environ.get('SVC_REPEAT','3'))
REALTY_REPEAT=int(os.environ.get('REALTY_REPEAT','2'))
SPAN_MAX_TOKENS=int(os.environ.get('SPAN_MAX_TOKENS','24'))
SPAN_LOSS_POS_W=float(os.environ.get('SPAN_LOSS_POS_W','1.5'))
HAS_LOSS_W=float(os.environ.get('HAS_LOSS_W','1.0'))
BIO_LOSS_W=float(os.environ.get('BIO_LOSS_W','0.5'))
VERT_LOSS_W=float(os.environ.get('VERT_LOSS_W','0.2'))
BIO_B_WEIGHT=float(os.environ.get('BIO_B_WEIGHT','20.0'))
VERTICALS=['Goods','Realty','Services','Transport']; V2I={v:i for i,v in enumerate(VERTICALS)}
EDGE_CHARS=' \t\n\r"\'.,;:!?()[]{}«»—–-'

def build_full_text(row, seller_lim=250, buyer_lim=1600):
    vert=row.vertical; msgs=json.loads(row.payload)
    header=f"Раздел: {vert}. "
    parts=[header]; pos=len(header); buyer_ranges=[]
    for m in msgs:
        side=bool(m.get('side',False))
        txt=str(m.get('text','') or '').replace('\n',' ')
        txt=txt[:(seller_lim if side else buyer_lim)]
        role="Продавец: " if side else "Покупатель: "
        parts.append(role); pos+=len(role)
        s=pos; parts.append(txt); pos+=len(txt); e=pos
        if not side: buyer_ranges.append((s,e))
        parts.append('\n'); pos+=1
    return ''.join(parts), buyer_ranges

def in_buyer(pos,ranges):
    for a,b in ranges:
        if a<=pos<b: return True
    return False

def find_target_occurrences(text,target,ranges):
    out=[]; st=0; L=len(target)
    while True:
        p=text.find(target,st)
        if p<0: break
        for a,b in ranges:
            if p>=a and p+L<=b:
                out.append((p,p+L)); break
        st=p+1
    return out

def build_example(row,subtok,cand_texts=None,is_train=True):
    text,buyer_ranges=build_full_text(row)
    enc=subtok(text,add_special_tokens=False,return_offsets_mapping=True)
    ids=enc['input_ids']; offs=enc['offset_mapping']
    n=len(ids)

    is_buyer=[]
    for a,b in offs:
        mid=(a+b)/2.0
        is_buyer.append(in_buyer(mid,buyer_ranges))
    buy_idx=[i for i in range(n) if is_buyer[i]]
    if n<=SUB_BUDGET:
        sel=list(range(n))
    else:
        if len(buy_idx)<=SUB_BUDGET:
            keep=set(buy_idx)
            rem=SUB_BUDGET-len(keep)
            ctx=[i for i in range(n) if i not in keep]
            if rem>0 and ctx:

                import bisect
                def dist(i):
                    k=bisect.bisect_left(buy_idx,i)
                    d=10**9
                    if k<len(buy_idx): d=min(d,buy_idx[k]-i)
                    if k>0: d=min(d,i-buy_idx[k-1])
                    return d
                ctx_sorted=sorted(ctx,key=lambda i:(dist(i),i))
                keep.update(ctx_sorted[:rem])
            sel=sorted(keep)
        else:

            sel=sorted(buy_idx[:SUB_BUDGET//2]+buy_idx[-(SUB_BUDGET-SUB_BUDGET//2):])
    orig_to_seq={oi:j+1 for j,oi in enumerate(sel)}
    sel_ids=[ids[i] for i in sel]
    sel_offs=[offs[i] for i in sel]
    sel_buyer=[is_buyer[i] for i in sel]
    seq_ids=[subtok.cls_token_id]+sel_ids+[subtok.sep_token_id]
    seq_offs=[(0,0)]+sel_offs+[(0,0)]
    seq_buyer=[False]+sel_buyer+[False]
    seq_len=len(seq_ids)
    assert seq_len<=MAX_LEN,(seq_len,MAX_LEN)
    target=str(row.target).strip()

    start_pos=0; end_pos=0; has_label=0; bio=[0]*seq_len
    if is_train and target and target!='NONE':
        occs=find_target_occurrences(text,target,buyer_ranges)
        found=None
        for ts,te in occs:
            toks=[oi for oi in sel if offs[oi][1]>ts and offs[oi][0]<te]
            if toks:

                sseq=orig_to_seq[toks[0]]; eseq=orig_to_seq[toks[-1]]
                found=(sseq,eseq,toks[0],toks[-1])
                break
        if found is None:
            return None
        start_pos,end_pos,oi0,oi1=found
        has_label=1; bio[start_pos]=1
        for p in range(start_pos+1,end_pos+1): bio[p]=2
    elif not is_train:
        has_label=1 if (target and target!='NONE') else 0
    ex={'ids':np.array(seq_ids,dtype=np.int32),
        'buyer':np.array(seq_buyer,dtype=bool),
        'offs':np.array(seq_offs,dtype=np.int32),
        'start':start_pos,'end':end_pos,'has':has_label,
        'bio':np.array(bio,dtype=np.int32),
        'vert':V2I[row.vertical],
        'cid':str(row.chat_id),'vertical':row.vertical,'target':target,
        'text':text,'seq_len':seq_len}
    if not is_train:

        cand_spans=[]
        if cand_texts:
            for c in cand_texts:
                if not c: continue
                occs=find_target_occurrences(text,c,buyer_ranges)
                best=None
                for cs,ce in occs:
                    toks=[oi for oi in sel if offs[oi][1]>cs and offs[oi][0]<ce]
                    if toks:
                        sseq=orig_to_seq[toks[0]]; eseq=orig_to_seq[toks[-1]]
                        if best is None: best=(sseq,eseq)
                if best is not None: cand_spans.append((c,best[0],best[1]))
        ex['cand_spans']=cand_spans
    return ex

class TrainDS(Dataset):
    def __init__(self,examples,index_order): self.ex=examples; self.order=index_order
    def __len__(self): return len(self.order)
    def __getitem__(self,i):
        ex=self.ex[self.order[i]]
        L=len(ex['ids'])
        return ex['ids'],ex['buyer'],ex['bio'],ex['start'],ex['end'],ex['has'],ex['vert']

def collate_train(batch,pad_id):
    B=len(batch); m=max(len(x[0]) for x in batch)
    ids=np.full((B,m),pad_id,dtype=np.int64)
    att=np.zeros((B,m),dtype=np.int64)
    bio=np.full((B,m),-100,dtype=np.int64)
    start=np.zeros(B,dtype=np.int64); end=np.zeros(B,dtype=np.int64)
    has=np.zeros(B,dtype=np.float32); vert=np.zeros(B,dtype=np.int64)
    for j,(ii,bb,bl,st,en,ha,ve) in enumerate(batch):
        L=len(ii); ids[j,:L]=ii; att[j,:L]=1; bio[j,:L]=bl
        start[j]=st; end[j]=en; has[j]=ha; vert[j]=ve
    return torch.tensor(ids),torch.tensor(att),torch.tensor(bio),torch.tensor(start),torch.tensor(end),torch.tensor(has),torch.tensor(vert)

class SpanModel(nn.Module):
    def __init__(self,model_name,vertical_aux=True):
        super().__init__()
        self.encoder=AutoModel.from_pretrained(model_name,add_pooling_layer=False)
        self.encoder.gradient_checkpointing_enable()
        self.encoder.config.use_cache=False
        h=self.encoder.config.hidden_size
        self.start_head=nn.Linear(h,1); self.end_head=nn.Linear(h,1)
        self.bio_head=nn.Linear(h,3)
        self.has_head=nn.Linear(h,1)
        self.vert_head=nn.Linear(h,4)
        nn.init.xavier_uniform_(self.start_head.weight); nn.init.zeros_(self.start_head.bias)
        nn.init.xavier_uniform_(self.end_head.weight); nn.init.zeros_(self.end_head.bias)
    def forward(self,ids,att):
        out=self.encoder(input_ids=ids,attention_mask=att)
        seq=out.last_hidden_state
        cls=seq[:,0]
        start=self.start_head(seq).squeeze(-1)
        end=self.end_head(seq).squeeze(-1)
        bio=self.bio_head(seq)
        has=self.has_head(cls).squeeze(-1)
        vert=self.vert_head(cls)
        return start,end,bio,has,vert

def decode_span(text,offs,s,e):
    if s<=0 or e<=0 or e<s or s>=len(offs) or e>=len(offs): return ''
    a,b=int(offs[s][0]),int(offs[e][1])
    if a>=b: return ''
    return text[a:b].strip(EDGE_CHARS)

def score_val(model,tok,val_examples,verticals=VERTICALS,batch=32,max_pairs=20):
    model.eval(); records=[]; t0=time.time()

    order=sorted(range(len(val_examples)),key=lambda i:len(val_examples[i]['ids']))
    outs=[None]*len(val_examples)
    with torch.no_grad():
        for b in range(0,len(order),batch):
            idxs=order[b:b+batch]
            chunk=[val_examples[i] for i in idxs]
            m=max(len(x['ids']) for x in chunk)
            ids=np.full((len(chunk),m),tok.pad_token_id,dtype=np.int64)
            att=np.zeros((len(chunk),m),dtype=np.int64)
            for j,ex in enumerate(chunk):
                L=len(ex['ids']); ids[j,:L]=ex['ids']; att[j,:L]=1
            ids=torch.tensor(ids).cuda(); att=torch.tensor(att).cuda()
            with torch.amp.autocast('cuda',dtype=torch.float16):
                sl,el,bl,hl,vl=model(ids,att)
            sl=sl.float().cpu().numpy(); el=el.float().cpu().numpy(); hl=hl.float().cpu().numpy(); vl=vl.float().cpu().numpy()
            for j,ex in enumerate(chunk):
                L=len(ex['ids'])
                outs[idxs[j]]=(sl[j,:L].copy(),el[j,:L].copy(),hl[j].copy(),vl[j].copy())
            if b%(batch*10)==0:
                print('val forward',b,'/',len(order),'elapsed',round(time.time()-t0,1),flush=True)
    for ex,(sl,el,hl,vl) in zip(val_examples,outs):
        buyer_pos=np.where(ex['buyer'])[0]
        has_prob=float(1/(1+np.exp(-float(hl))))
        none_score=float(sl[0]+el[0])

        if len(buyer_pos)>0:
            k=min(max_pairs,len(buyer_pos))
            s_top=buyer_pos[np.argsort(-sl[buyer_pos])[:k]]
            e_top=buyer_pos[np.argsort(-el[buyer_pos])[:k]]
            best=(-1e18,None,None,'')
            for s in s_top:
                for e in e_top:
                    if e<s or (e-s)>SPAN_MAX_TOKENS: continue
                    sc=float(sl[s]+el[e])
                    txt=decode_span(ex['text'],ex['offs'],int(s),int(e))
                    if not txt: continue
                    if len(txt)>80: continue
                    if sc>best[0]: best=(sc,int(s),int(e),txt)
            span_score,span_s,span_e,span_pred=best
        else:
            span_score,span_s,span_e,span_pred=-1e18,None,None,''

        cand_items=[]
        for c,s,e in ex.get('cand_spans',[]):
            cand_items.append((c,float(sl[s]+el[e]),int(s),int(e)))
        if cand_items:
            cand_items_sorted=sorted(cand_items,key=lambda x:-x[1])
            best_cand,best_cand_score,best_s,best_e=cand_items_sorted[0]
        else:
            cand_items_sorted=[]; best_cand='NONE'; best_cand_score=-1e18; best_s=best_e=-1
        records.append({'cid':ex['cid'],'vertical':ex['vertical'],'target':ex['target'],
                        'has_prob':has_prob,'none_score':none_score,
                        'span_pred':span_pred,'span_score':float(span_score),'span_s':span_s,'span_e':span_e,
                        'best_cand':best_cand,'best_cand_score':float(best_cand_score),
                        'cand_spans':[(c,sc) for c,sc,_,_ in cand_items_sorted],
                        'has_logit':float(hl),'vert_logit':vl.tolist()})
    return records

def f1_counts(records,preds):
    byv={v:[0,0,0] for v in VERTICALS}
    for r,p in zip(records,preds):
        v=r['vertical']; t=r['target']
        byv[v][0]+=(p!='NONE'); byv[v][1]+=(t!='NONE'); byv[v][2]+=(p!='NONE' and t!='NONE' and p==t)
    res={}
    for v,(P,T,C) in byv.items():
        res[v]=(2*C/(P+T) if P+T else 0.0,C,P,T)
    macro=float(np.mean([res[v][0] for v in VERTICALS]))
    return macro,res

def eval_records(records,prefix='',rule='cand'):

    preds05=[]
    for r in records:
        pred=r['best_cand'] if rule=='cand' else r['span_pred']
        if r['has_prob']<0.5 or not pred or pred=='NONE': pred='NONE'
        preds05.append(pred)
    macro05,res05=f1_counts(records,preds05)
    print(f'{prefix} {rule} thr0.50 macro {macro05:.4f} '+' '.join(f'{v}:{res05[v][0]:.4f}({res05[v][3]}/{res05[v][2]}/{res05[v][1]})' for v in VERTICALS),flush=True)

    best_per={}; preds_per=[None]*len(records)
    for v in VERTICALS:
        idxs=[i for i,r in enumerate(records) if r['vertical']==v]
        best=(-1,0.5,None)
        for k in range(1,100):
            thr=k/100.0
            ps=[]
            for i in idxs:
                r=records[i]; pred=r['best_cand'] if rule=='cand' else r['span_pred']
                if r['has_prob']<thr or not pred or pred=='NONE': pred='NONE'
                ps.append(pred)

            P=T=C=0
            for i,p in zip(idxs,ps):
                t=records[i]['target']; P+=p!='NONE'; T+=t!='NONE'; C+=(p!='NONE' and t!='NONE' and p==t)
            f1=2*C/(P+T) if P+T else 0.0
            if f1>best[0]: best=(f1,thr,(C,P,T))
        best_per[v]=best
        for i,thr in zip(idxs,[best[1]]*len(idxs)):
            r=records[i]; pred=r['best_cand'] if rule=='cand' else r['span_pred']
            if r['has_prob']<thr or not pred or pred=='NONE': pred='NONE'
            preds_per[i]=pred
    macro_per,res_per=f1_counts(records,preds_per)
    print(f'{prefix} {rule} per-vert-tuned macro {macro_per:.4f} '+' '.join(f'{v}:{best_per[v][0]:.4f}@{best_per[v][1]:.2f}' for v in VERTICALS),flush=True)

    best=(-1,0.5,None)
    for k in range(1,100):
        thr=k/100.0
        ps=[]
        for r in records:
            pred=r['best_cand'] if rule=='cand' else r['span_pred']
            if r['has_prob']<thr or not pred or pred=='NONE': pred='NONE'
            ps.append(pred)
        macro,res=f1_counts(records,ps)
        if macro>best[0]: best=(macro,thr,(res,ps))
    print(f'{prefix} {rule} global-tuned macro {best[0]:.4f} thr {best[1]:.2f}',flush=True)
    return {'macro_05':macro05,'res_05':res05,'best_per':best_per,'macro_per':macro_per,'res_per':res_per,'best_global':best[0],'thr_global':best[1]}

def main():
    random.seed(42); np.random.seed(42); torch.manual_seed(42)
    t0=time.time()
    os.makedirs(OUT,exist_ok=True)
    with open(DATA,'rb') as f: d=pickle.load(f)
    trdf=pd.read_csv(TRAIN,dtype={'chat_id':str},keep_default_na=False)
    vadf=pd.read_csv(VAL,dtype={'chat_id':str},keep_default_na=False)
    print('loading tokenizer',MODEL_NAME,flush=True)
    tok=AutoTokenizer.from_pretrained(MODEL_NAME,use_fast=True)
    print('tokenizer',type(tok).__name__,'cls',tok.cls_token_id,'sep',tok.sep_token_id,'pad',tok.pad_token_id,flush=True)

    val_cand={str(cid):[] for cid in vadf.chat_id}
    for cid,vert,target,entries,msgs in d['val']['dialogs']:
        seen=set(); cs=[]
        for t,val,idx in entries:
            if t not in seen: seen.add(t); cs.append(t)
        val_cand[str(cid)]=cs

    print('preprocessing train...',flush=True)
    train_ex=[]; skipped_span=0; skipped_target=0
    for i,r in enumerate(trdf.itertuples(index=False)):
        ex=build_example(r,tok,None,True)
        if ex is None:
            if str(r.target)!='NONE': skipped_span+=1
            else: skipped_target+=1
            continue
        train_ex.append(ex)
        if (i+1)%5000==0: print(' train preprocessed',i+1,'kept',len(train_ex),'time',round(time.time()-t0,1),flush=True)
    print('train preprocessed',len(train_ex),'skipped nonNONE span',skipped_span,'skipped NONE',skipped_target,flush=True)
    print('preprocessing val...',flush=True)
    val_ex=[]
    for r in vadf.itertuples(index=False):
        ex=build_example(r,tok,val_cand.get(str(r.chat_id),[]),False)
        if ex is None:

            continue
        val_ex.append(ex)
    print('val preprocessed',len(val_ex),'time',round(time.time()-t0,1),flush=True)

    rep={'Services':SVC_REPEAT,'Realty':REALTY_REPEAT,'Goods':1,'Transport':1}
    order=[]
    for i,ex in enumerate(train_ex):
        order.extend([i]*rep.get(ex['vertical'],1))
    print('epoch examples',len(order),'repeat factors',rep,'pos',sum(train_ex[i]['has'] for i in order),flush=True)
    pad_id=tok.pad_token_id if tok.pad_token_id is not None else 1
    model=SpanModel(MODEL_NAME).cuda()
    print('params',sum(p.numel() for p in model.parameters()),'device',torch.cuda.get_device_name(0),'allocated GB',round(torch.cuda.memory_allocated()/1e9,2),flush=True)
    opt=torch.optim.AdamW(model.parameters(),lr=LR,weight_decay=0.01)
    steps_per_ep=math.ceil(len(order)/BATCH)
    total_steps=steps_per_ep*EPOCHS
    warmup=max(1,int(0.05*total_steps))
    def _lr(step):
        if step<warmup: return max(0.05,step/max(1,warmup))
        prog=(step-warmup)/max(1,total_steps-warmup)
        return max(0.05,0.5*(1.0+math.cos(math.pi*prog)))
    sched=torch.optim.lr_scheduler.LambdaLR(opt,_lr)
    scaler=torch.amp.GradScaler('cuda')
    bio_w=torch.tensor([1.0,BIO_B_WEIGHT,BIO_B_WEIGHT],device='cuda',dtype=torch.float32)
    for ep in range(1,EPOCHS+1):
        ds=TrainDS(train_ex,order)
        loader=DataLoader(ds,batch_size=BATCH,shuffle=True,num_workers=2,pin_memory=True,collate_fn=lambda b: collate_train(b,pad_id))
        model.train(); t1=time.time(); tot=0.0; n=0
        for step,(ids,att,bio,st,en,has,vert) in enumerate(loader):
            ids=ids.cuda(non_blocking=True); att=att.cuda(non_blocking=True); bio=bio.cuda(non_blocking=True)
            st=st.cuda(non_blocking=True); en=en.cuda(non_blocking=True); has=has.cuda(non_blocking=True); vert=vert.cuda(non_blocking=True)
            opt.zero_grad()
            with torch.amp.autocast('cuda',dtype=torch.float16):
                sl,el,bl,hl,vl=model(ids,att)
                sl=sl.float(); el=el.float(); bl=bl.float(); hl=hl.float(); vl=vl.float()
                loss_s=F.cross_entropy(sl,st,reduction='none')+F.cross_entropy(el,en,reduction='none')
                w=torch.where(has>0.5,SPAN_LOSS_POS_W,1.0)
                loss_s=(loss_s*w).mean()*0.5
                loss_h=F.binary_cross_entropy_with_logits(hl,has)
                loss_b=F.cross_entropy(bl.reshape(-1,3),bio.reshape(-1),weight=bio_w,ignore_index=-100)
                loss_v=F.cross_entropy(vl,vert)
                loss=loss_s+HAS_LOSS_W*loss_h+BIO_LOSS_W*loss_b+VERT_LOSS_W*loss_v
            scaler.scale(loss).backward(); scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(model.parameters(),1.0); scaler.step(opt); scaler.update(); sched.step()
            tot+=loss.item(); n+=1
            if step%25==0 or step==len(loader)-1:
                print(f'ep {ep} step {step}/{len(loader)} loss {tot/n:.4f} shift {loss_s.item():.3f} has {loss_h.item():.3f} bio {loss_b.item():.3f} lr {sched.get_last_lr()[0]:.2e} elapsed {time.time()-t1:.1f}s mem {torch.cuda.max_memory_allocated()/1e9:.2f}GB',flush=True)
        print(f'EPOCH {ep} loss {tot/max(1,n):.4f} time {time.time()-t1:.1f}s',flush=True)
        torch.save(model.state_dict(),f'{OUT}/{TAG}_ep{ep}.pt')
        recs=score_val(model,tok,val_ex,VERTICALS,batch=int(os.environ.get('EVAL_BATCH','32')))
        for rule in ['cand','span']:
            info=eval_records(recs,f'VAL ep{ep}',rule=rule)
            if rule=='cand': info_cand=info
            else: info_span=info
        with open(f'{OUT}/{TAG}_val_ep{ep}.pkl','wb') as f:
            pickle.dump({'records':recs,'info_cand':info_cand,'info_span':info_span},f,protocol=4)
        print(f'EPOCH {ep} DONE saved',flush=True)
    print('DONE SPAN total_time',round(time.time()-t0,1),flush=True)

if __name__=='__main__': main()
