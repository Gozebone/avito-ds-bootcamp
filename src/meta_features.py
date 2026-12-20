import math
import re
import numpy as np
import pandas as pd

def parse_val(txt):

    s=txt.lower().replace('\xa0',' ').strip()
    nums=re.findall(r'\d+(?:[ \.,]\d+)*',s)
    if not nums: return 0.0
    vals=[]
    for n in nums:
        n2=n.replace(' ','').replace(',','.')

        if n2.count('.')>=2:
            parts=n2.split('.'); n2=''.join(parts)
        try:
            v=float(n2)
        except: continue

        mult=1.0
        if re.search(r'млрд|миллиард',s): mult=1e9
        elif re.search(r'млн|миллион|мил\b|м(?![а-яё])',s): mult=1e6
        elif re.search(r'тыс|тыщ|тыш|т\.?\s*р|тыр|тр\b|к(?![а-яё])|(?<!\d)т(?![а-яё])',s): mult=1e3
        vals.append(v*mult)
    return max(vals) if vals else 0.0

def is_subseq_any(c,others):
    return any(c!=o and c in o for o in others)

FEATURE_NAMES=None
def build_rows(local_map,qa_map,raw_map,cids,targets_df_map=None,include_text=True):
    rows=[]; meta=[]; feat_names=[]
    for cid in cids:
        vert,target,entries=local_map[cid]
        b,s=raw_map[cid]

        lprob={}; lval={}; lrank={}

        for t,val,pr in entries:
            if t not in lprob or pr>lprob[t]:
                lprob[t]=pr; lval[t]=max(val,lval.get(t,0.0))
        l_order=sorted(lprob.items(),key=lambda kv:-kv[1])
        for rk,(t,pr) in enumerate(l_order): lrank[t]=rk
        top_local=[t for t,_ in l_order[:2]]
        lbest=l_order[0][1] if l_order else 0.0
        lsecond=l_order[1][1] if len(l_order)>1 else 0.0

        qdict={}; qtop={}; qcand={}
        for qname,qall in qa_map.items():
            rec=qall.get(cid)
            if rec is None: continue
            qtop[qname]={t:float(sc) for t,sc in rec.get('top',[])}
            qcand[qname]={t:float(sc) for t,sc in rec.get('cand_scores',{}).items()}
            qdict[qname]=rec
        options=list(lprob.keys())
        for qname,top in qtop.items():
            for t in top:
                if t not in options: options.append(t)
            for t in qcand.get(qname,{}):
                if t not in options: options.append(t)

        vals={t:(lval[t] if t in lval else parse_val(t)) for t in options}
        maxval=max(vals.values()) if vals else 0.0

        q_best={}; q_second={}
        for qname,top in qtop.items():
            arr=sorted(top.values(),reverse=True)
            q_best[qname]=arr[0] if arr else -10.0
            q_second[qname]=arr[1] if len(arr)>1 else -10.0

        for t in options:
            f={}
            f['vert']={'Goods':0,'Realty':1,'Services':2,'Transport':3}[vert]

            f['local_p']=lprob.get(t,0.0)
            f['local_has']=1.0 if t in lprob else 0.0
            f['local_best']=lbest
            f['local_diff_best']=lbest-f['local_p']
            f['local_rank']=lrank.get(t, len(lprob)+1)
            f['local_diff_second']=lsecond-f['local_p']

            qvals=[]; sources=0; topcnt=0; candcnt=0
            for qi,qname in enumerate(sorted(qa_map.keys())):
                rec=qdict.get(qname)
                if rec is None:
                    for suf in ['score','has_top','has_cand','rank','diff_best','has_prob','none_logit']:
                        f[f'qa{qi}_{suf}']=0.0
                    continue
                top=qtop.get(qname,{}); cand=qcand.get(qname,{})
                in_top=t in top; in_cand=t in cand
                topcnt+=int(in_top); candcnt+=int(in_cand); sources+=int(in_top or in_cand)
                sc=max(top.get(t,-10.0),cand.get(t,-10.0))
                if in_top: rank=sorted(top,key=lambda x:-top[x]).index(t)
                else: rank=9
                f[f'qa{qi}_score']=sc
                f[f'qa{qi}_has_top']=1.0 if in_top else 0.0
                f[f'qa{qi}_has_cand']=1.0 if in_cand else 0.0
                f[f'qa{qi}_rank']=rank
                f[f'qa{qi}_diff_best']=q_best.get(qname,-10.0)-sc
                f[f'qa{qi}_has_prob']=float(rec.get('has_prob',0.0))
                f[f'qa{qi}_none_logit']=float(rec.get('none_score',0.0))
                f[f'qa{qi}_top_score']=float(top.get(t,-10.0))
                f[f'qa{qi}_cand_score']=float(cand.get(t,-10.0))
                qvals.append(sc)
            f['qa_sources']=sources; f['qa_top_cnt']=topcnt; f['qa_cand_cnt']=candcnt
            f['qa_mean_score']=float(np.mean(qvals)) if qvals else -10.0
            f['qa_max_score']=float(np.max(qvals)) if qvals else -10.0

            tl=t.lower()
            f['text_len']=len(t)
            f['text_words']=len(t.split())
            f['has_digit']=1.0 if re.search(r'\d',t) else 0.0
            f['n_numbers']=float(len(re.findall(r'\d+',t)))
            f['has_decimal']=1.0 if re.search(r'\d[.,]\d',t) else 0.0
            f['has_thousand_sep']=1.0 if re.search(r'\d[ \u00a0]\d{3}',t) else 0.0
            f['has_rub']=1.0 if re.search(r'руб|₽|\bр\b|р\.',tl) else 0.0
            f['has_k']=1.0 if re.search(r'к(?![а-яё])|тыс|тыщ|тыр|т\.?\s*р|\bтр\b',tl) else 0.0
            f['has_mln']=1.0 if re.search(r'млн|миллион|мил\b',tl) else 0.0
            f['has_range']=1.0 if re.search(r'\d\s*[-–—]\s*\d|\+|\bдо\b|\bот\b',tl) else 0.0
            f['edge_punct']=1.0 if t.strip()!=t.strip('.,;:!?()[]') else 0.0
            f['contains_other']=1.0 if is_subseq_any(t,options) else 0.0
            f['contained_in_other']=1.0 if any(t!=o and o in t for o in options) else 0.0

            val=vals.get(t,0.0)
            f['val_log']=math.log1p(max(0.0,val))
            f['val_ratio_max']=val/maxval if maxval>0 else 0.0
            f['val_is_max']=1.0 if val>=maxval*0.999 and val>0 else 0.0
            f['val_diff_max']=(maxval-val)/maxval if maxval>0 else 0.0

            f['seller_has_cand']=1.0 if t and t.lower() in s.lower() else 0.0
            f['buyer_occ']=float(b.lower().count(t.lower())) if t else 0.0

            idx=b.lower().find(t.lower()) if t else -1
            if idx>=0:
                ctx=b[max(0,idx-60):idx+len(t)+60].lower()
            else: ctx=''
            f['near_question']=1.0 if '?' in ctx else 0.0
            f['near_budget']=1.0 if re.search(r'бюджет|максимум|макс|готов|есть|предлож|заберу|отдам|наскреб|наличк|купить|возьму',ctx) else 0.0
            f['near_ask']=1.0 if re.search(r'почему|сколько|продаете|продаёшь|продадите|отдадите|рассматриваете|интересно',ctx) else 0.0
            f['pos_ratio']=(idx/max(1,len(b))) if idx>=0 else -1.0
            f['pos_from_end']=((len(b)-idx-len(t))/max(1,len(b))) if idx>=0 else -1.0
            nums=list(re.finditer(r'\d+(?:[ \u00a0\.,]\d+)*',b))
            if idx>=0 and nums:
                last=nums[-1]
                f['is_last_num_mention']=1.0 if idx>=last.start() else 0.0
                f['num_mentions_after']=float(sum(1 for m in nums if m.start()>idx))
            else:
                f['is_last_num_mention']=0.0; f['num_mentions_after']=0.0
            f['seller_no']=1.0 if re.search(r'\bнет\b|не интерес|дорого|не отдам|не продам',s.lower()) else 0.0
            f['seller_offer_cue']=1.0 if re.search(r'отдам|продам|край|цена|стоит|забирай|готов',s.lower()) else 0.0
            rows.append(f)
            meta.append({'cid':cid,'vertical':vert,'target':target,'cand':t})
            if FEATURE_NAMES is None: pass
            feat_names=list(f.keys())
    return pd.DataFrame(rows),pd.DataFrame(meta),feat_names
