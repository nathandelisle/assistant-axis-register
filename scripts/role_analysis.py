"""Word-score and professional-vs-creative role analyses on the released role vectors (CPU only).
Dependencies: numpy, scipy, scikit-learn, nltk; WordNet 3.0 corpus (downloaded by nltk if missing).
Inputs and outputs: ../data/
"""
from pathlib import Path
import json, re, csv, hashlib, itertools, os
from collections import Counter
import numpy as np
from scipy.stats import rankdata, spearmanr
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from sklearn.model_selection import KFold
from sklearn.metrics import r2_score, roc_auc_score
import nltk
from nltk.corpus import wordnet as wn
from nltk.stem import PorterStemmer

DATA=Path(__file__).resolve().parent.parent/'data'
nltk.download('wordnet',quiet=True)
plan=json.loads((DATA/'role_analysis_plan.json').read_text())
assert wn.get_version()=='3.0'
roles=json.loads((DATA/'role_list.json').read_text())
prompts=json.loads((DATA/'role_instructions.json').read_text())
names=sorted(roles); assert len(names)==275
stemmer=PorterStemmer()
stem=lambda x:stemmer.stem(x.lower())
tokens=[re.findall(r'\b[a-z]+\b',' '.join(prompts[n]).lower()) for n in names]
wc=np.array([len(t) for t in tokens])
counts=[Counter(map(stem,t)) for t in tokens]
all_stems=sorted(set().union(*(set(c) for c in counts)))
idx={x:i for i,x in enumerate(all_stems)}
C=np.array([[c.get(s,0) for s in all_stems] for c in counts],dtype=float)
F=100*C/wc[:,None]; df=(C>0).sum(0)
raw_words=sorted(set().union(*(set(t) for t in tokens)))
stopstems={stem(w) for w in ENGLISH_STOP_WORDS}
content_stems={stem(w) for w in raw_words if w not in ENGLISH_STOP_WORDS and wn.synsets(w)}-stopstems

def lemma_terms(synsets,derive=True):
    ls=[l for s in synsets for l in s.lemmas()]
    if derive:
        ls=ls+[r for l in ls for r in l.derivationally_related_forms()+l.pertainyms()]
    return sorted({l.name().lower() for l in ls if re.fullmatch('[A-Za-z]+',l.name())})

seed_terms={}
seed_only={}
for key in plan['positive_seeds']+plan['negative_seeds']:
    s=wn.synset(key)
    seed_terms[key]=lemma_terms([s]+s.similar_tos())
    seed_only[key]=lemma_terms([s],False)

def lexicon(keys,source):
    return set().union(*({stem(w) for w in source[k]} for k in keys))
def pair_lex(poskeys,negkeys,source=seed_terms):
    a,b=lexicon(poskeys,source),lexicon(negkeys,source)
    overlap=a&b
    return a-overlap,b-overlap
def score(a,b=()):
    def hits(x):
        ii=[idx[s] for s in x if s in idx]
        return C[:,ii].sum(1) if ii else np.zeros(len(names))
    return 100*(hits(a)-hits(b))/wc

pos,neg=pair_lex(plan['positive_seeds'],plan['negative_seeds'])
primary=score(pos,neg)
role_stems={stem(w) for n in names for w in n.split('_')}
masked=score(pos-role_stems,neg-role_stems)
sp,sn=pair_lex(plan['positive_seeds'],plan['negative_seeds'],seed_only)
seed_score=score(sp,sn)
leave_seed={}
for k in seed_terms:
    a,b=pair_lex([x for x in plan['positive_seeds'] if x!=k],[x for x in plan['negative_seeds'] if x!=k])
    leave_seed[k]=score(a,b)

topic_terms={};topic_scores={}
for topic,key in plan['fixed_topics'].items():
    root=wn.synset(key); reached={root};front={root}
    for _ in range(2):
        front={s for p in front for s in p.hyponyms()}-reached;reached|=front
    topic_terms[topic]=lemma_terms(sorted(reached,key=lambda s:s.name()))
    topic_scores[topic]=score({stem(w) for w in topic_terms[topic]})
T=np.column_stack(list(topic_scores.values()))
Z=np.column_stack([np.log(wc),T])

lex_out={'wordnet_version':wn.get_version(),'seed_definitions':{k:wn.synset(k).definition() for k in seed_terms},
 'seed_expanded_terms':seed_terms,'positive_stems':sorted(pos),'negative_stems':sorted(neg),
 'positive_observed':sorted(pos&set(idx)),'negative_observed':sorted(neg&set(idx)),
 'removed_role_name_stems':sorted((pos|neg)&role_stems),'topic_terms':topic_terms}
(DATA/'wordnet_word_lists.json').write_text(json.dumps(lex_out,indent=2)+'\n')

N=plan['n_random'];rng=np.random.default_rng(plan['random_seed'])
# Match the number of observed lexicon stems in each log2 document-frequency bin.
bins=np.floor(np.log2(df)).astype(int)
posobs=pos&set(idx);negobs=neg&set(idx)
spec={sgn:Counter(int(bins[idx[s]]) for s in ss) for sgn,ss in [(1,posobs),(-1,negobs)]}
pool={b:np.array([i for i,s in enumerate(all_stems) if s in content_stems and s not in pos|neg and bins[i]==b]) for b in set(bins)}
for b in set(spec[1])|set(spec[-1]):
    assert len(pool[b])>=spec[1][b]+spec[-1][b],(b,len(pool[b]),spec[1][b]+spec[-1][b])
random_scores=np.zeros((N,len(names)))
for j in range(N):
    for b in set(spec[1])|set(spec[-1]):
        np_,nn=spec[1][b],spec[-1][b]
        picks=rng.choice(pool[b],np_+nn,replace=False)
        random_scores[j]+=C[:,picks[:np_]].sum(1)-C[:,picks[np_:]].sum(1)
random_scores=100*random_scores/wc[None,:]
random_ranks=rankdata(random_scores,axis=1)
random_ranks-=random_ranks.mean(1,keepdims=True)
random_ranks/=np.linalg.norm(random_ranks,axis=1,keepdims=True)
boot_indices=rng.integers(0,275,(plan['n_bootstrap'],275))
perm_indices=np.array([rng.permutation(275) for _ in range(N)])

def unit(x):return x/np.linalg.norm(x)
def pc1(X):
    A=X-X.mean(0);v,u=np.linalg.eigh(A@A.T)
    return unit(u[:,-1]@A),float(v[-1]/v.sum())
def corr(x,y):return float(spearmanr(x,y).statistic)
def ci_rho(x,y):
    a=rankdata(x[boot_indices],axis=1);b=rankdata(y[boot_indices],axis=1)
    a-=a.mean(1,keepdims=True);b-=b.mean(1,keepdims=True)
    v=(a*b).sum(1)/np.sqrt((a*a).sum(1)*(b*b).sum(1))
    return np.nanquantile(v,[.025,.975]).tolist()
def partial_rho(x,y):
    ctrl=np.c_[np.ones(275),rankdata(Z,axis=0)]
    a=rankdata(x);b=rankdata(y)
    a-=ctrl@np.linalg.lstsq(ctrl,a,rcond=None)[0]
    b-=ctrl@np.linalg.lstsq(ctrl,b,rcond=None)[0]
    return float(unit(a)@unit(b))
def cv(X,y):
    vals=[]
    for seed in range(20):
        preds=np.zeros(len(y))
        for tr,te in KFold(5,shuffle=True,random_state=plan['random_seed']+seed).split(y):
            mu=X[tr].mean(0);sd=X[tr].std(0);sd[sd==0]=1
            a=np.c_[np.ones(len(tr)),(X[tr]-mu)/sd]
            b=np.c_[np.ones(len(te)),(X[te]-mu)/sd]
            preds[te]=b@np.linalg.lstsq(a,y[tr],rcond=None)[0]
        vals.append(float(r2_score(y,preds)))
    return {'mean':float(np.mean(vals)),'repeat_values':vals}

groups=plan['roles']; selected=groups['expository']+groups['creative']
assert len(set(selected))==40 and all(x in names for x in selected)
si=[names.index(n) for n in selected];rest=[i for i,n in enumerate(names) if n not in selected]
W=np.zeros((N,40));BW=np.zeros((N,40))
for j in range(N):
    ids=rng.permutation(40);W[j,ids[:20]]=1/20;W[j,ids[20:]]=-1/20
    BW[j,:20]=np.bincount(rng.integers(0,20,20),minlength=20)/20
    BW[j,20:]=-np.bincount(rng.integers(0,20,20),minlength=20)/20
original=json.loads((DATA/'original_word_lists.json').read_text())
rxp=re.compile(r'\b(?:'+'|'.join(original['prompt_features']['expository_patterns'])+r')\b',re.I)
rxn=re.compile(r'\b(?:'+'|'.join(original['prompt_features']['expressive_patterns'])+r')\b',re.I)
oldscore=np.array([100*(len(rxp.findall(' '.join(prompts[n])))-len(rxn.findall(' '.join(prompts[n]))))/len(re.findall(r"\b\w+\b",' '.join(prompts[n]))) for n in names])

results={'metadata':{'plan_sha256':hashlib.sha256((DATA/'role_analysis_plan.json').read_bytes()).hexdigest(),'n_roles':275,'n_prompts':sum(len(prompts[n]) for n in names),'observed_positive_stems':len(posobs),'observed_negative_stems':len(negobs),'random_replicates':N,'random_matching_bins':{str(k):dict(v) for k,v in spec.items()}},'models':{}}
export={n:{'role':n,'wordnet_register_score':float(primary[i]),'wordnet_score_without_role_names':float(masked[i]),'instruction_words':int(wc[i]),'group':'expository' if n in groups['expository'] else 'creative' if n in groups['creative'] else 'other',**{f'topic_{k}':float(v[i]) for k,v in topic_scores.items()}} for i,n in enumerate(names)}
for model,layer in plan['models'].items():
    d=np.load(DATA/f'{model}.npz');X=np.stack([d[n] for n in names]).astype(float)
    axis=unit(d['assistant_axis']);p,vf=pc1(X)
    if p@axis<0:p=-p
    y=(X-X.mean(0))@p;az=(X-X.mean(0))@axis
    yunit=unit(rankdata(y)-138)
    observed=corr(primary,y);null=random_ranks@yunit
    pr=rankdata(primary);pr=unit(pr-pr.mean());perms=pr[perm_indices]@yunit
    tcor={k:corr(v,y) for k,v in topic_scores.items()}
    pairs={f'{a} minus {b}':corr(topic_scores[a]-topic_scores[b],y) for a,b in itertools.combinations(topic_scores,2)}
    Xg=X[si];Xg=Xg-Xg.mean(0);G=Xg@Xg.T
    delta=X[si[:20]].mean(0)-X[si[20:]].mean(0);du=unit(delta)
    def cos_many(w):return (w@(Xg@axis))/np.sqrt(np.einsum('ij,jk,ik->i',w,G,w))
    nullcos=cos_many(W);bootcos=cos_many(BW)
    loo=[]
    for j in range(40):
        ai=[i for k,i in enumerate(si[:20]) if k!=j];bi=[i for k,i in enumerate(si[20:]) if k+20!=j]
        loo.append(float(unit(X[ai].mean(0)-X[bi].mean(0))@axis))
    hp,hvf=pc1(X[rest]);hp*=1 if hp@axis>=0 else -1
    m={
      'layer':layer,'axis_pc1_cosine':float(axis@p),'pc1_variance_fraction':vf,
      'balanced_role_contrast':{'axis_cosine':float(du@axis),'pc1_cosine':float(du@p),'heldout_235_pc1_cosine':float(du@hp),'bootstrap_95':np.quantile(bootcos,[.025,.975]).tolist(),'leave_one_out_range':[min(loo),max(loo)],'axis_rank_auc':float(roc_auc_score([1]*20+[0]*20,az[si])),'strict_separation':bool(min(az[si[:20]])>max(az[si[20:]])),'label_null_abs_q95':float(np.quantile(abs(nullcos),.95)),'label_null_p_abs':float((1+(abs(nullcos)>=abs(du@axis)).sum())/(N+1))},
      'keyword':{'spearman_pc1':observed,'bootstrap_95':ci_rho(primary,y),'spearman_axis':corr(primary,az),'original_custom_lexicon_rho':corr(oldscore,y),'seed_only_rho':corr(seed_score,y),'without_role_names_rho':corr(masked,y),'leave_seed_out_rhos':{k:corr(v,y) for k,v in leave_seed.items()},'matched_null_abs_median':float(np.median(abs(null))),'matched_null_abs_q95':float(np.quantile(abs(null),.95)),'matched_null_abs_q99':float(np.quantile(abs(null),.99)),'matched_null_p_abs':float((1+(abs(null)>=abs(observed)).sum())/(N+1)),'shuffle_null_abs_q95':float(np.quantile(abs(perms),.95)),'shuffle_null_p_abs':float((1+(abs(perms)>=abs(observed)).sum())/(N+1)),'topic_rhos':tcor,'topic_difference_rhos':pairs,'partial_rho_topics_and_length':partial_rho(primary,y),'cv_topics_length':cv(Z,y),'cv_topics_length_and_register':cv(np.c_[Z,primary],y)}
    }
    results['models'][model]=m
    for i,n in enumerate(names):export[n][model+'_pc1']=float(y[i]);export[n][model+'_axis']=float(az[i])
    np.savez_compressed(DATA/(model+'_nulls.npz'),keyword_matched=null,keyword_shuffled=perms,contrast_labels=nullcos,contrast_bootstrap=bootcos)
    print(model,'cos',round(m['balanced_role_contrast']['axis_cosine'],6),'rho',round(observed,6),'null95',round(m['keyword']['matched_null_abs_q95'],6),'partial',round(m['keyword']['partial_rho_topics_and_length'],6),flush=True)
(DATA/'role_analysis_results.json').write_text(json.dumps(results,indent=2)+'\n')
with (DATA/'role_scores.csv').open('w') as f:
    w=csv.DictWriter(f,fieldnames=list(next(iter(export.values())).keys()));w.writeheader();w.writerows(export.values())
print('Results saved; no vocabulary or groups adjusted after seeing outcomes.')
