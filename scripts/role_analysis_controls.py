"""Additional controls for the original custom keyword score, without revising it.
Added after the new WordNet result was seen. This is explicitly exploratory.
"""
from pathlib import Path
import json,re,csv
from collections import Counter
import numpy as np
from scipy.stats import rankdata,spearmanr
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from sklearn.model_selection import KFold
from sklearn.metrics import r2_score
import nltk
from nltk.corpus import wordnet as wn
from nltk.stem import PorterStemmer
D=Path(__file__).resolve().parent.parent/'data'
nltk.download('wordnet',quiet=True)
protocol={'status':'Exploratory control extension, added after observing the frozen WordNet follow-up. Original custom vocabulary unchanged. No optimization of new vocabulary.',
 'nulls':['5000 random assignments of original keyword families to positive/negative sides, preserving side sizes and actual family frequency vectors','5000 random content-stem lists matched to active keyword-family counts and log2 role-document-frequency bins, keeping positive/negative counts per bin'],
 'other':['Exact reproduction of original score','remove exact role-name words, retaining denominator','partial Spearman controlling the same eight fixed topic scores and log length','20 repeats of 5-fold OLS cross-validation with and without original score'],
 'limitation':'Random stem controls match prevalence but not regex-family morphology or meaning. Null comparisons do not account for prior knowledge of the hypothesis or earlier vocabulary choices.'}
plan=json.loads((D/'original_word_lists.json').read_text());P=json.loads((D/'role_instructions.json').read_text())
records=list(csv.DictReader((D/'role_scores.csv').open()));names=[r['role'] for r in records]
texts=[' '.join(P[n]) for n in names];tokens=[re.findall(r'\b\w+\b',t.lower()) for t in texts];wc=np.array(list(map(len,tokens)))
a=plan['prompt_features']['expository_patterns'];b=plan['prompt_features']['expressive_patterns']
def family_counts(patterns,texts):
 rx=re.compile(r'\b(?:'+'|'.join(f'(?P<f{i}>{p})' for i,p in enumerate(patterns))+r')\b',re.I)
 C=np.zeros((len(texts),len(patterns)))
 for j,t in enumerate(texts):
  for m in rx.finditer(t):C[j,int(m.lastgroup[1:])]+=1
 return C
C=np.c_[family_counts(a,texts),family_counts(b,texts)];F=100*C/wc[:,None]
score=100*(C[:,:len(a)].sum(1)-C[:,len(a):].sum(1))/wc
role_words={w for n in names for w in n.split('_')}
maskedtexts=[' '.join(w for w in t if w not in role_words) for t in tokens]
MC=np.c_[family_counts(a,maskedtexts),family_counts(b,maskedtexts)]
masked=100*(MC[:,:len(a)].sum(1)-MC[:,len(a):].sum(1))/wc
stemmer=PorterStemmer();stem=stemmer.stem
stems=sorted({stem(w) for t in tokens for w in t if re.fullmatch('[a-z]+',w) and w not in ENGLISH_STOP_WORDS and wn.synsets(w)})
TC=[Counter(stem(w) for w in t) for t in tokens]
V=np.array([[c[s] for s in stems] for c in TC],float);VF=100*V/wc[:,None]
combined=re.compile(r'\b(?:'+'|'.join(a+b)+r')\b',re.I)
excluded={stem(w) for t in texts for m in combined.finditer(t) for w in re.findall('[a-z]+',m.group().lower())}
freq=(C>0).sum(0);vfreq=(V>0).sum(0)
bins=np.floor(np.log2(np.maximum(freq,1))).astype(int);vbins=np.floor(np.log2(vfreq)).astype(int)
spec={1:Counter(bins[i] for i in range(len(a)) if freq[i]>0),-1:Counter(bins[i] for i in range(len(a),C.shape[1]) if freq[i]>0)}
pool={k:np.array([i for i,s in enumerate(stems) if vbins[i]==k and s not in excluded]) for k in set(vbins)}
N=5000;rng=np.random.default_rng(20261207);matched=np.zeros((N,275));signed=np.zeros((N,275))
for j in range(N):
 for k in set(spec[1])|set(spec[-1]):
  np_,nn=spec[1][k],spec[-1][k]
  assert len(pool[k])>=np_+nn
  ids=rng.choice(pool[k],np_+nn,replace=False)
  matched[j]+=V[:,ids[:np_]].sum(1)-V[:,ids[np_:]].sum(1)
 ids=rng.permutation(F.shape[1]);signed[j]=100*(C[:,ids[:len(a)]].sum(1)-C[:,ids[len(a):]].sum(1))/wc
def normrank(x,axis=-1):
 v=rankdata(x,axis=axis);v-=v.mean(axis,keepdims=True);return v/np.linalg.norm(v,axis=axis,keepdims=True)
matched=normrank(100*matched/wc[None,:]);signed=normrank(signed)
topiccols=[k for k in records[0] if k.startswith('topic_')]
Z=np.array([[np.log(float(r['instruction_words']))]+[float(r[k]) for k in topiccols] for r in records])
def cv(X,y):
 vals=[]
 for seed in range(20):
  pred=np.zeros(275)
  for tr,te in KFold(5,shuffle=True,random_state=20261206+seed).split(y):
   mu=X[tr].mean(0);sd=X[tr].std(0);sd[sd==0]=1
   pred[te]=np.c_[np.ones(len(te)),(X[te]-mu)/sd]@np.linalg.lstsq(np.c_[np.ones(len(tr)),(X[tr]-mu)/sd],y[tr],rcond=None)[0]
  vals.append(r2_score(y,pred))
 return float(np.mean(vals))
out={'protocol':protocol,'models':{}}
for model in plan['models']:
 y=np.array([float(r[model+'_pc1']) for r in records]);yr=normrank(y);rho=float(spearmanr(score,y).statistic)
 mnull=matched@yr;snull=signed@yr
 ctrl=np.c_[np.ones(275),rankdata(Z,axis=0)]
 xr=rankdata(score);yy=rankdata(y)
 xr-=ctrl@np.linalg.lstsq(ctrl,xr,rcond=None)[0];yy-=ctrl@np.linalg.lstsq(ctrl,yy,rcond=None)[0]
 res={'rho':rho,'role_names_removed_rho':float(spearmanr(masked,y).statistic),'matched_abs_q95':float(np.quantile(abs(mnull),.95)),'matched_p_abs':float((1+(abs(mnull)>=abs(rho)).sum())/(N+1)),'sign_shuffle_abs_q95':float(np.quantile(abs(snull),.95)),'sign_shuffle_p_abs':float((1+(abs(snull)>=abs(rho)).sum())/(N+1)),'partial_rho_topics_length':float(xr@yy/np.linalg.norm(xr)/np.linalg.norm(yy)),'cv_topics_length':cv(Z,y),'cv_topics_length_custom':cv(np.c_[Z,score],y)}
 out['models'][model]=res;print(model,res,flush=True)
 np.savez_compressed(D/(model+'_custom_nulls.npz'),matched=mnull,sign_shuffle=snull)
(D/'role_analysis_controls_results.json').write_text(json.dumps(out,indent=2)+'\n')
