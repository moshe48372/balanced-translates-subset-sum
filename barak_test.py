#!/usr/bin/env python3
"""Independent small-case implementation of Barak (12 Dec 2026) core algorithm.
Implements Lemma 1 three-prime modulus exactly (ternary enumeration, small m),
Lemma 2 MWU balanced translates in float with early stopping, rotation choice,
left/right records and join. Compares against brute force.
"""
import itertools, math, random
from fractions import Fraction
import numpy as np

def primes_first(k):
    ps=[]; x=2
    while len(ps)<k:
        if all(x%p for p in ps if p*p<=x): ps.append(x)
        x+=1
    return ps

def ternary(m):
    return itertools.product((-1,0,1), repeat=m)

def lemma1(wM):
    m=len(wM); N=2**m
    D=len({sum(w for w,b in zip(wM,mask) if b) for mask in itertools.product((0,1),repeat=m)})
    K=2**math.ceil(m/3)
    H=max(1,(sum(abs(w) for w in wM)).bit_length())
    J=1
    while J<2*H*K: J*=2
    primes=primes_first(J+2)
    # ternary data
    data=[]
    for e in ternary(m):
        de=sum(ei*wi for ei,wi in zip(e,wM))
        ce=2**(m-sum(1 for ei in e if ei!=0))
        data.append((de,ce))
    def P(q):
        U=sum(1 for de,ce in data if de!=0 and de%q==0)
        V=sum(ce for de,ce in data if de!=0 and de%q==0)
        return Fraction(U,3**m)+Fraction(V,4**m),U,V
    q=1; used=[]
    for stage in range(2):
        cand=[p for p in primes if p not in used][:J]
        best=min(cand,key=lambda p:P(q*p)[0])
        used.append(best); q*=best
    q0=q
    _,U0,V0=P(q0)
    records=[(abs(de),ce) for de,ce in data if de!=0 and de%q0==0]
    remaining=[p for p in primes if p not in used]
    assert len(remaining)==J, (len(remaining),J)
    T=remaining[:]
    def G(pool):
        prod=1
        for p in pool: prod*=p
        return sum(c*int(math.log2(math.gcd(d,prod))) if math.gcd(d,prod)>1 else 0 for d,c in records)
    while len(T)>1:
        h=len(T)//2
        T=T[:h] if G(T[:h])<=G(T[h:]) else T[h:]
    p=T[0]; q=q0*p
    _,U,V=P(q)
    # support size s
    sums={sum(w for w,b in zip(wM,mask) if b) for mask in itertools.product((0,1),repeat=m)}
    s=len({x%q for x in sums})
    assert s*(D+N)>=D*D, (s,D,N,q)
    assert V<=N, (V,N)
    return q,s,D,N

def lemma2(wM,q):
    m=len(wM); N=2**m
    # representatives per residue
    rep={}
    for mask in itertools.product((0,1),repeat=m):
        val=sum(w for w,b in zip(wM,mask) if b)
        rep.setdefault(val%q,mask)
    S=sorted(rep); s=len(S); Sset=set(S)
    T=sum(wM)
    X={}; b={}
    for v in S:
        x1=rep[v]; x2=tuple(1-bit for bit in rep[(T-v)%q])
        X[v]=(x1,x2)
        b[v]=np.array([x1[i]+x2[i]-1 for i in range(m)],dtype=float)
    # MWU float, early stop
    P=2*m*q
    B0=8*m*m*math.ceil(q/s)
    W0=4*P*B0
    # weights[a,i,e] e=0 for -1,1 for +1
    W=np.full((q,m,2),float(W0))
    k=4*m*m
    # multiplier arrays f[i,e,v] for v in Z_q, 1 if v not in S
    f=np.ones((m,2,q))
    for v in S:
        for i in range(m):
            for ei,e in enumerate((-1,1)):
                f[i,ei,v]=k/(k+1-m*e*b[v][i])
    Y=[]
    hit_count=np.zeros(q,int); hit_bsum=np.zeros((q,m))
    max_steps=B0*((4*P).bit_length()+1)
    steps=0
    # FFT of reversed f for cyclic convolution score[y]=sum_a W[a] f[y-a]
    # convolution c = W (*) f_rev where f_rev[t]=f[-t]; c[y]=sum_a W[a] f[y-a]
    fstack=np.stack([f[i,ei] for i in range(m) for ei in range(2)])
    Ff=np.fft.rfft(fstack,axis=1)  # cyclic convolution W*f gives score[y]=sum_a W[a]f[y-a]
    for step in range(max_steps):
        steps+=1
        Wflat=W.reshape(q,m*2).T  # (2m,q) over a
        conv=np.fft.irfft(np.fft.rfft(Wflat,axis=1)*Ff,axis=1)
        score=conv.sum(axis=0)
        y=int(np.argmin(score)); Y.append(y)
        # update weights: for each a, v=y-a
        idx=(y-np.arange(q))%q
        mult=f[:,:,idx]  # (m,2,q) over a
        W=np.ceil(W*mult.transpose(2,0,1))
        # hit tracking per shift a: v=y-a in S
        for a in range(q):
            v=(y-a)%q
            if v in Sset:
                hit_count[a]+=1; hit_bsum[a]+=b[v]
        if step%20==0 or step==max_steps-1:
            if np.all(hit_count>0):
                bar=np.abs(hit_bsum/hit_count[:,None]).sum(axis=1)
                if np.all(bar<1): break
    Yset=sorted(set(Y))
    # verify coverage property directly
    for a in range(q):
        for z in itertools.product((0,1),repeat=m):
            ok=False
            for y in Yset:
                v=(y-a)%q
                if v in X and any(sum(abs(z[i]-x[i]) for i in range(m))<=m//2 for x in X[v]):
                    ok=True;break
            assert ok,(a,z,Yset)
    return Yset,X,s,steps

def solve_barak(w,t):
    n=len(w); m=(2*n)//5
    if m==0:
        for mask in itertools.product((0,1),repeat=n):
            if sum(wi for wi,b in zip(w,mask) if b)==t: return mask
        return None
    M,A,B=w[:m],w[m:2*m],w[2*m:]
    q,s,D,N=lemma1(M)
    if q>512:
        # paper's shortcut: accept any q=O*(N) passing s(D+N)>=D^2 (keeps MWU feasible in tests)
        sums={sum(wi for wi,b in zip(M,mask) if b) for mask in itertools.product((0,1),repeat=m)}
        best=None
        for qq in range(1,16*N+1):
            ss=len({x%qq for x in sums})
            if ss*(D+N)>=D*D and (best is None or qq/ss<best[0]/best[1]):
                best=(qq,ss)
        assert best is not None,(w,q,D,N)
        q,s=best
    Y,X,_,_=lemma2(M,q)
    # A sums with witness
    Asums={}
    for mask in itertools.product((0,1),repeat=m):
        Asums.setdefault(sum(wi for wi,b in zip(A,mask) if b),mask)
    # right records brute (small): d ternary support<=m/2, bmask
    rights=[]
    for d in ternary(m):
        if sum(1 for x in d if x!=0)>m//2: continue
        for bmask in itertools.product((0,1),repeat=len(B)):
            v=sum(di*wi for di,wi in zip(d,M))+sum(wi for wi,bb in zip(B,bmask) if bb)
            rights.append((d,bmask,v))
    # choose rotation minimizing retained
    best=None
    for c in range(q):
        Yp={(y+c)%q for y in Y}
        ret=[r for r in rights if (t-r[2])%q in Yp]
        if best is None or len(ret)<len(best[1]): best=(c,ret,Yp)
    c,ret,Yp=best
    # left records by key
    left={}
    for a,amask in Asums.items():
        for y in Yp:
            v=(y-a)%q
            if v in X:
                for x in X[v]:
                    left.setdefault(sum(xi*wi for xi,wi in zip(x,M))+a,[]).append((x,amask))
    for d,bmask,v in ret:
        for x,amask in left.get(t-v,[]):
            z=tuple(x[i]+d[i] for i in range(m))
            if all(zb in (0,1) for zb in z):
                mask=z+amask+bmask
                assert sum(wi for wi,bb in zip(w,mask) if bb)==t
                return mask
    return None

def brute(w,t):
    for mask in itertools.product((0,1),repeat=len(w)):
        if sum(wi for wi,b in zip(w,mask) if b)==t: return mask
    return None

def appendix_check():
    mu,alpha,h=0.499,0.49636422,0.0000098
    lam,rho=0.007276,0.4926841
    rows={
      'few distinct':(1-h)/2,
      'setup':mu+3*h,
      'left lookup':alpha+2*h,
      'right lookup':max(0.8*mu,(1-alpha+mu/2)/2)+2*h,
      'PM words':alpha+lam*mu,
      'PM queries':1-alpha-mu/2+h+rho*mu,
    }
    for k,v in rows.items(): print(k,round(v,10))
    assert max(rows.values())<=0.4999951+1e-12
    # W bound numeric check main text
    for m in range(1,60):
        W=sum(math.comb(m,j)*2**j for j in range(m//2+1))
        assert W<=2**(3*m/2+1), (m,W)
    print('appendix exponents OK; W partial-sum bound OK')

if __name__=='__main__':
    appendix_check()
    rng=random.Random(20261229)
    cases=0
    # exhaustive small weights n<=7 over {-1,0,1} sampled targets
    for n in range(0,8):
        for w in itertools.product((-1,0,1),repeat=n):
            for t in (-2,0,1,3):
                got=solve_barak(list(w),t); exp=brute(list(w),t)
                assert (got is None)==(exp is None),(w,t,got,exp)
                cases+=1
    print('exhaustive {-1,0,1} n<=7 cases',cases)
    cases=0
    for trial in range(300):
        n=rng.randint(5,15)
        mode=trial%3
        if mode==0: w=[rng.randint(-20,20) for _ in range(n)]
        elif mode==1: w=[rng.choice([0,1,2,4,8,-1,-2]) for _ in range(n)]  # many collisions
        else: w=[rng.randint(-2**12,2**12) for _ in range(n)]  # distinct-ish
        t=rng.randint(-30,30) if mode!=2 else rng.randint(-5000,5000)
        got=solve_barak(w,t); exp=brute(w,t)
        assert (got is None)==(exp is None),(w,t,got,exp)
        cases+=1
    print('random/adversarial cases',cases)
    print('ALL TESTS PASSED')
