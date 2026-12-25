"""python3 jobs.py CYCLES "SEEDS" NAME=SPEC ...   SPEC  s,H1xH2,lr[,k=v...] for our network, r,H1xH2,lr[,k=v...] for a rigid one"""
import sys
G=dict(borrow=1,copy=1,npc='del',tau=.1,grow=1,gh=18,draft=2,grace=5,ghost=3000,gain=.7,gstep=1.5,ghid=-.618,gfast=.5,fill=1); Q=dict(gain=.5,gstep=1.5,ghid=-.3,gfast=.5)
for s in sys.argv[2].split():
    for a in sys.argv[3:]:
        n,spec=a.split('=',1); t,H,lr,*kv=spec.split(','); o=dict(G if t=='s' else Q); o.update(x.split('=') for x in kv)
        o={k:v for k,v in o.items() if v!='off'}
        print(n,f"{'neuron' if t=='s' else 'dense_gate'}:{H}:{lr}:{s}:recall=1:stream=mix:cycles={sys.argv[1]}:"+':'.join(f'{k}={v}' for k,v in o.items()))
