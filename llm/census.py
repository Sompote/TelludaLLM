import re,sys,glob,collections,os
SUP=set("abs add and atom bar barrier bfe bra brev brkpt call clz cnot copysign cos ctaid cvt cvta dec div eq equ ex2 exch exit fma gridid gt gtu inc ld lg2 lt ltu mad max membar min mov mul mul24 neg nop not or pmevent popc prefetch prefetchu rcp rem ret rsqrt selp setp shl shr sin sqrt st sub tanh testp trap xor".split())
base=collections.Counter(); full=collections.Counter(); files=collections.defaultdict(set); kern=0
feat=collections.Counter()
for p in sorted(glob.glob(sys.argv[1]+'/*.ptx')):
    fn=os.path.basename(p)[:-4]
    for line in open(p):
        s=line.strip()
        if s.startswith('.visible .entry') or s.startswith('.entry'): kern+=1
        if re.match(r'\.param \.align \d+ \.b8',s) or re.search(r'\.param \.align \d+ \.b8 \S+\[\d+\]',s): feat['struct byval param']+=1
        if s.startswith('.func') or s.startswith('.visible .func'): feat['.func (non-inlined fn)']+=1
        if '.local' in s and s.startswith('.local'): feat['.local arrays']+=1
        if s.startswith('.extern .shared'): feat['dynamic shared']+=1
        if s.startswith('.global') and not s.startswith('.global .'): pass
        if re.match(r'\.(global|const) ',s): feat['module globals/const']+=1
        if not s or s[0] in '.{}/' or s.endswith(':') or s.startswith('//'): continue
        s=re.sub(r'^@!?%\w+\s+','',s)
        op=s.split()[0].rstrip(';')
        b=op.split('.')[0]
        base[b]+=1; full[op]+=1
        if b not in SUP: files[b].add(fn)
print('ptx files',len(glob.glob(sys.argv[1]+'/*.ptx')),'kernels',kern,'instructions',sum(base.values()))
print('\nUNSUPPORTED base opcodes (count, #files, example forms):')
for b,c in base.most_common():
    if b in SUP: continue
    forms=sorted({o for o in full if o.split('.')[0]==b},key=lambda o:-full[o])[:6]
    print(f'  {b:10} {c:8} {len(files[b]):4}  {" ".join(forms)}')
print('\nf16/bf16/f16x2 typed instructions:', sum(c for o,c in full.items() if re.search(r'\.(f16|f16x2|bf16|bf16x2)\b',o)))
print('sample:', sorted([o for o in full if re.search(r'\.(f16|f16x2|bf16|bf16x2)\b',o)],key=lambda o:-full[o])[:15])
print('\nfeatures:',dict(feat))
