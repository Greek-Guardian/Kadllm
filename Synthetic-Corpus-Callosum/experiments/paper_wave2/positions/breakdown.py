import gzip,json,regex as re,unicodedata as u,collections as c,bisect,csv
from pathlib import Path
C=c.defaultdict(c.Counter);tops=c.defaultdict(c.Counter);names=c.Counter()
def kind(s):
    if not s.strip():return '空白'
    s=s.strip()
    if s.isdecimal():return '数字'
    for k,p in [('汉字','Han'),('拉丁','Latin'),('假名','Hiragana|Katakana'),('韩文','Hangul'),('西里尔','Cyrillic'),('阿拉伯','Arabic')]:
        if re.fullmatch('(?:'+'|'.join(r'\p{'+x+'}' for x in p.split('|'))+')+',s):return k
    if re.fullmatch(r'[\p{P}\p{S}]+',s):return '标点符号'
    if any(x.isalpha() for x in s) and all(x.isalpha() for x in s):return '其他文字'
    return '混合'
def add(k,w,u,b,t):
    C[k].update(n=1,other=u,changed=b)
    if u:tops[k][t]+=1
zh='中国 美國 美国 英国 英國 中國 法国 德国 日本 韩国 加拿大 巴西 俄罗斯 印度 意大利 澳大利亚 台湾 臺灣 香港 北京 上海 南京 广东 深圳 重庆 四川 湖北 湖南 新疆 浙江 江苏 陕西 青海 河北 河南 山东 广州 杭州 天津 西安 清华大学 北京大学 中国人民大学 台北 台南市 新北市 青神县 武汉 联合国 中华人民共和国 中国共产党 毛泽东 习近平 邓小平 孔子 孙中山 蒋介石'.split()
for w,(line,tags) in enumerate(zip(gzip.open('relayrows1842.gz'),open('relaytags1842'),strict=True)):
    (src,i),text,lens,bad,changed,eos=json.loads(line)
    raw=text.encode();assert len(raw)==sum(lens)
    starts=[0]
    for x in text:starts.append(starts[-1]+len(x.encode()))
    ents=[]
    for a,b,k in json.loads(tags):
        name=raw[a:b].decode()
        if re.search('[A-Za-z]',name) and name not in ['Mr','Dr','Mrs','Ms','St','Sir','Miss'] and len(name)>=2:ents.append((a,b,['人名','地名','机构'][k],name))
    for m in re.finditer('|'.join(sorted(zh,key=len,reverse=True)),text):
        ents.append((starts[m.start()],starts[m.end()],'中词表',m.group()))
    off=0;endmap={};prev=None
    tail=set(sorted(set(range(len(lens)))-set(eos)-set(bad))[-16:])
    for j,n in enumerate(lens):
        a=off;off+=n
        if j in eos:prev=None;continue
        l=bisect.bisect_right(starts,a)-1;r=bisect.bisect_left(starts,off)
        t=text[l:r];k=kind(t);f=int(j in bad);g=int(j in changed)
        endmap[off]=f
        if j in tail:add('A中/'+k,w,f,g,t)
        if prev is not None:
            pk,pf,pt,pj=prev
            add('预测/'+k,w,pf,0,t)
            if pj in tail:add('A预测/'+k,w,pf,0,t)
            if pk=='标点符号':add('标点后/'+k,w,pf,0,pt)
            if pk=='数字' and k=='数字':add('预测/连续数字后续',w,pf,0,t)
        prev=(k,f,t,j)
        if k=='标点符号' and t.strip() in ['，','。','.',',',':','=', '+','-','_','(',')','[',']',"'"] :add('单符号/'+t.strip(),w,f,g,t)
        ks=['全部','主/'+k,'语料/'+src]
        if a!=starts[l] or off!=starts[r]:ks+=['碎片','碎片/'+k]
        if k=='标点符号':ks+=['符号/'+('ASCII' if t.strip().isascii() else '非ASCII')]
        if k=='数字':
            x=l
            while x>0 and text[x-1].isdecimal():x-=1
            y=r
            while y<len(text) and text[y].isdecimal():y+=1
            z=y-x
            ks+=['数字末位' if r==y else '数字非末位','位数/'+str(min(5,z)), '位次/'+str(min(5,z))+'-'+str(min(6,r-x))]
        if k in ('拉丁','汉字'):
            hit=[e for e in ents if a<e[1] and off>e[0]]
            if hit:
                ks+=['实体/'+hit[0][2],'命中/'+k]
                names[hit[0][3]]+=1
            else:ks+=['未命中/'+k]
        for key in ks:add(key,w,f,g,t)
    for a,b,k,name in ents:
        if b in endmap:add('实体末端/'+k,w,endmap[b],0,name)
        else:add('无独立末端/'+k,w,0,0,name)
assert C['全部']['other']==7193 and C['全部']['n']==130909
with open('breakdown.csv','w',encoding='utf-8-sig') as out:
 wr=csv.writer(out);wr.writerow(['分组','位置','非稳定','非稳定率%','非稳定构成%','其中共同末端重分词改变','非稳定高频示例'])
 for k,x in sorted(C.items()):
    n,h=x['n'],x['other']
    wr.writerow([k,n,'' if k.startswith('无独立') else h,'' if k.startswith('无独立') else round(100*h/n,3),round(100*h/7193,3) if k.startswith(('主/','语料/')) else '',x['changed'] if not k.startswith(('实体末端','无独立','预测/','标点后/','A预测/')) else '',str(tops[k].most_common(8))])
    print(k,n,h,round(100*h/n,2),x['changed'],tops[k].most_common(3) if k.startswith('主/') else '')
