import csv, io, re, zipfile, hashlib, random, json, urllib.request
from collections import Counter,defaultdict
from pathlib import Path
BASE='https://www.kaggle.com/api/v1/datasets/download/'
GENRES={'rusrock':'Рок','ruspop':'Поп','rusrap':'Рэп','shanson':'Шансон'}

def clean(text):
    text=re.sub(r'\[[^\]]*\]|https?://\S+', ' ',text.lower())
    return ' '.join(re.findall('[а-я]+',text.replace('ё','е')))

def key(s):
    return ' '.join(s.lower().replace('ё','е').split())

def source(path,url,digest):
    path=Path(path)
    if not path.exists():
        urllib.request.urlretrieve(BASE+url,path)
    with path.open('rb') as f:
        if hashlib.file_digest(f,'sha256').hexdigest()!=digest:
            raise ValueError('Проверьте версию архива '+str(path))
    return zipfile.ZipFile(path)

def songs(path):
    with zipfile.ZipFile(path) as z:
        yield from csv.DictReader(io.TextIOWrapper(z.open('genius_ru_songs_70.csv'),encoding='utf8'))

def prepare(ya='ya.zip',ru='ru.zip'):
    with source(ya,'timofeiiukhnov/300k-yandex-music-artists','e2009875819f27046ca3c137d2644c3b543ea3577d1d25b5d855ef5f425e2f58') as z:
        artists=json.loads(z.read('yandex_music_artists.json'))
    source(ru,'anastasiadrozhzhina/ru-songs-1970-2023','d8851654ba2ca0c3785cca6a2608975cbdc73a7f30e9b0262fbf04164d112704').close()
    freq=Counter(key(a.get('name') or '') for a in artists)
    lookup={}
    for a in artists:
        k=key(a.get('name') or '')
        genres=set(a.get('genres') or []) & GENRES.keys()
        if k and freq[k]==1 and len(genres)==1 and not a.get('various'):
            lookup[k]=(a['id'],GENRES[genres.pop()],a['name'])
    print('Карточки',len(artists),'Пригодны',len(lookup))
    del artists
    # В artist иногда сохранился только псевдоним в скобках.
    # Восстанавливаем имя только при полном совпадении псевдонима.
    aliases=defaultdict(set)
    for r in songs(ru):
        a=key(r['artist'])
        if a.startswith('(') and a.endswith(')'):
            for name in re.findall('"([^"]+)"',r['features']):
                name=key(name)
                if name.endswith(' '+a):
                    aliases[a].add(name[:-len(a)].strip())
    discard=Counter()
    seen=set()
    ids=set()
    rows=defaultdict(list)
    audit={}
    for r in songs(ru):
        a=key(r['artist'])
        if not a or not r['lyrics'].strip() or not r['id']:
            discard['пропуски']+=1
            continue
        if a.startswith('(') and a.endswith(')'):
            if len(aliases[a])!=1:
                discard['неоднозначный или пустой псевдоним']+=1
                continue
            a=next(iter(aliases[a]))
        if a not in lookup:
            discard['нет однозначного жанра или имени']+=1
            continue
        uid,g,name=lookup[a]
        t=clean(r['lyrics'])
        n=t.count(' ')+1
        if not 30<=n<=1500 or len(t)-n+1<0.7*sum(map(str.isalpha,r['lyrics'])):
            discard['длина или язык']+=1
            continue
        h=hashlib.sha256(t.encode()).digest()
        if h in seen or r['id'] in ids:
            discard['повтор текста или ID']+=1
            continue
        seen.add(h)
        ids.add(r['id'])
        rows[uid].append([r['id'],uid,g,t])
        audit[uid]=(name,g)
    groups=defaultdict(list)
    for uid in sorted(rows):
        groups[audit[uid][1]].append(uid)
    print(discard)
    print({k:len(v) for k,v in groups.items()})
    print([(audit[u][0],len(rows[u])) for u in groups['Шансон']][:50])
    rng=random.Random(42)
    assignments={}
    for u in sorted(rows):
        if len(rows[u])>30:
            discard['лимит']+=len(rows[u])-30
            rows[u]=rng.sample(rows[u],30)
    print(discard)
    # Минимизируем отклонение числа песен от пропорций без оценки моделей.
    for g,artists in sorted(groups.items()):
        n=len(artists)
        a,b=round(.7*n),round(.85*n)
        total=sum(len(rows[u]) for u in artists)
        best=float('inf')
        for _ in range(2000):
            rng.shuffle(artists)
            nv=sum(len(rows[u]) for u in artists[a:b])
            nt=sum(len(rows[u]) for u in artists[b:])
            cost=(nv-.15*total)**2+(nt-.15*total)**2+(nv+nt-.3*total)**2
            if cost<best:
                best=cost
                chosen=artists.copy()
        for i,u in enumerate(chosen):
            assignments[u]='train' if i<a else 'validation' if i<b else 'test'
    with open('artists.csv','w',encoding='utf8',newline='') as f:
        w=csv.writer(f)
        w.writerow(['artist','name','genre','part','songs'])
        for u in sorted(rows):w.writerow([u,*audit[u],assignments[u],len(rows[u])])
    for p in ['train','validation','test']:
        data=[r for u in sorted(rows) if assignments[u]==p for r in rows[u]]
        print(p,len(data),len(set(r[1] for r in data)),Counter(r[2] for r in data))
        with open(p+'.csv','w',encoding='utf8',newline='') as f:
            w=csv.writer(f)
            w.writerow(['id','artist','genre','text'])
            w.writerows(data)

if __name__=='__main__':
    import sys
    prepare(*sys.argv[1:])
