# Aşama 10-3 (r2) defterlerinin ortak hücreleri (make_nb10_3.py içe aktarır).
# Yer tutucular: @SURUM@, @DIZIN@, @EGITIM_SHA@, @ANALIZ_SHA@.

ORTAM = r'''import os
os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'          # torch CUDA'yı başlatmadan önce
import sys, json, time, math, hashlib, glob, gc, re, shutil, resource
from pathlib import Path
from tempfile import NamedTemporaryFile
from contextlib import contextmanager
KOK = '/content/drive/MyDrive/trackml'
KOD_DIR, KOD_10 = f'{KOK}/kod_9_2_r1', f'{KOK}/kod_10_r2'
CIKIS_V8, CIKIS_9 = f'{KOK}/islenmis/v8_pt1', f'{KOK}/islenmis/v9'
SONUC_DIZIN = {'gelistirme': f'{KOK}/sonuclar/gelistirme', 'final': f'{KOK}/sonuclar/final', 'ablasyon_hibrit': f'{KOK}/sonuclar/ablasyon_hibrit'}
SONUC_8, SONUC_9 = f'{KOK}/sonuclar/asama8', f'{KOK}/sonuclar/asama9/egitim'
MODEL_8, MODEL_9 = f'{SONUC_8}/modeller', f'{SONUC_9}/modeller'
VERI_9 = f'{KOK}/sonuclar/asama9/veri'
KILIT_DIR = Path(f'{KOK}/sonuclar/kilitli')
MANIFEST = KILIT_DIR / 'degerlendirme_manifesti.json'
S102 = Path(f'{KOK}/sonuclar/asama10_2_r4')
S103 = Path(f'{KOK}/sonuclar/@DIZIN@')                 # bu defterin çıktıları; başka hiçbir yere yazılmaz
BEKLENEN_MANIFEST = '3bc3d15e6ee3ae1618a445836129e54cc383086be74e11eb825c47e19df8a22d'
CPU_ILE_DEVAM = False
N_VAL, N_TEST = 50, 200
N_EGITIM = 200
B, W_TOHUM, IDX_TOHUM, DUZEY = 50_000, 0, 1, 0.95
SURUM = '@SURUM@'
# Defter üretilirken hücre kaynağından hesaplanan özetler. 'egitim' koşu imzasına, 'analiz' analiz önbelleklerine girer:
# kod değişirse eski kayıt sessizce kullanılmaz. (Hücreyi elle değiştirirsen özet kendiliğinden değişmez; bana yaz.)
KAYNAK = {'egitim': '@EGITIM_SHA@', 'analiz': '@ANALIZ_SHA@'}

_KOK = os.path.realpath(KOK)
def izinli(p, yaz=False):
    """Yolu çözer (.. ve bağlantılar dahil) ve proje köküne göre denetler: kilitli olaylara ait yollar kapalı,
    yazma yalnız bu defterin dizinine açık."""
    rel = os.path.relpath(os.path.realpath(str(p)), _KOK).replace(os.sep, '/')
    if rel.startswith('..'):
        raise PermissionError(f'proje kökü dışında yol: {p}')
    if rel.startswith(('islenmis/kilitli', 'sonuclar/kilitli/acilis')):
        raise PermissionError(f'kilitli kümeye ait yol bu defterde açılamaz: {p}')
    if yaz and not rel.startswith('sonuclar/@DIZIN@/'):
        raise PermissionError(f'bu defter yalnız sonuclar/@DIZIN@ altına yazar: {p}')
    return str(p)

def oku_json(p):
    return json.loads(Path(izinli(p)).read_text())

if not (os.path.ismount('/content/drive') and os.path.isfile(f'{KOD_DIR}/hat9.py') and os.path.isfile(f'{KOD_10}/analiz10.py')):
    raise RuntimeError('Drive bağlı değil ya da kod dizinleri yok. Önce Bölüm 0.')
sys.path.insert(0, KOD_10); sys.path.insert(1, KOD_DIR)
import importlib, numpy as np, pandas as pd, torch, torch.nn as nn
import hat, hat9, degerlendirme as dg, graf as gf, hibrit as hb, egitim8 as e8, egitim9 as e9
import analiz8d as a8, analiz10 as a10
for m in (hat, hat9, dg, gf, hb, e8, e9, a8, a10):
    importlib.reload(m)
for m in (a8, a10):
    assert os.path.dirname(os.path.abspath(m.__file__)) == KOD_10, f'{m.__name__} yanlış dizinden'
for m in (hat, hat9, dg, gf, hb, e8, e9):
    assert os.path.dirname(os.path.abspath(m.__file__)) == KOD_DIR, f'{m.__name__} yanlış dizinden'

def dosya_ozeti(yol):
    h = hashlib.sha256()
    with open(izinli(yol), 'rb') as f:
        for parca in iter(lambda: f.read(2 ** 20), b''):
            h.update(parca)
    return h.hexdigest()

def dizi_ozeti(*diziler):
    h = hashlib.sha256()
    for a in diziler:
        a = np.ascontiguousarray(a)
        h.update(str((a.dtype.str, a.shape)).encode())
        h.update(memoryview(a).cast('B') if a.size else b'')
    return h.hexdigest()

@contextmanager
def atomik_yol(hedef):
    hedef = Path(izinli(hedef, yaz=True)); hedef.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=hedef.parent, suffix=hedef.suffix, delete=False) as f:
        gecici = Path(f.name)
    try:
        yield gecici
        os.replace(gecici, hedef)
    finally:
        gecici.unlink(missing_ok=True)

def json_yaz(yol, nesne):
    with atomik_yol(yol) as tmp:
        tmp.write_text(json.dumps(nesne, ensure_ascii=False, indent=1, default=float))

def norm(x):
    return json.loads(json.dumps(x, default=float))

def yukle(yol):
    return a10.yukle(izinli(yol))

MAN_SHA = dosya_ozeti(MANIFEST)
assert MAN_SHA == BEKLENEN_MANIFEST, 'Manifest zaman damgalanan sürümle aynı değil. Durdu.'
M = oku_json(MANIFEST)
for ad_, sha_ in M['kaynak_dosyalar'].items():
    assert dosya_ozeti(Path(KOK, ad_)) == sha_, f'{ad_}: manifestteki özetle aynı değil. Durdu.'
TABAN = ('hat', 'degerlendirme', 'klasik', 'kuantum', 'graf', 'hibrit', 'egitim8')
KOD_TABAN = hashlib.sha1(''.join(open(f'{KOD_DIR}/{a}.py').read() for a in TABAN).encode()).hexdigest()[:10]
KOD_92 = hashlib.sha1(''.join(open(f'{KOD_DIR}/{a}.py').read() for a in TABAN + ('egitim9', 'hat9')).encode()).hexdigest()[:10]
KOD_10_SURUM = hashlib.sha1((open(f'{KOD_10}/analiz8d.py').read() + open(f'{KOD_10}/analiz10.py').read()).encode()).hexdigest()[:10]
assert (KOD_TABAN, KOD_92, KOD_10_SURUM) == (M['kod']['taban'], M['kod']['kod_92'], M['kod']['analiz10']), \
    f"Kod sürümleri manifestten farklı: {(KOD_TABAN, KOD_92, KOD_10_SURUM)}"
KOD = {'kod_92': KOD_92, 'analiz10': KOD_10_SURUM}

DEV = 'cuda' if torch.cuda.is_available() else 'cpu'
GPU = torch.cuda.get_device_name(0) if DEV == 'cuda' else 'cpu'
if DEV != 'cuda' and not CPU_ILE_DEVAM:
    raise RuntimeError('GPU yok. Çalışma zamanı türünü T4 GPU yap.')
torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = True, False
try:
    torch.use_deterministic_algorithms(True); DETERMINIZM = 'kati'
except Exception:
    torch.use_deterministic_algorithms(True, warn_only=True); DETERMINIZM = 'warn_only'
import sklearn
ORTAM = {'gpu': GPU, 'torch': str(torch.__version__), 'determinizm': DETERMINIZM, 'cuda': torch.version.cuda, 'cudnn': torch.backends.cudnn.version()}
ORTAM_EK = {'numpy': np.__version__, 'sklearn': sklearn.__version__, 'python': sys.version.split()[0]}   # kaydedilir; imzaya girmez
if {k: ORTAM[k] for k in M['ortam']} != M['ortam']:
    print(f"NOT: ortam 10-0'dan farklı ({ORTAM} ≠ {M['ortam']}).")

sp = oku_json(f'{CIKIS_V8}/splitler.json')
havuz, test, val, gel = sp['egitim_havuzu'], sp['test'], sp['val'], sp.get('gelistirme', [])
KILIT_OLAY = set(M['kilitli_olaylar'])                     # yalnızca olay kimlikleri: eğitim listesinden dışlamak için
KULLANILABILIR = [o for o in havuz if o not in KILIT_OLAY and o not in set(gel)]
assert len(test) == N_TEST and len(val) == N_VAL and not (KILIT_OLAY & (set(test) | set(val)))
assert not (set(test) & set(val)) and not (set(gel) & (set(test) | set(val)))
for d in ('ckpt', 'imza', 'tamamlanan', 'skorlar', 'agirlik', 'skorlar_test', 'sayim', 'tablolar', 'kontrol'):
    (S103 / d).mkdir(parents=True, exist_ok=True)
KOS = M['kosular']
print(f"Aşama {SURUM} | eğitim kodu {KAYNAK['egitim'][:10]} / analiz kodu {KAYNAK['analiz'][:10]} | manifest {MAN_SHA[:16]}… | kod {KOD_92} / analiz {KOD_10_SURUM} | {GPU}, determinizm {DETERMINIZM} | çıktı {S103}")'''

VERI = r'''VERI_MAN = oku_json(Path(VERI_9) / 'veri_manifesti.json')

def parcalari_oku(K, bolum_ad, olaylar):
    """10-2 ile aynı kural: parçaları sırayla açar, listenin kalanıyla başı örtüşen olayları alır; v9 parçalarının özeti
    9-1 veri manifestiyle karşılaştırılır."""
    kok = Path(CIKIS_V8) / bolum_ad if K == 'K0' else Path(CIKIS_9) / K / bolum_ad
    gs, kalan = [], list(olaylar)
    for yol in sorted(kok.glob('parca_*.npz')):
        if not kalan:
            break
        if K == 'K0':
            with np.load(izinli(yol)) as f:
                mo = [m['olay'] for m in json.loads(str(f['meta']))]
        else:
            m = oku_json(yol.with_suffix('.json')); mo = m['olaylar']
            assert m['kosul'] == K and VERI_MAN['dosyalar'][f'{K}/{bolum_ad}/{yol.name}']['sha256'] == m['sha256'] == dosya_ozeti(yol), \
                f'{K}/{bolum_ad}/{yol.name}: özet'
        k = 0
        while k < min(len(mo), len(kalan)) and mo[k] == kalan[k]:
            k += 1
        assert k == min(len(mo), len(kalan)), f'{K}/{bolum_ad}/{yol.name}: olay sırası listeyle uyuşmuyor'
        gs += e8.parca_oku_izinli(izinli(yol), kalan[:k])
        kalan = kalan[k:]
    assert not kalan and [g['meta']['olay'] for g in gs] == list(olaylar), f'{K}/{bolum_ad}: olay listesi'
    return gs

def graf_ozeti(gs):
    """Modelin gördüğü bütün girdiler: hit kimliği, F0 düğüm sütunları, kenar indeksleri, kenar özellikleri, etiket."""
    return [(g['meta']['olay'], dizi_ozeti(g['hit_id'], g['dugum_x'][:, gf.F0_IDX], g['kenar_i'], g['kenar_x'], g['y'])) for g in gs]

def graf_ozeti_eski(gs):
    """8a–10-2 kayıtlarındaki özet (F0 düğüm sütunları yok); yalnız tarihsel uyum denetimi için."""
    return [(g['meta']['olay'], dizi_ozeti(g['hit_id'], g['kenar_i'], g['y'], g['kenar_x'])) for g in gs]

def ozet_birlestir(oz):
    h = hashlib.sha256()
    for ad, o in oz:
        h.update(ad.encode()); h.update(o.encode())
    return h.hexdigest()

BOLUM = {}
def bolum(K, b):
    """Doğrulama ya da test grafları (yalnız istenince açılır; koşul başına önbellek)."""
    assert b in ('val', 'test')
    if (K, b) not in BOLUM:
        gs = (dg.grafikleri_yukle(izinli(CIKIS_V8), b) if K == 'K0' else parcalari_oku(K, b, sp[b]))
        assert [g['meta']['olay'] for g in gs] == sp[b]
        _, y, o, _ = dg.kenar_tablosu(gs, dg.F1['F1-6'])
        BOLUM[(K, b)] = {'gs': gs, 'V': gf.tensorlere(gs, dev=DEV), 'y': y, 'o': o, 'olaylar': list(sp[b]),
                         'ozet': graf_ozeti(gs), 'ozet_eski': graf_ozeti_eski(gs)}
    return BOLUM[(K, b)]

def tarihsel_kayit(K, N):
    """Aynı koşul ve N için 10-2 koşu imzası (liste, F0 ve veri özetleri); yoksa None."""
    for i, r in KOS.items():
        n = N_EGITIM if r['kaynak'] == 'a6' else int(r['N'])
        f = S102 / 'imza' / f"{i.replace(':', '_')}.json"
        if r['K'] == K and n == N and f.exists():
            return i, oku_json(f)
    return None

EGITIM = {}
def egitim_graflari(K, N, dogrulama=True):
    """Özgün kural: KULLANILABILIR[:N]. Test grafları AÇILMAZ. Tek koşul önbellekte tutulur."""
    if EGITIM.get('anahtar') == (K, N):
        return EGITIM
    EGITIM.clear(); gc.collect()
    if DEV == 'cuda':
        torch.cuda.empty_cache()
    t0 = time.time()
    liste = KULLANILABILIR[:N]
    assert len(liste) == N == len(set(liste)), 'eğitim listesi eksik ya da yinelenen olay içeriyor'
    assert liste == havuz[:N], 'eğitim listesi havuzun başı değil'
    assert not (set(liste) & (set(val) | set(test) | set(gel) | KILIT_OLAY)), 'eğitim listesi doğrulama/test/geliştirme/kilitli ile kesişiyor'
    mf = Path(SONUC_8) / 'manifest' / f'egitim_n{N}.json'
    if mf.exists():
        assert oku_json(mf)['olaylar'] == liste, f'{mf.name}: kayıtlı eğitim listesi farklı'
    gs = parcalari_oku(K, 'egitim', liste)
    d = {'anahtar': (K, N), 'gs': gs, 'kenar': int(sum(len(g['y']) for g in gs)),
         'liste_ozet': hashlib.sha256('\n'.join(liste).encode()).hexdigest(),
         'f0_ozet': hashlib.sha256(''.join(dizi_ozeti(g['dugum_x'][:, gf.F0_IDX]) for g in gs).encode()).hexdigest()[:12],
         'eski_tr': graf_ozeti_eski(gs)}
    d['veri_ozet'] = ozet_birlestir(graf_ozeti(gs) + (bolum(K, 'val')['ozet'] if dogrulama else []))
    tk = tarihsel_kayit(K, N)
    if tk:
        assert (d['liste_ozet'], d['f0_ozet']) == (tk[1]['liste_ozet'], tk[1]['f0_ozet']), f"{(K, N)}: liste ya da F0 özeti 10-2 kaydından ({tk[0]}) farklı. Durdu."
    d['tarihsel'] = f'liste ve F0 özeti 10-2 ile aynı ({tk[0]})' if tk else '10-2 kaydı yok'
    EGITIM.update(d)
    print(f"  veri {(K, N)}: {len(gs)} eğitim olayı, {d['kenar']:,} kenar, özet {d['veri_ozet'][:12]}; {d['tarihsel']} ({time.time() - t0:.0f} s)", flush=True)
    return EGITIM

def egitim_tensor(d):
    if 'tr' not in d:
        d['tr'] = gf.tensorlere(d['gs'], dev=DEV)
    return d['tr']

def tarihsel_veri(K, N):
    """Yalnız analiz bölümünde: eğitim + doğrulama + test olaylarının eski usul özeti 10-2 kaydıyla aynı mı?"""
    d = egitim_graflari(K, N); tk = tarihsel_kayit(K, N)
    if tk is None:
        return '10-2 kaydı yok'
    oz = ozet_birlestir(d['eski_tr'] + bolum(K, 'val')['ozet_eski'] + bolum(K, 'test')['ozet_eski'])[:12]
    assert oz == tk[1]['veri_ozet'], f"{(K, N)}: veri özeti {oz} ≠ 10-2 kaydı {tk[1]['veri_ozet']}. Durdu."
    return f'tuttu ({oz})'
print('Veri fonksiyonları hazır.')'''

EGIT = r'''def durum_ozeti(sd):
    h = hashlib.sha256()
    for k in sorted(sd):
        h.update(k.encode()); h.update(dizi_ozeti(torch.view_as_real(sd[k]).cpu().numpy() if sd[k].is_complex() else sd[k].cpu().numpy()).encode())
    return h.hexdigest()

def imza_ozeti(imza):
    return hashlib.sha256(json.dumps(norm(imza), sort_keys=True, ensure_ascii=False).encode()).hexdigest()

def durma_nedeni(epoch, bekle, maks, sabir):
    return {(True, True): 'sabır ve tavan', (True, False): 'sabır', (False, True): 'tavan'}.get((bekle >= sabir, epoch >= maks), 'YARIM')

def egit_gecmisli(net, tr, va, y_va, lr, wd, tohum, maks, sabir, ckpt=None, kimlik=None, sabir_kisa=None, olay_batch=4, esik=1e-5,
                  yazdir=lambda *a: None, her=10):
    """e8.graf_egit8 ile aynı hesap (Adam, BCE, karıştırma tohum*1000+ep, en iyi doğrulama ağırlığı). Ek olarak epoch başına
    doğrulama AUC'si, ortalama kayıp, adım başına toplam gradyan normu (yalnız okunur) ve süreler kaydedilir.
    sabir_kisa: sabır sayacı ilk kez bu değere ulaşınca o ana kadarki en iyi durum 'kisa' olarak saklanır; tavana dolmadan
    ulaşılırsa tavandaki durum yazılır ve checkpoint yeniden kaydedilir.
    kimlik: {'ad', 'imza_sha'}; checkpoint'e yazılır ve ağırlıklar yüklenmeden önce karşılaştırılır."""
    torch.manual_seed(tohum)
    opt = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=wd)
    kayip = nn.BCEWithLogitsLoss()
    S = {'epoch': 0, 'en_iyi': -1.0, 'durum': None, 'bekle': 0, 'en_iyi_ep': 0, 'n_adim': 0, 'egitim_s': 0.0, 'val_s': 0.0,
         'duvar_s': 0.0, 'oturum': 0, 'gecmis': [], 'kisa': None}
    if ckpt and os.path.exists(ckpt):
        c = torch.load(izinli(ckpt), map_location='cpu', weights_only=False)
        if c.get('kimlik') != kimlik:
            raise RuntimeError(f"{ckpt}: checkpoint kimliği {c.get('kimlik')} ≠ beklenen {kimlik}. Dosyaları silmeden bana gönder.")
        net.load_state_dict(c['model']); opt.load_state_dict(c['opt'])
        S = {k: c[k] for k in S}
        yazdir(f'    checkpoint: epoch {S["epoch"]} sonrasından devam')
    S['oturum'] += 1

    def kaydet():
        if ckpt:
            with atomik_yol(ckpt) as tmp:
                torch.save({'kimlik': kimlik, 'model': net.state_dict(), 'opt': opt.state_dict(), **S}, tmp)

    def bozuk(ep, ne):
        json_yaz(S103 / 'kontrol' / f"bozuk_{(kimlik or {}).get('ad', 'adsiz')}.json", {'epoch': ep + 1, 'ne': ne, 'gecmis': S['gecmis']})
        raise RuntimeError(f"{(kimlik or {}).get('ad')}: epoch {ep + 1}: {ne}. Durdu; son sağlam epoch checkpoint'te. Bu çıktıyı bana gönder.")

    egitilen = [p for p in net.parameters() if p.requires_grad]
    for ep in range(S['epoch'], maks):
        if S['bekle'] >= sabir:
            break
        t0 = time.perf_counter()
        net.train()
        sira = torch.randperm(len(tr), generator=torch.Generator().manual_seed(tohum * 1000 + ep)).tolist()
        kl_, gn = [], []
        for i in range(0, len(sira), olay_batch):
            x, ei, ea, y = gf.birlestir([tr[j] for j in sira[i:i + olay_batch]])
            opt.zero_grad()
            L = kayip(net(x, ei, ea), y)
            L.backward()
            with torch.no_grad():
                gn.append(torch.linalg.vector_norm(torch.stack([torch.linalg.vector_norm(p.grad) for p in egitilen if p.grad is not None])))
                kl_.append(L.detach())
            opt.step(); S['n_adim'] += 1
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t1 = time.perf_counter()
        g_, k_ = torch.stack(gn).double().cpu(), torch.stack(kl_).double().cpu()
        kotu = torch.nonzero(~(torch.isfinite(g_) & torch.isfinite(k_))).flatten()
        if len(kotu):
            bozuk(ep, f'{int(kotu[0]) + 1}. adımda kayıp ya da gradyan sonlu değil')
        s_va = e8.graf_tahmin(net, va)
        if not np.isfinite(s_va).all():
            bozuk(ep, 'doğrulama skorları sonlu değil')
        a = dg.auc(y_va, s_va)
        t2 = time.perf_counter()
        S['egitim_s'] += t2 - t0; S['val_s'] += t2 - t1
        if a > S['en_iyi'] + esik:
            S['en_iyi'], S['bekle'], S['en_iyi_ep'] = a, 0, ep + 1
            S['durum'] = {k: v.detach().clone() for k, v in net.state_dict().items()}
        else:
            S['bekle'] += 1
        S['epoch'] = ep + 1
        S['gecmis'].append({'epoch': ep + 1, 'n_adim': S['n_adim'], 'val': float(a), 'kayip': float(k_.mean()),
                            'gn_ort': float(g_.mean()), 'gn_maks': float(g_.max()), 'gn_son': float(g_[-1]), 's': t2 - t0})
        if sabir_kisa is not None and S['kisa'] is None and S['bekle'] >= sabir_kisa:
            S['kisa'] = {'epoch': ep + 1, 'en_iyi': S['en_iyi'], 'en_iyi_ep': S['en_iyi_ep'], 'n_adim': S['n_adim'],
                         'neden': durma_nedeni(ep + 1, S['bekle'], maks, sabir_kisa), 'durum': {k: v.clone() for k, v in S['durum'].items()}}
        if (ep + 1) % her == 0:
            yazdir(f'    epoch {ep + 1}')
        kaydet()
        S['duvar_s'] += time.perf_counter() - t0                 # eğitim + doğrulama + checkpoint yazımı
    if S['durum'] is None:
        raise RuntimeError('Doğrulama AUC hiç hesaplanamadı (model NaN üretmiş olabilir).')
    if sabir_kisa is not None and S['kisa'] is None:              # tavana sabir_kisa dolmadan ulaşıldı: iki kol aynı
        S['kisa'] = {'epoch': S['epoch'], 'en_iyi': S['en_iyi'], 'en_iyi_ep': S['en_iyi_ep'], 'n_adim': S['n_adim'], 'neden': 'tavan',
                     'durum': {k: v.clone() for k, v in S['durum'].items()}}
        kaydet()                                                  # model ve optimizer hâlâ son epoch'ta: checkpoint tutarlı
    net.load_state_dict(S['durum'])
    return S

def kayit_yollari(ad):
    return {'kayit': S103 / 'tamamlanan' / f'{ad}.json', 'skor': S103 / 'skorlar' / f'{ad}.npz', 'agirlik': S103 / 'agirlik' / f'{ad}.pt',
            'ckpt': S103 / 'ckpt' / f'{ad}.pt', 'imza': S103 / 'imza' / f'{ad}.json'}

def hazir_mi(ad, imza):
    """Tamamlanmış ve güncel imzayla doğrulanmış kayıt → sözlük; yoksa None; uyuşmazlık → hata (dosyalar korunur)."""
    Y = kayit_yollari(ad); hata = lambda n: RuntimeError(f'{ad}: {n}. Dosyaları silmeden bana gönder.')
    if Y['imza'].exists() and oku_json(Y['imza']) != norm(imza):
        raise hata('kayıtlı imza bu çalışmanınkiyle aynı değil')
    if not Y['kayit'].exists():
        if Y['ckpt'].exists() and not Y['imza'].exists():
            raise hata('imzasız checkpoint var')
        return None
    k = oku_json(Y['kayit'])
    if not (k.get('ad') == ad and k.get('imza') == norm(imza)):
        raise hata('tamamlanma kaydının adı ya da imzası tutarsız')
    for a in ('skor', 'agirlik', 'imza'):
        if not Y[a].exists():
            raise hata(f'tamamlanma kaydı var ama {a} dosyası yok')
    if k['skor_sha'] != dosya_ozeti(Y['skor']) or k['agirlik_sha'] != dosya_ozeti(Y['agirlik']):
        raise hata('skor ya da ağırlık dosyasının özeti kayıtla uyuşmuyor')
    if not (len(k['gecmis']) == k['epoch'] and 1 <= k['en_iyi_ep'] <= k['epoch'] and k['durma'] != 'YARIM'
            and abs(k['gecmis'][k['en_iyi_ep'] - 1]['val'] - k['en_iyi_val']) < 1e-12):
        raise hata('epoch geçmişi, en iyi epoch ya da durma nedeni tutarsız')
    return k

def bitir(ad, imza, S, maks, sabir, y_va, skorlar, agirliklar, ek=None):
    """Bitmiş koşuyu yazar: doğrulama skorları, seçilen ağırlıklar, kayıt. Test burada hesaplanmaz."""
    Y = kayit_yollari(ad)
    neden = durma_nedeni(S['epoch'], S['bekle'], maks, sabir)
    assert neden != 'YARIM', f'{ad}: eğitim bitmeden durdu'
    for kol, (s, beklenen) in skorlar.items():
        v = dg.auc(y_va, s)
        assert np.isfinite(s).all() and abs(v - beklenen) <= 1e-5, f"{ad} {kol}: doğrulama AUC'si {v:.6f} ≠ kayıtlı en iyi {beklenen:.6f}"
    with atomik_yol(Y['skor']) as tmp:
        np.savez_compressed(tmp, **{kol: np.asarray(s, np.float32) for kol, (s, _) in skorlar.items()})
    with atomik_yol(Y['agirlik']) as tmp:
        torch.save({'ad': ad, 'imza_sha': imza_ozeti(imza), **agirliklar}, tmp)
    k = {'imza': norm(imza), 'ad': ad, 'epoch': S['epoch'], 'bekle': S['bekle'], 'en_iyi_val': S['en_iyi'], 'en_iyi_ep': S['en_iyi_ep'],
         'n_adim': S['n_adim'], 'durma': neden, 'egitim_s': S['egitim_s'], 'duvar_s': S['duvar_s'], 'oturum': S['oturum'], 'ortam_ek': ORTAM_EK,
         'gecmis': S['gecmis'], 'skor_sha': dosya_ozeti(Y['skor']), 'agirlik_sha': dosya_ozeti(Y['agirlik']), **(ek or {})}
    json_yaz(Y['kayit'], k)
    return k

def metrikler(y_te, s_te, y_va, s_va):
    e = dg.esik_sec(y_va, s_va, 0.99)
    m = dg.esikte(y_te, s_te, e)
    return {'test_auc': dg.auc(y_te, s_te), 'val_auc': dg.auc(y_va, s_va), 'esik_99': e, 'test_verim_99': m['verim'], 'test_saflik_99': m['saflik']}
print('Eğitici hazır.')'''

ANALIZ = r'''W_BOOT = dg.bootstrap_agirliklari(N_TEST, B, W_TOHUM)

def sayim(ad, te, skor):
    """Olay çifti sayım matrisi. te: {'y', 'o', 'olaylar'}. Önbellek anahtarı skorun, etiketlerin ve olayların kendisidir."""
    skor = np.asarray(skor); y, o, n = te['y'], te['o'], len(te['olaylar'])
    assert skor.shape == y.shape == o.shape and np.isfinite(skor).all(), f'{ad}: skor şekli ya da sonluluğu'
    yol = S103 / 'sayim' / f'{ad}.npz'
    imza = json.dumps([SURUM, KAYNAK['analiz'], KOD_10_SURUM, n, dizi_ozeti(y, o, skor), hashlib.sha256('\n'.join(te['olaylar']).encode()).hexdigest()])
    if yol.exists():
        with np.load(izinli(yol)) as f:
            if str(f['imza']) == imza:
                return {k: f[k] for k in ('C', 'P', 'Nn')}
    C, P, Nn = a10.sayim_matrisi_t(y, skor, o, n, DEV)
    d = {'C': C, 'P': P, 'Nn': Nn}
    assert abs(nokta(d) - dg.auc(y, skor)) < 1e-9, f'{ad}: sayım matrisi doğrudan ROC-AUC ile aynı değil'
    with atomik_yol(yol) as tmp:
        np.savez_compressed(tmp, imza=imza, **d)
    return d

def test_skoru(ad, kayit, etiket, te, V, net_kur, sd):
    """Seçilmiş ağırlıkla test skoru (önbellekli). Yalnız bütün eğitimler bittikten sonra çağrılır."""
    yol = S103 / 'skorlar_test' / f'{ad}_{etiket}.npz'
    imza = json.dumps([SURUM, KAYNAK['egitim'], kayit['agirlik_sha'], etiket, ozet_birlestir(te['ozet'])])
    if yol.exists():
        with np.load(izinli(yol)) as f:
            if str(f['imza']) == imza:
                return f['te']
    net = net_kur(); net.load_state_dict(sd, strict=True)
    s = np.asarray(e8.graf_tahmin(net, V), np.float32); del net
    assert s.shape == te['y'].shape and np.isfinite(s).all(), f'{ad} {etiket}: test skoru'
    with atomik_yol(yol) as tmp:
        np.savez_compressed(tmp, imza=imza, te=s)
    return s

def dagilim(d):
    return a8.auc_sayim(d['C'], d['P'], d['Nn'], W_BOOT)

def nokta(d):
    return float(a8.auc_sayim(d['C'], d['P'], d['Nn'], np.ones(len(d['P'])))[0])

def fark(A, Bl, IDX, A0=None, B0=None):
    """A, Bl: tohum sırasıyla [(nokta, dağılım)] listeleri (aynı tohumlar, eşli). Tohum ortalaması farkı; A0/B0 verilirse
    farkların farkı. -> nokta, alt, üst."""
    def ort(L):
        return float(np.mean([p for p, _ in L])), a8.ortalama(np.stack([d for _, d in L]), IDX)
    pA, dA = ort(A); pB, dB = ort(Bl); p, D = pA - pB, dA - dB
    if A0 is not None:
        p0A, d0A = ort(A0); p0B, d0B = ort(B0); p, D = p - (p0A - p0B), D - (d0A - d0B)
    lo, hi = a8.aralik(D, DUZEY)
    return p, lo, hi

def wilson(k, n, z=1.959964):
    if n == 0:
        return float('nan'), float('nan')
    p = k / n; d = 1 + z * z / n; m = p + z * z / (2 * n); s = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (m - s) / d, (m + s) / d
def temiz(x):
    """JSON için: NaN/Inf → None, numpy → Python."""
    if isinstance(x, dict): return {str(k): temiz(v) for k, v in x.items()}
    if isinstance(x, (list, tuple, np.ndarray)): return [temiz(v) for v in x]
    if isinstance(x, (bool, np.bool_)): return bool(x)
    if isinstance(x, (float, np.floating)): return float(x) if math.isfinite(x) else None
    if isinstance(x, np.integer): return int(x)
    return x
print('Analiz yardımcıları hazır.')'''

AYAR = r'''FINAL = pd.read_csv(izinli(Path(SONUC_DIZIN['final']) / 'sonuclar.csv'))

def ayar_final(model, blok=None):
    """Aşama 0–6 sonuç tablosundaki 'not' alanından ayar; modelin bütün tohumlarında aynı olmalı."""
    q = FINAL[(FINAL.model == model) & ((FINAL.blok == blok) if blok else True)]
    assert len(q), f'{model}: sonuç tablosunda yok'
    A = [json.loads(n)['ayar'] for n in q['not']]
    assert all(a == A[0] for a in A), f'{model}: tohumlar arasında ayar farklı'
    return A[0], q

def kontrol_in8a(beklenen):
    """8a IN'in beş ana paketi sonuç tablosundan seçilir (dosya deseniyle değil) ve ayarları karşılaştırılır."""
    s = pd.read_csv(izinli(Path(SONUC_8) / 'sonuclar.csv'))
    q = s[(s.model == 'in') & (s.blok == '8a-ana') & (s.ozellik == 'F0') & (s.n_egitim_olay == N_EGITIM)].sort_values('tohum')
    assert q.tohum.tolist() == [0, 1, 2, 3, 4] and q.kosu.is_unique, f'8a IN ana satırları beklenen gibi değil: {q[["kosu", "tohum"]].values.tolist()}'
    yollar, tablo = {}, []
    for r in q.itertuples():
        f = Path(MODEL_8) / f'{r.kosu}.pt'
        assert f.is_file(), f'{f.name} yok'
        assert norm(yukle(f)['ayar']) == norm(beklenen), f'{f.name}: 8a IN ayarı Aşama III ayarından farklı'
        yollar[int(r.tohum)] = (f, float(r.test_auc)); tablo.append({'tohum': int(r.tohum), 'dosya': f.name, 'sha256': dosya_ozeti(f)})
    json_yaz(S103 / 'kontrol' / 'in8a.json', {'sonuclar_csv_sha256': dosya_ozeti(Path(SONUC_8) / 'sonuclar.csv'), 'paketler': tablo})
    print(f'8a IN: {len(tablo)}/5 ana paket bulundu, ayarları Aşama III ile aynı.')
    return yollar

def ayar_manifest(kaynak, model, K):
    A = [r['ayar'] for r in KOS.values() if (r['kaynak'], r['model'], r['K']) == (kaynak, model, K)]
    assert A and all(a == A[0] for a in A), f'{kaynak}:{model}:{K}: manifestte yok ya da tohumlar arasında ayar farklı'
    return A[0]

def manifest_kosulari(kaynak, model, K):
    return sorted([(i, r) for i, r in KOS.items() if (r['kaynak'], r['model'], r['K']) == (kaynak, model, K)], key=lambda x: x[1]['tohum'])
print('Ayar okuyucuları hazır.')'''

SINAMA = r'''def kisa_sinamalar():
    """Yapay graflarla birkaç saniyelik denetim; biri tutmazsa defter burada durur. Performansla ilgisi yok."""
    r = np.random.default_rng(0); son = {}
    # 1. F0 değişirse veri özeti değişmeli
    g = {'meta': {'olay': 'x'}, 'hit_id': np.arange(6), 'dugum_x': r.normal(size=(6, len(hat.DUGUM_OZ))).astype(np.float32),
         'kenar_i': np.array([[0, 1], [2, 3]]), 'kenar_x': np.zeros((2, 10), np.float32), 'y': np.array([1, 0])}
    g2 = g | {'dugum_x': g['dugum_x'].copy()}; g2['dugum_x'][0, gf.F0_IDX[0]] += 1
    son['F0 değişince özet değişiyor'] = graf_ozeti([g]) != graf_ozeti([g2]) and graf_ozeti_eski([g]) == graf_ozeti_eski([g2])
    # 2. ters skorda önbellek eski sayımı vermemeli; sabit skorda AUC 0,5
    te = {'y': np.tile([1, 0, 1, 0], 3), 'o': np.repeat([0, 1, 2], 4), 'olaylar': ['a', 'b', 'c']}
    iyi = te['y'].astype(np.float32)
    son['ters skor 1 → 0'] = (nokta(sayim('sinama', te, iyi)), nokta(sayim('sinama', te, 1 - iyi))) == (1.0, 0.0)
    son['sabit skor 0,5'] = nokta(sayim('sinama', te, np.full(12, 0.3, np.float32))) == 0.5
    # 3–4. kısa kol tavanda diske yazılıyor; kesintili = kesintisiz
    V = []
    for _ in range(8):
        x = torch.tensor(r.normal(size=(12, 3)), dtype=torch.float32, device=DEV); ei = torch.tensor(r.integers(0, 12, (30, 2)), device=DEV)
        V.append((x, ei, None, (x[ei[:, 0], 0] * x[ei[:, 1], 0] > 0).float()))
    tr, va = V[:6], V[6:]; y_va = torch.cat([v[3] for v in va]).cpu().numpy()
    def kos_(ck, maks, kisa=5, sil=True):
        ck = S103 / 'kontrol' / ck
        if sil:
            ck.unlink(missing_ok=True)
        torch.manual_seed(1); net = hb.SegmentGNN(6, 2, 'c3', 'klasik', 6, 1, 1).to(DEV)
        S = egit_gecmisli(net, tr, va, y_va, 0.01, 0.0, 1, maks, 99, ckpt=str(ck), kimlik={'ad': 'sinama', 'imza_sha': '-'}, sabir_kisa=kisa)
        return S, torch.load(ck, map_location='cpu', weights_only=False)
    ayni = lambda a, b: set(a) == set(b) and all(torch.equal(a[k].cpu(), b[k].cpu()) for k in a)
    S, c = kos_('sinama_a.pt', 3)
    son['kısa kol tavanda diskte'] = c['kisa'] is not None and c['kisa']['epoch'] == 3 == S['kisa']['epoch'] and ayni(c['kisa']['durum'], S['kisa']['durum'])
    A, ca = kos_('sinama_a.pt', 8, 2); kos_('sinama_b.pt', 3, 99); 
    ck = S103 / 'kontrol' / 'sinama_b.pt'; c = torch.load(ck, map_location='cpu', weights_only=False); c['kisa'] = None; torch.save(c, ck)
    Bs, cb = kos_('sinama_b.pt', 8, 2, sil=False)
    son['kesintili = kesintisiz'] = ayni(ca['model'], cb['model']) and ayni(A['durum'], Bs['durum']) and [x['val'] for x in A['gecmis']] == [x['val'] for x in Bs['gecmis']]
    # 5. başka koşunun checkpoint'i yüklenmemeli
    try:
        egit_gecmisli(hb.SegmentGNN(6, 2, 'c3', 'klasik', 6, 1, 1).to(DEV), tr, va, y_va, 0.01, 0.0, 1, 9, 99, ckpt=str(ck), kimlik={'ad': 'baska', 'imza_sha': '-'})
        son['yabancı checkpoint reddi'] = False
    except RuntimeError:
        son['yabancı checkpoint reddi'] = True
    # 6. yol koruması
    def yasak(p, **k):
        try:
            izinli(p, **k); return False
        except PermissionError:
            return True
    son['yol koruması'] = (yasak(f'{KOK}/islenmis/kilitli_r2/x') and yasak(f'{KOK}/sonuclar/asama8/../kilitli/acilis.json')
                           and yasak(f'{KOK}/sonuclar/asama8/x', yaz=True))
    for f in ('kontrol/sinama_a.pt', 'kontrol/sinama_b.pt', 'sayim/sinama.npz'):
        (S103 / f).unlink(missing_ok=True)
    for k, v in son.items():
        print(f"  {'geçti ' if v else 'KALDI '} {k}")
    assert all(son.values()), 'Kısa sınamalardan biri tutmadı. Durdu; bu çıktıyı bana gönder.'
    json_yaz(S103 / 'kontrol' / 'kisa_sinamalar.json', {'surum': SURUM, 'kaynak': KAYNAK, 'sonuc': son})
kisa_sinamalar()'''
