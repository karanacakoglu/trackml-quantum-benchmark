"""Aşama 10-3 defterleri (10-3a ve 10-3b r2, 10-3c r3): 10-3a (girdi ayrıştırması), 10-3b (sabır), 10-3c (teşhisler).
Ön kayıt: karar kaydı §10.11, uygulama düzeltmeleri §10.11a ve §10.11b. Çalıştır: python make_nb10_3.py [çıktı dizini]"""
import hashlib, json, sys
from pathlib import Path
BURASI = Path(__file__).resolve().parent
sys.path.insert(0, str(BURASI))
import ortak10_3 as O


def defter(yol, hucreler):
    nb = {"cells": hucreler, "metadata": {"accelerator": "GPU", "colab": {"gpuType": "T4", "provenance": []},
                                          "kernelspec": {"display_name": "Python 3", "name": "python3"}, "language_info": {"name": "python"}},
          "nbformat": 4, "nbformat_minor": 0}
    Path(yol).write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding='utf-8')


def yeni():
    c = []
    md = lambda s: c.append({"cell_type": "markdown", "metadata": {}, "source": s})
    code = lambda s: c.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s})
    return c, md, code


def sha(*p):
    return hashlib.sha256('\n'.join(p).encode()).hexdigest()


def ortak(md, code, surum, dizin, egitim, analiz):
    """egitim / analiz: bu deneyin koşu imzasına ve analiz önbelleğine giren hücre kaynakları."""
    md('## 0. Drive')
    code("from google.colab import drive\ndrive.mount('/content/drive')")
    md('## 1. Ortam\nManifest, kaynak dosyalar ve kod sürümleri 10-0/10-2 ile aynı olmalı; kilitli yollar ve bu defterin dizini dışına yazma kodla yasak.')
    code(O.ORTAM.replace('@SURUM@', surum).replace('@DIZIN@', dizin)
         .replace('@EGITIM_SHA@', sha(O.ORTAM, O.VERI, O.AYAR, O.EGIT, *egitim)).replace('@ANALIZ_SHA@', sha(O.VERI, O.EGIT, O.ANALIZ, *analiz)))
    md('## 2. Veri, ayarlar, eğitici, analiz yardımcıları ve kısa sınamalar\nSon hücre yapay graflarla birkaç saniyelik denetimdir (özet duyarlılığı, önbellek, sabit skor, tavanda kısa kol, kesinti, yol koruması); biri tutmazsa defter durur.')
    for h in (O.VERI, O.AYAR, O.EGIT, O.ANALIZ, O.SINAMA):
        code(h)


KURALLAR = r'''**Kurallar**
- Kilitli kümeye dokunulmaz: `islenmis/kilitli*` ve `sonuclar/kilitli/acilis*` kodla yasak (`izinli`). Değerlendirme eski 200 test olayında; bu bir **keşif** deneyidir (karar kaydı §10.11, §10.11a).
- Yazılan her şey yalnız `sonuclar/@DIZIN@` altında. Eski model, checkpoint ve skor dosyaları yalnız okunur.
- Oturum koparsa defteri baştan çalıştır: biten koşular imza ve dosya özetleriyle doğrulanıp atlanır, yarım koşu kendi checkpoint'inden devam eder.
- Bir kontrol tutmazsa defter durur. Durursa hiçbir dosyayı silme; çıktıyı bana gönder.'''

PILOT = r'''**Pilot ve test.** Eğitim bölümünde test grafları hiç açılmaz ve test skoru hesaplanmaz; pilot tablosu yalnız durum, epoch ve süre gösterir. Test skorları, bütün eğitimler bittikten sonra kayıtlı ağırlıklardan üretilir.'''

ANAHTAR = r'''SADECE_PILOT = True                       # pilot bitince False yapıp defteri baştan çalıştır'''

SURE = r'''def sure_tablosu(tam, pilot, TAVAN_):
    """tam: {ad: (grup, bitti mi)}, pilot: {grup: kayıt}. Kalan GERÇEK iş listesi için iki bütçe senaryosu (garanti değil)."""
    T = pd.DataFrame([{'grup': g, 'epoch': k['epoch'], 'durma': k['durma'], 's_epoch': k['duvar_s'] / max(k['epoch'], 1)} for g, k in pilot.items()])
    kalan = pd.Series([g for g, b in tam.values() if not b], dtype=object).value_counts()
    T['kalan_kosu'] = T.grup.map(kalan).fillna(0).astype(int)
    print('\nPilot koşuları (durum ve süre):'); print(T.to_string(index=False, float_format=lambda v: f'{v:.1f}'))
    n = int(kalan.sum()) if len(kalan) else 0
    if n:
        a, b = float((T.kalan_kosu * T.s_epoch * T.epoch).sum()), float((T.kalan_kosu * T.s_epoch).sum() * TAVAN_)
        print(f'Kalan {n} koşu: pilotun epoch sayılarıyla ≈ {a / 3600:.1f} sa; her koşu {TAVAN_} epoch sürerse ≈ {b / 3600:.1f} sa (bütçe senaryosu, garantili üst sınır değil).')
    else:
        print('Bütün koşular kayıtlı.')'''

# =====================================================================================================================
# 10-3a
# =====================================================================================================================
A_TASARIM = r'''F16 = list(dg.F1['F1-6'])
assert F16 == ['deta', 'z0', 'v_artik_a', 'phi_slope', 'v_artik_b', 'dzdr'], f'F1-6 sırası beklenenden farklı: {F16}'
GEOMETRI, ARTIK = ['deta', 'z0', 'phi_slope', 'dzdr'], ['v_artik_a', 'v_artik_b']
KOLLAR = {'A': [], 'B': GEOMETRI, 'C': F16, 'D': ARTIK}
AYAR_IN, Q_IN = ayar_final('in', 'III')
AYAR_F1, Q_F1 = ayar_final('in_f1', 'III')
assert set(Q_IN.ozellik) == {'F0'} and set(Q_F1.ozellik) == {'F0+F1-6'}, 'Aşama III IN satırlarının özellik etiketi beklenenden farklı'
assert int(AYAR_IN['h']) == 128 and int(AYAR_F1['h']) == 64 and int(AYAR_IN['K']) == int(AYAR_F1['K']) == 4, (AYAR_IN, AYAR_F1)
kontrol_in8a(AYAR_IN)
AYARLAR = {'S128': AYAR_IN, 'S64': AYAR_F1}
TOHUMLAR = [100, 101, 102, 103, 104]
TAVAN, SABIR = 40, 5
REF_A, TOL_A, ALT_C = 0.9204, 0.005, 0.9988            # iç kontroller (§10.11); sonuca göre değiştirilmez
for a, p in AYARLAR.items():
    print(f'{a}: {p}')

def kol_tensorleri(gs, olcek, kol):
    V = gf.tensorlere(gs, kenar_oz=F16, kenar_olcek=olcek, dev=DEV)
    sifir = [j for j, o in enumerate(F16) if o not in KOLLAR[kol]]
    for _, _, ea, _ in V:
        ea[:, sifir] = 0.0
    return V

TENSOR = {}
def tensorler(kol):
    if TENSOR.get('kol') != kol:
        TENSOR.clear(); gc.collect()
        d = egitim_graflari('K0', N_EGITIM)
        olcek = gf.kenar_olcegi(d['gs'], F16)                     # ortalama ve std yalnız eğitim olaylarından
        TENSOR.update({'kol': kol, 'olcek': olcek, 'olcek_ozet': dizi_ozeti(*olcek), 'tr': kol_tensorleri(d['gs'], olcek, kol),
                       'va': kol_tensorleri(bolum('K0', 'val')['gs'], olcek, kol)})
    return TENSOR

def model_kur_a(ayar, tohum):
    torch.manual_seed(tohum)
    return gf.InteractionNetwork(3, 6, int(ayar['h']), int(ayar['K'])).to(DEV)

# ---- maskeleme: her sütun, ADIYLA ham veriden bağımsız hesaplanan değerle ve maskesiz C koluyla karşılaştırılır
def birles(V):
    return torch.cat([ea for _, _, ea, _ in V]).cpu().numpy()
HAM = {b: {o: np.abs(np.concatenate([g['kenar_x'][:, hat.KENAR_OZ.index(o)] for g in gs])).astype(np.float64) for o in F16}
       for b, gs in (('tr', egitim_graflari('K0', N_EGITIM)['gs']), ('va', bolum('K0', 'val')['gs']))}
T = tensorler('C'); REFC = {b: birles(T[b]) for b in ('tr', 'va')}
MASKE = []
for kol in KOLLAR:
    T = tensorler(kol)
    for b in ('tr', 'va'):
        E = birles(T[b])
        for j, o in enumerate(F16):
            r = {'kol': kol, 'bolum': b, 'sutun': o, 'kullanilan': o in KOLLAR[kol]}
            if r['kullanilan']:
                ham = (HAM[b][o] - HAM['tr'][o].mean()) / (HAM['tr'][o].std() + 1e-8)
                r |= {'C_ile_ayni': bool(np.array_equal(E[:, j], REFC[b][:, j])), 'ham_fark': float((np.abs(E[:, j] - ham) / (1 + np.abs(ham))).max()),
                      'ort': float(E[:, j].astype(np.float64).mean()), 'std': float(E[:, j].astype(np.float64).std())}
                r['tutar'] = bool(r['C_ile_ayni'] and r['ham_fark'] < 1e-3 and (b != 'tr' or (abs(r['ort']) < 1e-3 and abs(r['std'] - 1) < 1e-3)))
            else:
                r['tutar'] = bool((E[:, j] == 0).all())
            MASKE.append(r)
MK = pd.DataFrame(MASKE)
print(MK[(MK.bolum == 'tr')].pivot(index='sutun', columns='kol', values='kullanilan').loc[F16].replace({True: 'açık', False: '0'}).to_string())
print(f"Sütun denetimi: {int(MK.tutar.sum())}/{len(MK)} tuttu; ham veriyle en büyük göreli fark {MK.ham_fark.max():.1e}")
assert MK.tutar.all(), 'Maskeleme ya da standardizasyon denetimi tutmadı. Durdu.\n' + MK[~MK.tutar].to_string()
del HAM, REFC
# ---- başlangıç ağırlıkları: ayar × tohum başına tek özet; her eğitim başlamadan önce bununla karşılaştırılır
BASLANGIC = {f'{a}_t{t}': durum_ozeti(model_kur_a(p, t).state_dict()) for a, p in AYARLAR.items() for t in TOHUMLAR}
assert len(set(BASLANGIC.values())) == len(AYARLAR) * len(TOHUMLAR), 'iki farklı ayar/tohum aynı başlangıcı verdi'
json_yaz(S103 / 'kontrol' / 'maskeleme.json', {'surum': SURUM, 'tablo': temiz(MASKE), 'ayarlar': AYARLAR, 'baslangic': BASLANGIC,
                                               'n_param': {a: sum(q.numel() for q in model_kur_a(p, 0).parameters()) for a, p in AYARLAR.items()}})
print('Maskeleme ve başlangıç kontrolleri geçti.')'''

A_EGITIM = r'''def ad_(a, k, t):
    return f'{a}_{k}_t{t}'

def imza_a(a, k, t, d, T):
    return {'surum': SURUM, 'deney': '10-3a', 'ad': ad_(a, k, t), 'kaynak': KAYNAK['egitim'], 'manifest': MAN_SHA, 'ayar_ad': a, 'kol': k, 'tohum': t,
            'ayar': AYARLAR[a], 'f16': F16, 'tut': KOLLAR[k], 'olcek_ozet': T['olcek_ozet'], 'veri_ozet': d['veri_ozet'], 'liste_ozet': d['liste_ozet'],
            'baslangic': BASLANGIC[f'{a}_t{t}'], 'n_egitim': N_EGITIM, 'olay_batch': 4, 'esik': 1e-5, 'sira': 'tohum*1000+ep',
            'tavan': TAVAN, 'sabir': SABIR, 'ortam': ORTAM, 'kod': KOD}

SIRA = [(a, k, TOHUMLAR[0]) for a in AYARLAR for k in KOLLAR] + [(a, k, t) for a in AYARLAR for k in KOLLAR for t in TOHUMLAR[1:]]
OTURUM = time.strftime('%Y-%m-%d %H:%M:%S')
DOGRU = {}
t_bas = time.time()
for a, k, t in SIRA:
    ad = ad_(a, k, t)
    if SADECE_PILOT and t != TOHUMLAR[0] and not kayit_yollari(ad)['kayit'].exists():
        continue
    d = egitim_graflari('K0', N_EGITIM); T = tensorler(k)
    imza = imza_a(a, k, t, d, T)
    kk = hazir_mi(ad, imza)
    if kk is not None:
        DOGRU[ad] = kk; continue
    Y = kayit_yollari(ad)
    if not Y['imza'].exists():
        json_yaz(Y['imza'], imza)
    y_va = bolum('K0', 'val')['y']
    net = model_kur_a(AYARLAR[a], t)
    assert durum_ozeti(net.state_dict()) == imza['baslangic'], f'{ad}: başlangıç ağırlıkları beklenenle aynı değil'
    S = egit_gecmisli(net, T['tr'], T['va'], y_va, float(AYARLAR[a]['lr']), float(AYARLAR[a].get('wd', 0.0)), t, TAVAN, SABIR,
                      ckpt=str(Y['ckpt']), kimlik={'ad': ad, 'imza_sha': imza_ozeti(imza)})
    s_va = e8.graf_tahmin(net, T['va']); del net
    DOGRU[ad] = bitir(ad, imza, S, TAVAN, SABIR, y_va, {'va': (s_va, S['en_iyi'])}, {'durum': S['durum']})
    print(f"  {ad:14s} bitti: epoch {S['epoch']:2d} ({DOGRU[ad]['durma']}) | {S['duvar_s'] / S['epoch']:.1f} s/epoch | toplam {(time.time() - t_bas) / 60:.1f} dk", flush=True)
sure_tablosu({ad_(a, k, t): (f'{a}_{k}', ad_(a, k, t) in DOGRU) for a, k, t in SIRA},
             {f'{a}_{k}': DOGRU[ad_(a, k, TOHUMLAR[0])] for a in AYARLAR for k in KOLLAR}, TAVAN)
print(f'Kayıtlı: {len(DOGRU)}/{len(SIRA)}.' + (' Kalan koşular için SADECE_PILOT = False yapıp defteri baştan çalıştır.' if SADECE_PILOT and len(DOGRU) < len(SIRA) else ''))'''

A_ANALIZ = r'''if len(DOGRU) < len(SIRA):
    print(f'Karşılaştırma için bütün koşular bitmeli ({len(DOGRU)}/{len(SIRA)}). Pilotta bu beklenen durumdur.')
else:
    for a in AYARLAR:
        for t in TOHUMLAR:
            assert len({DOGRU[ad_(a, k, t)]['imza']['baslangic'] for k in KOLLAR}) == 1, f'{a} t{t}: dört kolun başlangıcı aynı değil'
    print('Veri özeti (eğitim + doğrulama + test, eski usul) 10-2 ile:', tarihsel_veri('K0', N_EGITIM))
    te, y_va = bolum('K0', 'test'), bolum('K0', 'val')['y']
    IDX = a10.idx_cek([['t103a', len(TOHUMLAR)]], B, IDX_TOHUM)['t103a']
    DAG, MET = {}, {}
    for k in KOLLAR:
        V = kol_tensorleri(te['gs'], tensorler(k)['olcek'], k)
        sifir = [j for j, o in enumerate(F16) if o not in KOLLAR[k]]
        assert all(bool((ea[:, sifir] == 0).all()) for _, _, ea, _ in V), f'{k}: test maskesi'
        for a in AYARLAR:
            for t in TOHUMLAR:
                ad = ad_(a, k, t); kk = DOGRU[ad]; Y = kayit_yollari(ad)
                sd = torch.load(izinli(Y['agirlik']), map_location='cpu', weights_only=False)['durum']
                s = test_skoru(ad, kk, 'te', te, V, lambda: model_kur_a(AYARLAR[a], t), sd)
                dd = sayim(ad, te, s)
                DAG[ad] = (nokta(dd), dagilim(dd)); MET[ad] = metrikler(te['y'], s, y_va, np.load(izinli(Y['skor']))['va'])
    L = lambda a, k: [DAG[ad_(a, k, t)] for t in TOHUMLAR]
    KOS_T = pd.DataFrame([{'ad': ad_(a, k, t), 'ayar': a, 'kol': k, 'tohum': t, **MET[ad_(a, k, t)],
                           **{x: DOGRU[ad_(a, k, t)][x] for x in ('epoch', 'en_iyi_ep', 'en_iyi_val', 'durma', 'n_adim', 'egitim_s', 'duvar_s', 'oturum')}} for a, k, t in SIRA])
    KT = KOS_T.groupby(['ayar', 'kol'], sort=False).agg(test_auc_ort=('test_auc', 'mean'), test_auc_medyan=('test_auc', 'median'), test_auc_min=('test_auc', 'min'),
                                                       test_auc_maks=('test_auc', 'max'), saflik_99_ort=('test_saflik_99', 'mean'), gercek_verim_ort=('test_verim_99', 'mean'),
                                                       en_iyi_ep_medyan=('en_iyi_ep', 'median'), tavanda_duran=('durma', lambda x: int(x.str.contains('tavan').sum()))).reset_index()
    med = lambda a, k: float(KT[(KT.ayar == a) & (KT.kol == k)].test_auc_medyan.iloc[0])
    IC = {'S128-A medyan': med('S128', 'A'), 'S128-A tutar': bool(abs(med('S128', 'A') - REF_A) <= TOL_A), 'S64-C medyan': med('S64', 'C'), 'S64-C tutar': bool(med('S64', 'C') >= ALT_C)}
    YORUM_IZNI = IC['S128-A tutar'] and IC['S64-C tutar']
    TANIM = [('B − A', 'geometri, artık yokken', ('B', 'A')), ('D − A', 'artıklar, geometri yokken', ('D', 'A')), ('C − B', 'artıklar, geometri varken', ('C', 'B')),
             ('C − D', 'geometri, artıklar varken', ('C', 'D')), ('C − A', 'altı sütunun toplamı (türetilmiş betimsel)', ('C', 'A'))]
    KARS = []
    for a in AYARLAR:
        for ad, ne, (x, y) in TANIM:
            p, lo, hi = fark(L(a, x), L(a, y), IDX); KARS.append({'ayar': a, 'karsilastirma': ad, 'anlam': ne, 'tahmin': p, 'alt': lo, 'ust': hi})
        p, lo, hi = fark(L(a, 'C'), L(a, 'B'), IDX, L(a, 'D'), L(a, 'A'))
        KARS.append({'ayar': a, 'karsilastirma': '(C − B) − (D − A)', 'anlam': 'etkileşim (AUC tavanı 1 unutulmaz)', 'tahmin': p, 'alt': lo, 'ust': hi})
    for k in KOLLAR:
        p, lo, hi = fark(L('S64', k), L('S128', k), IDX); KARS.append({'ayar': 'S64 − S128', 'karsilastirma': f'kol {k}', 'anlam': 'ayar paketi farkı (h, lr, wd birlikte)', 'tahmin': p, 'alt': lo, 'ust': hi})
    KR = pd.DataFrame(KARS).assign(yorum_izni=YORUM_IZNI)
    assert len(KOS_T) == 8 * len(TOHUMLAR) and len(KT) == 8 and len(KR) == 16
    for ad, tab in (('kosular', KOS_T), ('kollar', KT), ('karsilastirmalar_ham', KR)):
        with atomik_yol(S103 / 'tablolar' / f'{ad}.csv') as tmp:
            tab.to_csv(tmp, index=False)
    json_yaz(S103 / 'tablolar' / 'ozet.json', temiz({'surum': SURUM, 'kaynak': KAYNAK, 'yorum_izni': YORUM_IZNI, 'ic_kontrol': IC, 'kollar': KT.to_dict('records'),
             'karsilastirmalar': KARS, 'B': B, 'tohumlar': TOHUMLAR, 'zaman': time.strftime('%Y-%m-%d %H:%M:%S')}))
    print(f"=== İç kontroller: S128-A medyanı {IC['S128-A medyan']:.5f} (ölçüt {REF_A} ± {TOL_A}) → {'tuttu' if IC['S128-A tutar'] else 'TUTMADI'}; "
          f"S64-C medyanı {IC['S64-C medyan']:.5f} (ölçüt ≥ {ALT_C}) → {'tuttu' if IC['S64-C tutar'] else 'TUTMADI'}")
    print('\n=== Kollar (eski test, 5 tohum)'); print(KT.to_string(index=False, float_format=lambda v: f'{v:.5f}'))
    if not YORUM_IZNI:
        print('\nyorum_izni = False: ön kayda göre karşılaştırmalar yorumlanmaz, şekil üretilmez. Ham karşılaştırmalar karsilastirmalar_ham.csv içinde duruyor.\n'
              'Yeni tohumlarla eşik aşılabilir; bu tek başına yazılım hatası demek değildir. Eşiği değiştirme, bu çıktıyı bana gönder.')
    else:
        print('\n=== Karşılaştırmalar (test AUC, tohum ortalaması farkı; %95, düzeltilmemiş)'); print(KR.drop(columns='yorum_izni').to_string(index=False, float_format=lambda v: f'{v:+.5f}'))
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 3, figsize=(9.5, 3.1)); ax[1].sharey(ax[0])
        for i, a in enumerate(AYARLAR):
            for j, k in enumerate(KOLLAR):
                v = np.array([MET[ad_(a, k, t)]['test_auc'] for t in TOHUMLAR])
                ax[i].scatter(j + np.linspace(-0.15, 0.15, len(v)), v, s=12, color='#2a6fb0', label='tohum' if j == 0 else None)
                ax[i].plot([j - 0.28, j + 0.28], [np.median(v)] * 2, color='black', lw=1.2, label='medyan' if j == 0 else None)
                ax[i].scatter([j], [v.mean()], marker='D', s=22, facecolors='white', edgecolors='black', zorder=4, label='ortalama' if j == 0 else None)
            ax[i].set_xticks(range(4)); ax[i].set_xticklabels(['A\nF0', 'B\n+geometri', 'C\n+altısı', 'D\n+artıklar'], fontsize=7)
            ax[i].set_title(f'{a} (h = {AYARLAR[a]["h"]})', loc='left', fontsize=9)
        ax[0].set_ylabel('Eski test AUC', fontsize=8); ax[0].legend(fontsize=7, frameon=False)
        for i, (a, r_) in enumerate(zip(AYARLAR, ('#2a6fb0', '#c4622d'))):
            for j, (ad, _, (x, y)) in enumerate(TANIM[:4]):
                f_ = [MET[ad_(a, x, t)]['test_auc'] - MET[ad_(a, y, t)]['test_auc'] for t in TOHUMLAR]
                ax[2].scatter(j + (i - 0.5) * 0.3 + np.linspace(-0.05, 0.05, len(f_)), f_, s=10, color=r_, marker='os'[i], label=a if j == 0 else None)
        ax[2].axhline(0, color='#6B6B6B', lw=0.7); ax[2].set_xticks(range(4)); ax[2].set_xticklabels([x[0] for x in TANIM[:4]], fontsize=7)
        ax[2].set_title('Aynı tohumda eşli fark', loc='left', fontsize=9); ax[2].legend(fontsize=7, frameon=False)
        for x in ax:
            x.tick_params(axis='y', labelsize=7)
        fig.tight_layout(); fig.savefig(izinli(S103 / 'tablolar' / 'kollar.png', yaz=True), dpi=200); plt.show()
    print('\nTablolar:', S103 / 'tablolar')'''


def nb_a():
    c, md, code = yeni()
    md(r'''# TrackML – Aşama 10-3a (r2): girdi ayrıştırması (IN, F0 + F1-6 sütunları, T4, keşif)

**Soru.** Aynı mimaride kenar girdisi verilmediğinde, açık geometri verildiğinde ve hücre genişliği artıkları verildiğinde IN'in eski test AUC'si ne kadar değişiyor? Ön kayıt: karar kaydı §10.11 ve §10.11a.

**Tasarım.** `InteractionNetwork(3, 6, h, M = 4)`; düğüm girdisi her kolda F0. Kenar girdisi her kolda F1-6'nın altı sütunu (mutlak değer; ortalama/std yalnız eğitim olaylarından); standardizasyondan sonra kolda kullanılmayan sütunlar tam 0. Sütunlar **adla** seçilir.

| Kol | Açık sütunlar |
|---|---|
| A | yok (yalnız F0) |
| B | geometri: `deta, z0, phi_slope, dzdr` |
| C | altısı |
| D | yalnız artıklar: `v_artik_a, v_artik_b` |

İki ayar paketi: **S128** (Aşama III IN F0) ve **S64** (Aşama III IN + F1-6); h, lr ve wd birlikte değişir, aralarındaki fark saf genişlik etkisi değildir. Tohumlar 100–104, tavan 40, sabır 5: 40 koşu.

**İç kontroller:** S128-A test AUC medyanı 0,9204 ± 0,005; S64-C medyanı ≥ 0,9988. Tutmazsa `yorum_izni = False`: ham sonuçlar saklanır, karşılaştırmalar yorumlanmaz.

**Okuma sınırları.** F0 zaten r, φ, z taşıyor: B yeni bilgi değil, açık temsil ekler. Artıklar `dzdr`'den türetilen beklenen genişliği kullanır: D saf sensör bilgisi değildir. Kenar AUC'si iz bulma verimi değildir. Aralığın sıfırı kapsaması eşdeğerlik kanıtı değildir.

''' + PILOT + r'''

| Bölüm | Ne | Süre (T4) |
|---|---|---|
| 1–2 | Ortam, veri, yardımcılar, kısa sınamalar | 2–3 dk |
| 3 | Tasarım, maskeleme ve başlangıç kontrolleri | 2–3 dk |
| 4 | **Eğitim.** Önce pilot (tohum 100, 8 koşu), sonra `SADECE_PILOT = False` | pilot ölçer |
| 5 | Test skorları, iç kontroller, karşılaştırmalar | ≈ 5–10 dk |

''' + KURALLAR.replace('@DIZIN@', 'asama10_3a_r2'))
    ortak(md, code, '10-3a-r2', 'asama10_3a_r2', (A_TASARIM, A_EGITIM), (A_TASARIM, A_ANALIZ))
    md('## 3. Tasarım, maskeleme ve başlangıç kontrolleri')
    code(ANAHTAR); code(SURE); code(A_TASARIM)
    md('## 4. Eğitim\nHer koşunun imzası (sürüm, eğitim kodu özeti, manifest, ayar, kol, ölçek, veri, başlangıç ağırlığı, bütçe, ortam) eğitimden önce yazılır ve checkpoint\'e de girer.')
    code(A_EGITIM)
    md('## 5. Test skorları ve karşılaştırmalar (eski test, keşif)\nTohum ortalaması farkı; hiyerarşik olay × tohum bootstrap\'ı (B = 50.000; bütün kollar aynı olay ağırlıklarını ve tohum indekslerini paylaşır).')
    code(A_ANALIZ)
    md('## Sonraki adım\nPilottan sonra Bölüm 3–4\'ün, bütün koşular bitince Bölüm 5\'in çıktısını bana gönder.')
    return c


# =====================================================================================================================
# 10-3b
# =====================================================================================================================
B_TASARIM = r'''MODELLER = [('K0', 'in', 'III'), ('K0', 'in_qed', 'a6'), ('K0', 'in_qed_c3', 'a6'), ('K0', 'qen', '8a'), ('K0', 'qen_c1', '8a'),
            ('K0', 'qen_c2_esayar', '8a'), ('K0', 'qen_c3', '8a'), ('K3a', 'qen', '9-2'), ('K3a', 'qen_c1', '9-2')]
TOHUMLAR = list(range(200, 210))
TAVAN, SABIR_UZUN, SABIR_KISA = 120, 20, 5
YUKSEK, SICRAMA, YAKIN, SICRAMA_ATLA = 0.02, 0.02, 0.001, 5
AYAR_B, REF = {}, {}
for K, m, kay in MODELLER:
    if kay == 'III':
        p, q = ayar_final(m, 'III'); v = q.val_auc.tolist()
        kontrol_in8a(p)
    else:
        p = ayar_manifest(kay, m, K); v = [r['val_auc_kayit'] for _, r in manifest_kosulari(kay, m, K)]
    assert len(v) == 5, f'{kay}:{m}:{K}: referans için 5 tohum bekleniyordu, {len(v)} var'
    AYAR_B[(K, m)] = p; REF[(K, m)] = float(np.median(v))
assert AYAR_B[('K0', 'qen_c2_esayar')] == AYAR_B[('K0', 'qen')], 'C2e ayarı QEN ayarıyla aynı olmalı (eş ayar)'
TASARIM = pd.DataFrame([{'K': K, 'model': m, 'ayar_kaynagi': kay, 'ayar': AYAR_B[(K, m)], 'ref_val_40': REF[(K, m)], 'yuksek_esigi': REF[(K, m)] + YUKSEK} for K, m, kay in MODELLER])
print(TASARIM.to_string(index=False))
json_yaz(S103 / 'kontrol' / 'tasarim.json', temiz({'surum': SURUM, 'tasarim': TASARIM.to_dict('records'), 'tohumlar': TOHUMLAR, 'tavan': TAVAN, 'sabir_uzun': SABIR_UZUN, 'sabir_kisa': SABIR_KISA}))

def model_kur_b(K, m, t):
    torch.manual_seed(t)
    return a10.model_kur(m, AYAR_B[(K, m)], t).to(DEV)

def ad_(K, m, t):
    return f'{K}_{m}_t{t}'

def imza_b(K, m, t, d):
    return {'surum': SURUM, 'deney': '10-3b', 'ad': ad_(K, m, t), 'kaynak': KAYNAK['egitim'], 'manifest': MAN_SHA, 'K': K, 'model': m, 'tohum': t, 'ayar': AYAR_B[(K, m)],
            'n_egitim': N_EGITIM, 'veri_ozet': d['veri_ozet'], 'liste_ozet': d['liste_ozet'], 'olay_batch': 4, 'esik': 1e-5, 'sira': 'tohum*1000+ep',
            'tavan': TAVAN, 'sabir_uzun': SABIR_UZUN, 'sabir_kisa': SABIR_KISA, 'ortam': ORTAM, 'kod': KOD}

DOGRU = {}
def kos_b(K, m, t):
    ad = ad_(K, m, t)
    d = egitim_graflari(K, N_EGITIM); imza = imza_b(K, m, t, d)
    kk = hazir_mi(ad, imza)
    if kk is not None:
        DOGRU[ad] = kk; return kk, False
    Y = kayit_yollari(ad)
    if not Y['imza'].exists():
        json_yaz(Y['imza'], imza)
    va, p = bolum(K, 'val'), AYAR_B[(K, m)]
    net = model_kur_b(K, m, t); bas = durum_ozeti(net.state_dict())
    S = egit_gecmisli(net, egitim_tensor(d), va['V'], va['y'], float(p['lr']), float(p.get('wd', 0.0)), t, TAVAN, SABIR_UZUN, ckpt=str(Y['ckpt']),
                      kimlik={'ad': ad, 'imza_sha': imza_ozeti(imza)}, sabir_kisa=SABIR_KISA)
    s_u = e8.graf_tahmin(net, va['V']); net.load_state_dict(S['kisa']['durum']); s_k = e8.graf_tahmin(net, va['V']); del net
    kisa = {k: v for k, v in S['kisa'].items() if k != 'durum'}
    ayni = durum_ozeti(S['durum']) == durum_ozeti(S['kisa']['durum'])
    assert kisa['epoch'] <= S['epoch'] and kisa['en_iyi_ep'] <= kisa['epoch'] and kisa['en_iyi'] <= S['en_iyi'] + 1e-12, f'{ad}: iki kol tutarsız'
    assert ayni == (kisa['en_iyi_ep'] == S['en_iyi_ep']) and (not ayni or np.array_equal(s_u, s_k)), f'{ad}: aynı epoch seçildi ama ağırlık ya da skor farklı'
    kk = bitir(ad, imza, S, TAVAN, SABIR_UZUN, va['y'], {'va_u': (s_u, S['en_iyi']), 'va_k': (s_k, kisa['en_iyi'])},
               {'uzun': S['durum'], 'kisa': S['kisa']['durum']}, {'kisa': kisa, 'ayni_agirlik': ayni, 'baslangic': bas})
    DOGRU[ad] = kk
    return kk, True
print('Tasarım hazır.')'''

B_ESDEGER = r'''K_, m_, t_ = 'K0', 'qen_c3', TOHUMLAR[0]
kk, _ = kos_b(K_, m_, t_)
yol = S103 / 'kontrol' / 'esdegerlik.json'
imza_k = norm([SURUM, KAYNAK['egitim'], kk['agirlik_sha'], MAN_SHA, ORTAM])
if yol.exists() and oku_json(yol)['imza'] == imza_k:
    ES = oku_json(yol)['sonuc']
else:
    d = egitim_graflari(K_, N_EGITIM); va = bolum(K_, 'val'); p = AYAR_B[(K_, m_)]
    net = model_kur_b(K_, m_, t_)
    b = e8.graf_egit8(net, egitim_tensor(d), va['V'], va['y'], float(p['lr']), float(p.get('wd', 0.0)), t_, dg.auc, maks_epoch=TAVAN, sabir=SABIR_KISA, yazdir=lambda *x: None)
    sd = torch.load(izinli(kayit_yollari(ad_(K_, m_, t_))['agirlik']), map_location='cpu', weights_only=False)['kisa']
    ES = {'epoch': [int(b['epoch']), int(kk['kisa']['epoch'])], 'en_iyi_ep': [int(b['en_iyi_epoch']), int(kk['kisa']['en_iyi_ep'])],
          'en_iyi_val': [float(b['val_auc_en_iyi']), float(kk['kisa']['en_iyi'])], 'agirlik_birebir': durum_ozeti(net.state_dict()) == durum_ozeti(sd), 'ek_egitim_s': b['egitim_s']}
    ES['birebir'] = bool(all(ES[k][0] == ES[k][1] for k in ('epoch', 'en_iyi_ep', 'en_iyi_val')) and ES['agirlik_birebir'])
    json_yaz(yol, {'imza': imza_k, 'sonuc': ES}); del net
print(f"Eşdeğerlik: birebir = {ES['birebir']} (durma epoch'u {ES['epoch']}, en iyi epoch {ES['en_iyi_ep']}, ağırlık {ES['agirlik_birebir']})")
assert ES['birebir'], 'Sabır 5 kolu standart sabır 5 eğitimiyle birebir aynı değil. Durdu; bu çıktıyı bana gönder.' '''

B_EGITIM = r'''SIRA = [(K, m, TOHUMLAR[0]) for K, m, _ in MODELLER] + [(K, m, t) for KK in ('K0', 'K3a') for t in TOHUMLAR[1:] for K, m, _ in MODELLER if K == KK]
t_bas = time.time()
for K, m, t in SIRA:
    if SADECE_PILOT and t != TOHUMLAR[0] and not kayit_yollari(ad_(K, m, t))['kayit'].exists():
        continue
    kk, yeni_ = kos_b(K, m, t)
    if yeni_:
        print(f"  {kk['ad']:22s} bitti: epoch {kk['epoch']:3d} ({kk['durma']}); sabır {SABIR_KISA} kolu epoch {kk['kisa']['epoch']:3d} | {kk['duvar_s'] / kk['epoch']:.1f} s/epoch | "
              f"toplam {(time.time() - t_bas) / 3600:.2f} sa", flush=True)
sure_tablosu({ad_(K, m, t): (f'{K}_{m}', ad_(K, m, t) in DOGRU) for K, m, t in SIRA}, {f'{K}_{m}': DOGRU[ad_(K, m, TOHUMLAR[0])] for K, m, _ in MODELLER}, TAVAN)
print(f'Kayıtlı: {len(DOGRU)}/{len(SIRA)}.' + (' Kalan koşular için SADECE_PILOT = False yapıp defteri baştan çalıştır.' if SADECE_PILOT and len(DOGRU) < len(SIRA) else ''))'''

B_ANALIZ = r'''def sicramalar(g):
    v = [x['val'] for x in g]
    return [e + 1 for e in range(max(SICRAMA_ATLA, 1), len(v)) if v[e] >= max(v[:e]) + SICRAMA]
def yakin_ep(g):
    v = [x['val'] for x in g]
    return next(i + 1 for i, x in enumerate(v) if x >= max(v) - YAKIN)

if len(DOGRU) < len(SIRA):
    print(f'Karşılaştırma için bütün koşular bitmeli ({len(DOGRU)}/{len(SIRA)}). Pilotta bu beklenen durumdur.')
else:
    for K in ('K0', 'K3a'):
        print(f'{K} veri özeti (eski usul) 10-2 ile:', tarihsel_veri(K, N_EGITIM))
    IDX = a10.idx_cek([['t103b', len(TOHUMLAR)]], B, IDX_TOHUM)['t103b']
    DAG, SAT = {}, []
    for K, m, t in sorted(SIRA, key=lambda x: (x[0], [q[:2] for q in MODELLER].index((x[0], x[1])), x[2])):
        ad = ad_(K, m, t); kk = DOGRU[ad]; te, y_va = bolum(K, 'test'), bolum(K, 'val')['y']; Y = kayit_yollari(ad)
        W_ = torch.load(izinli(Y['agirlik']), map_location='cpu', weights_only=False); f = np.load(izinli(Y['skor']))
        r = {'ad': ad, 'K': K, 'model': m, 'tohum': t}
        s = {kol: test_skoru(ad, kk, kol, te, te['V'], lambda: model_kur_b(K, m, t), W_[kol]) for kol in ('kisa', 'uzun')}
        assert not kk['ayni_agirlik'] or np.array_equal(s['kisa'], s['uzun']), f'{ad}: aynı ağırlık, farklı test skoru'
        for kol, bilgi, va_ad in (('kisa', kk['kisa'], 'va_k'), ('uzun', {'epoch': kk['epoch'], 'en_iyi_ep': kk['en_iyi_ep'], 'en_iyi': kk['en_iyi_val'], 'n_adim': kk['n_adim'], 'neden': kk['durma']}, 'va_u')):
            dd = sayim(f'{ad}_{kol}', te, s[kol]); DAG[(K, m, t, kol)] = (nokta(dd), dagilim(dd))
            r |= {f'{kol}_{k}': v for k, v in metrikler(te['y'], s[kol], y_va, f[va_ad]).items() if k != 'val_auc'}
            r |= {f'{kol}_{k}': bilgi[k] for k in ('epoch', 'en_iyi_ep', 'n_adim', 'neden')} | {f'{kol}_en_iyi_val': bilgi['en_iyi']}
        esik, sc = REF[(K, m)] + YUKSEK, sicramalar(kk['gecmis'])
        r |= {'test_auc_farki': r['uzun_test_auc'] - r['kisa_test_auc'], 'ayni_agirlik': kk['ayni_agirlik'], 'kisa_yuksek': r['kisa_en_iyi_val'] >= esik, 'uzun_yuksek': r['uzun_en_iyi_val'] >= esik,
              'n_sicrama': len(sc), 'ilk_sicrama_ep': sc[0] if sc else np.nan, 'kisa_durustan_sonra_sicrama': any(e > r['kisa_epoch'] for e in sc),
              'yakin_ep': yakin_ep(kk['gecmis']), 'yakin_s': sum(x['s'] for x in kk['gecmis'][:yakin_ep(kk['gecmis'])]), 'egitim_s': kk['egitim_s'], 'duvar_s': kk['duvar_s']}
        SAT.append(r)
    TT = pd.DataFrame(SAT)
    L = lambda K, m, kol: [DAG[(K, m, t, kol)] for t in TOHUMLAR]
    MOD_T, ORAN_T = [], []
    for K, m, _ in MODELLER:
        q = TT[(TT.K == K) & (TT.model == m)]
        p, lo, hi = fark(L(K, m, 'uzun'), L(K, m, 'kisa'), IDX)
        r = {'K': K, 'model': m, 'uzun_eksi_kisa': p, 'alt': lo, 'ust': hi}
        for kol in ('kisa', 'uzun'):
            r |= {f'{kol}_test_ort': q[f'{kol}_test_auc'].mean(), f'{kol}_test_medyan': q[f'{kol}_test_auc'].median(), f'{kol}_saflik_99_ort': q[f'{kol}_test_saflik_99'].mean(),
                  f'{kol}_gercek_verim_ort': q[f'{kol}_test_verim_99'].mean(), f'{kol}_epoch_medyan': q[f'{kol}_epoch'].median()}
            n_y = int(q[f'{kol}_yuksek'].sum()); w = wilson(n_y, len(q))
            ORAN_T.append({'K': K, 'model': m, 'kol': f'sabır {SABIR_KISA if kol == "kisa" else SABIR_UZUN}', 'ref_val_40': REF[(K, m)], 'esik': REF[(K, m)] + YUKSEK, 'yuksek': n_y, 'n': len(q),
                           'oran': n_y / len(q), 'wilson_alt': w[0], 'wilson_ust': w[1]})
        MOD_T.append(r | {'ayni_agirlik': int(q.ayni_agirlik.sum()), 'sonradan_yuksek': int((q.uzun_yuksek & ~q.kisa_yuksek).sum()), 'sicrama_olan': int((q.n_sicrama > 0).sum()),
                          'kisa_sonrasi_sicrama': int(q.kisa_durustan_sonra_sicrama.sum()), 'uzun_tavanda': int(q.uzun_neden.str.contains('tavan').sum())})
    MT, OT = pd.DataFrame(MOD_T), pd.DataFrame(ORAN_T)
    CIFT = [('K0', 'in_qed', 'in_qed_c3'), ('K0', 'qen', 'qen_c2_esayar'), ('K0', 'qen', 'qen_c3'), ('K0', 'qen', 'qen_c1'), ('K3a', 'qen', 'qen_c1')]
    CF = []
    for K, a_, b_ in CIFT:
        r = {'K': K, 'cift': f'{a_} − {b_}'}
        for kol in ('kisa', 'uzun'):
            p, lo, hi = fark(L(K, a_, kol), L(K, b_, kol), IDX); r |= {kol: p, f'{kol}_alt': lo, f'{kol}_ust': hi}
        p, lo, hi = fark(L(K, a_, 'uzun'), L(K, b_, 'uzun'), IDX, L(K, a_, 'kisa'), L(K, b_, 'kisa'))
        CF.append(r | {'degisim': p, 'degisim_alt': lo, 'degisim_ust': hi})
    CFT = pd.DataFrame(CF)
    # ortak güncelleme noktalarında doğrulama: duran koşular sessizce çıkarılmaz
    OG = []
    for K, m, _ in MODELLER:
        gs_ = [DOGRU[ad_(K, m, t)]['gecmis'] for t in TOHUMLAR]
        for e in [x for x in (5, 10, 20, 30, 40, 60, 80, 100, 120) if x <= TAVAN]:
            akt = [g[e - 1]['val'] for g in gs_ if len(g) >= e]
            OG.append({'K': K, 'model': m, 'epoch': e, 'n_adim': e * math.ceil(N_EGITIM / 4), 'surende': len(akt), 'val_medyan_surende': np.median(akt) if akt else np.nan,
                       'en_iyi_val_medyan_hepsi': np.median([max(x['val'] for x in g[:e]) for g in gs_]), 'egitim_s_medyan_hepsi': np.median([sum(x['s'] for x in g[:e]) for g in gs_])})
    OG = pd.DataFrame(OG)
    assert (len(TT), len(MT), len(OT), len(CFT)) == (len(SIRA), len(MODELLER), 2 * len(MODELLER), len(CIFT))
    GE = pd.DataFrame([{'ad': ad, **g} for ad, kk in DOGRU.items() for g in kk['gecmis']])
    for ad, tab in (('tohumlar', TT), ('modeller', MT), ('oranlar', OT), ('ciftler', CFT), ('ortak_guncelleme', OG), ('gecmis', GE)):
        with atomik_yol(S103 / 'tablolar' / f'{ad}.csv') as tmp:
            tab.to_csv(tmp, index=False)
    json_yaz(S103 / 'tablolar' / 'ozet.json', temiz({'surum': SURUM, 'kaynak': KAYNAK, 'esdegerlik': ES, 'modeller': MOD_T, 'oranlar': ORAN_T, 'ciftler': CF, 'B': B, 'tohumlar': TOHUMLAR,
                                                     'zaman': time.strftime('%Y-%m-%d %H:%M:%S')}))
    f5 = lambda v: f'{v:.5f}'
    print(f'\n=== Modeller: sabır {SABIR_UZUN} − sabır {SABIR_KISA} (eski test AUC, eşli tohum ortalaması, %95 düzeltilmemiş)')
    print(MT[['K', 'model', 'kisa_test_ort', 'uzun_test_ort', 'uzun_eksi_kisa', 'alt', 'ust', 'kisa_epoch_medyan', 'uzun_epoch_medyan', 'ayni_agirlik', 'uzun_tavanda']].to_string(index=False, float_format=f5))
    print(MT[['K', 'model', 'kisa_saflik_99_ort', 'kisa_gercek_verim_ort', 'uzun_saflik_99_ort', 'uzun_gercek_verim_ort', 'sonradan_yuksek', 'sicrama_olan', 'kisa_sonrasi_sicrama']].to_string(index=False, float_format=f5))
    print('\n=== Yüksek tohum oranı (her model KENDİ geçmiş medyanına göre; modeller bu oranla sıralanmaz; Wilson aralıkları eşli test değildir)')
    print(OT.to_string(index=False, float_format=lambda v: f'{v:.4f}'))
    print('\n=== Model farkları iki kolda ve değişimi (eski test AUC)'); print(CFT.to_string(index=False, float_format=lambda v: f'{v:+.5f}'))
    print('\n=== QEN ve C2e, ortak güncelleme sayılarında doğrulama AUC (K0)')
    print(OG[(OG.K == 'K0') & OG.model.isin(['qen', 'qen_c2_esayar'])].to_string(index=False, float_format=f5))
    yk = TT[TT.K == 'K0'].pivot(index='tohum', columns='model', values='yakin_ep')
    print(f"\n=== Kendi en iyisinin {YAKIN} yakınına ilk epoch: QEN medyan {yk.qen.median():.0f}, C2e medyan {yk.qen_c2_esayar.median():.0f} "
          '(düşük düzeyde erken yerleşen model bu ölçüde hızlı görünebilir; ortak güncelleme tablosuyla birlikte okunur)')
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(3, 3, figsize=(7.2, 6.6), sharex=True)
    for ax, (K, m, _) in zip(axs.flat, MODELLER):
        for t in TOHUMLAR:
            kk = DOGRU[ad_(K, m, t)]; g = kk['gecmis']
            ax.plot([x['epoch'] for x in g], [x['val'] for x in g], lw=0.7, alpha=0.7); ax.scatter([kk['kisa']['epoch']], [g[kk['kisa']['epoch'] - 1]['val']], s=6, color='black', zorder=3)
        ax.axhline(REF[(K, m)], color='#6B6B6B', ls='--', lw=0.7); ax.axhline(REF[(K, m)] + YUKSEK, color='#b03a2e', ls=':', lw=0.7)
        ax.set_title(f'{m}, {K}', loc='left', fontsize=8); ax.tick_params(labelsize=7)
    for ax in axs[-1]:
        ax.set_xlabel('Epoch', fontsize=8)
    for ax in axs[:, 0]:
        ax.set_ylabel('Doğrulama AUC', fontsize=8)
    fig.suptitle('Kesikli: özgün 40 epoch doğrulama medyanı; noktalı: +0,02; siyah nokta: sabır 5 durma anı', fontsize=7, x=0.01, ha='left')
    fig.tight_layout(); fig.savefig(izinli(S103 / 'tablolar' / 'egriler.png', yaz=True), dpi=200); plt.show()
    print('Tablolar:', S103 / 'tablolar')'''


def nb_b():
    c, md, code = yeni()
    md(r'''# TrackML – Aşama 10-3b (r2): sabır deneyi (sabır 5 ile 20, tavan 120, T4, keşif)

**Soru.** Durdurma kuralı (sabır 5 ya da 20) model AUC'lerini ve model farklarını ne kadar değiştiriyor? Kendi geçmişine göre yüksek doğrulama AUC'sine ulaşan tohumlar ne sıklıkta? Ön kayıt: karar kaydı §10.11 ve §10.11a.

**Tasarım.** K0'da `in`, `in_qed`, `in_qed_c3`, `qen`, `qen_c1`, `qen_c2_esayar`, `qen_c3`; K3a'da `qen`, `qen_c1`. N = 200, tohumlar 200–209, 90 koşu. Her koşu sabır 20 ve **en çok** 120 epoch ile eğitilir; çoğu daha erken duracaktır.

**Tek koşudan iki kol.** Sabır 5 kolu aynı koşunun önüdür: sayaç ilk kez 5'e ulaştığında o ana kadarki en iyi ağırlık saklanır (tavana dolmadan ulaşılırsa tavandaki durum). İki kol bir eğitim yolunu paylaşır, bağımsız örnek değildir. Bölüm 4 bunu bir koşuda standart `graf_egit8` ile birebir sınar.

**Hedefler.** (1) Aynı tohumda sabır 20 − sabır 5 (eski test AUC, eşli) ve model farklarının değişimi. (2) *Yüksek tohum*: en iyi doğrulama AUC'si ≥ modelin **kendi** özgün medyanı + 0,02; modeller bu oranla sıralanmaz. *Sıçrama*: bir epoch'ta önceki en iyiyi en az 0,02 aşma (ilk 5 epoch hariç); ilk sıçramanın epoch'u ve sabır 5'ten sonra olup olmadığı. (3) QEN ile C2e: ortak güncelleme sayılarında doğrulama AUC'si, her noktada kaç koşunun sürdüğüyle.

**Okuma sınırları.** Aynı tohum numarası farklı mimarilerde aynı başlangıç demek değildir. Tohum sayısı 10; 0/10'un Wilson üst sınırı ≈ %28. QEN − C2e farkının uzun sabırda azalması kuantum katmanının hızlı öğrendiğini tek başına göstermez. K3a'da C2e ve C3 yok.

''' + PILOT + r'''

| Bölüm | Ne | Süre (T4) |
|---|---|---|
| 1–2 | Ortam, veri, yardımcılar, kısa sınamalar | 2–3 dk |
| 3 | Tasarım: ayarlar, referanslar | 1 dk |
| 4 | Eşdeğerlik kontrolü (`qen_c3`, K0, tohum 200; bir ek eğitim) | 5–10 dk |
| 5 | **Eğitim.** Önce pilot (tohum 200, 9 koşu), sonra `SADECE_PILOT = False` | pilot ölçer |
| 6 | Test skorları, karşılaştırmalar, öğrenme eğrileri | ≈ 10–15 dk |

''' + KURALLAR.replace('@DIZIN@', 'asama10_3b_r2'))
    ortak(md, code, '10-3b-r2', 'asama10_3b_r2', (B_TASARIM,), (B_TASARIM, B_ANALIZ))
    md('## 3. Tasarım\nAyarlar ve referans medyanları kayıtlardan; sonuçlardan önce sabit.')
    code(ANAHTAR); code(SURE); code(B_TASARIM)
    md('## 4. Eşdeğerlik kontrolü\nSabır 5 kolu, aynı model ve tohumun standart sabır 5 eğitimiyle **birebir** aynı olmalı (durma epoch\'u, en iyi epoch, doğrulama AUC\'si, ağırlıklar).')
    code(B_ESDEGER)
    md('## 5. Eğitim\nÖnce tohum 200\'ün dokuz koşusu (pilot), sonra K0, en son K3a.')
    code(B_EGITIM)
    md('## 6. Test skorları ve karşılaştırmalar (eski test ve doğrulama, keşif)\nHiyerarşik olay × tohum bootstrap\'ı (B = 50.000; iki kol ve bütün modeller aynı olay ağırlıklarını ve tohum indekslerini paylaşır).')
    code(B_ANALIZ)
    md('## Sonraki adım\nPilottan sonra Bölüm 3–5\'in, bütün koşular bitince Bölüm 6\'nın çıktısını bana gönder.')
    return c


# =====================================================================================================================
# 10-3c
# =====================================================================================================================
C_T0 = r'''CALISTIR = {'T1': True, 'T5': True, 'T3': True, 'T4': True, 'T2_in_qed': True, 'T2_8198': True}   # False: bölüm atlanır ve "atlandı" diye kaydedilir
TAB = S103 / 'tablolar'
def ag_net(model, ayar, tohum, sd):
    torch.manual_seed(tohum)
    net = a10.model_kur(model, ayar, tohum)
    net.load_state_dict(sd, strict=True)
    return net.to(DEV).eval()

def olay_auc(d):
    """Olay içi AUC = C[i, i] / (P_i · N_i); iki sınıfı birden taşımayan olay NaN."""
    pn = d['P'] * d['Nn']
    return np.where(pn > 0, np.diag(d['C']) / np.maximum(pn, 1), np.nan)

def tablo_yaz(ad, tab):
    with atomik_yol(TAB / f'{ad}.csv') as tmp:
        tab.to_csv(tmp, index=False)

def bolum_yaz(ad, durum, satir=None, **icerik):
    """Her bölüm başlarken "çalışıyor", biterken "tamam" yazar; son hücre bunları dosyadan toplar. Yarıda kalan bölümde eski başarılı kayıt kalmaz."""
    json_yaz(TAB / f'{ad}.json', temiz({'surum': SURUM, 'kaynak': KAYNAK, 'bolum': ad, 'durum': durum, 'satir': satir or {}, 'zaman': time.strftime('%Y-%m-%d %H:%M:%S'), 'ortam': ORTAM, **icerik}))
    print(f'{ad}: {durum}', satir or '')

def manifest_agirligi(r):
    """Manifestteki model dosyası: SHA-256 doğrulanır, seçilmiş ağırlık döner."""
    f = Path(KOK, r['yol']); assert dosya_ozeti(f) == r['sha256'], f'{f.name}: manifestteki özetle aynı değil'
    o = yukle(f); return a10.agirliklar(o)[0], o
print('Hazır.')'''

C_T1 = r'''if not CALISTIR['T1']:
    bolum_yaz('t1', 'atlandı')
else:
    bolum_yaz('t1', 'çalışıyor')
    te = bolum('K0', 'test'); T1, OL, GIRDI1 = [], [], {}
    for m in ('in_qed', 'in_qed_c3'):
        i = f'a6:{m}:t0'; r = KOS[i]; ad = f'a6_{m}_t0'
        kaynak = {'ilk skor': Path(SONUC_DIZIN[r['tablo']]) / 'skorlar' / f"{r['kosu']}.npz", 'uzun kayıt': S102 / 'tamamlanan' / f'{ad}.json',
                  'uzun checkpoint': S102 / 'ckpt' / f'{ad}.pt', 'uzun skor': S102 / 'skorlar' / f'{ad}.npz'}
        for ne, f in kaynak.items():
            assert f.is_file(), f'{i}: {ne} bulunamadı ({f}). Durdu.'
        sd0, o0 = manifest_agirligi(r); k1 = oku_json(kaynak['uzun kayıt']); o1 = yukle(kaynak['uzun checkpoint'])
        assert k1['id'] == i and k1['imza']['manifest'] == MAN_SHA and int(o1['epoch']) == int(k1['epoch_son']), f'{i}: 10-2 kaydı bu koşuya ait değil'
        assert dosya_ozeti(kaynak['uzun skor']) == k1['skor_sha'], f'{i}: 10-2 skor dosyası özeti'
        kayit = {'ilk': (np.load(izinli(kaynak['ilk skor']))['skor'], r['test_auc_kayit']), 'uzun': (np.load(izinli(kaynak['uzun skor']))['te'], k1['test_auc_uzun'])}
        sat = {'model': m, 'tohum': 0}; GIRDI1[i] = {'ilk model': r['sha256']} | {ne: dosya_ozeti(f) for ne, f in kaynak.items()}
        D = {}
        for b, sd, o in (('ilk', sd0, o0), ('uzun', o1['durum'], o1)):
            s = np.asarray(e8.graf_tahmin(ag_net(m, r['ayar'], 0, sd), te['V']), np.float32); ks, ka = kayit[b]
            assert s.shape == np.shape(ks) == te['y'].shape and np.isfinite(s).all() and np.isfinite(ks).all(), f'{i} {b}: skor şekli ya da sonluluğu'
            D[b] = sayim(f't1_{m}_{b}', te, s); assert abs(nokta(D[b]) - dg.auc(te['y'], s)) < 1e-9, f'{i} {b}: sayım (önbellek)'
            sat |= {f'son_epoch_{b}': int(o['epoch']), f'secilen_epoch_{b}': int(o['epoch']) - int(o['bekle']), f'auc_{b}': nokta(D[b]),
                    f'skor_farki_{b}': float(np.abs(s - ks).max()), f'auc_farki_{b}': abs(dg.auc(te['y'], s) - ka)}
        sat['tutar'] = all(sat[f'skor_farki_{b}'] <= 1e-4 and sat[f'auc_farki_{b}'] <= 1e-5 for b in D)
        a0, a1 = olay_auc(D['ilk']), olay_auc(D['uzun']); f_ = (a1 - a0)[np.isfinite(a1 - a0)]; kn = np.bincount(te['o'], minlength=N_TEST)
        sat |= {'n_olay': N_TEST, 'n_olay_NA': int(N_TEST - len(f_)), 'havuz_fark': sat['auc_uzun'] - sat['auc_ilk'], 'olay_ici_fark_ort': f_.mean(), 'olay_ici_fark_medyan': np.median(f_),
                'q05': np.quantile(f_, .05), 'q25': np.quantile(f_, .25), 'q75': np.quantile(f_, .75), 'en_kotu_%5_ort': np.sort(f_)[:max(1, math.ceil(.05 * len(f_)))].mean(),
                'artan_orani': (f_ > 0).mean(), 'artan_0_01_orani': (f_ > 0.01).mean(), 'azalan_0_01_orani': (f_ < -0.01).mean()}
        T1.append(sat)
        OL += [{'model': m, 'olay': test[j], 'n_kenar': int(kn[j]), 'pozitif': int(D['ilk']['P'][j]), 'auc_ilk': a0[j], 'auc_uzun': a1[j], 'fark': a1[j] - a0[j]} for j in range(N_TEST)]
    T1T, T1O = pd.DataFrame(T1), pd.DataFrame(OL)
    print(T1T.T.to_string(header=False, float_format=lambda v: f'{v:.6g}'))
    assert T1T.tutar.all(), 'Kayıtlı ağırlıklardan üretilen skorlar kayıtla ölçüt içinde aynı değil. Durdu; bu çıktıyı bana gönder.'
    assert len(T1T) == 2 and len(T1O) == 2 * N_TEST
    tablo_yaz('t1_ozet', T1T); tablo_yaz('t1_olay', T1O); bolum_yaz('t1', 'tamam', {'ozet': len(T1T), 'model_olay': len(T1O)}, ozet=T1, girdiler=GIRDI1)'''

C_T5 = r'''def in_paketleri(K, N):
    """Paketler tamamlanma kaydından seçilir (dosya deseniyle değil: K0 N = 1.000 tohum 4 için iki paket var) ve SHA-256 ile doğrulanır."""
    ana, ek = (Path(SONUC_8), '') if K == 'K0' else (Path(SONUC_9), f'{K}_'); out = {}
    for t in range(5):
        ad = f'in_F0_{ek}n{N}_t{t}_ana'; r = oku_json(ana / 'tamamlanan' / f'{ad}.json'); b, e = r['baglam'], r['egitim']
        assert (b['model'], b['ozellik'], b['n_egitim_olay'], b['tohum'], b['etiket'], b.get('kosul', 'K0')) == ('in', 'F0', N, t, 'ana', K), f'{ad}: bağlam'
        assert r['kosu'].startswith(ad + '_'), f"{ad}: koşu adı {r['kosu']}"
        p = ana / 'modeller' / f"{r['kosu']}.pt"; gor = lambda x: str(x).split('/sonuclar/', 1)[-1]        # proje köküne göre göreli yol
        es = [h for f, h in zip(e['dosyalar'], e['sha256'], strict=True) if gor(f) == gor(p)]
        assert len(es) == 1 and dosya_ozeti(p) == es[0], f'{p.name}: tamamlanma kaydındaki özetle aynı değil'
        out[t] = {'yol': p, 'baglam': b, 'test_auc': float(r['test']['satir']['test_auc'])}
    return out

if not CALISTIR['T5']:
    bolum_yaz('t5', 'atlandı')
else:
    bolum_yaz('t5', 'çalışıyor')
    N_IN = 1000
    P = {('K0', N_IN): in_paketleri('K0', N_IN), ('K1', N_IN): in_paketleri('K1', N_IN), ('K1', N_EGITIM): in_paketleri('K1', N_EGITIM)}
    P[('K0', N_EGITIM)] = {t: {'yol': f, 'baglam': None, 'test_auc': a} for t, (f, a) in kontrol_in8a(ayar_final('in', 'III')[0]).items()}
    for t in range(5):
        b0, b1 = P[('K0', N_IN)][t]['baglam'], P[('K1', N_IN)][t]['baglam']
        assert (b0['egitim_listesi'], b0['ayar'], b0['girdi']['dugum'], b0['girdi']['dugum_olcek']) == (b1['egitim_listesi'], b1['ayar'], b1['girdi']['dugum'], b1['girdi']['dugum_olcek']), f't{t}: K0/K1 eğitim listesi, ayar ya da F0 ölçeği farklı'
    g0_, g1_ = bolum('K0', 'test'), bolum('K1', 'test'); y0, y1 = g0_['y'], g1_['y']

    def anahtar(g):
        h, e = g['hit_id'].astype(np.int64), g['kenar_i']
        assert ((h >= 0) & (h < (1 << 31))).all()
        a = h[e[:, 0]] * (1 << 31) + h[e[:, 1]]
        assert len(np.unique(a)) == len(a), f"{g['meta']['olay']}: yinelenen kenar"
        return a
    O0, O1, EK = [], [], []; k0 = k1 = 0
    for a_, b_ in zip(g0_['gs'], g1_['gs']):
        assert a_['meta']['olay'] == b_['meta']['olay']
        u, v = anahtar(a_), anahtar(b_); _, i0, i1 = np.intersect1d(u, v, return_indices=True)
        i1 = i1[np.argsort(i0)]; i0 = np.sort(i0)                      # K0 kenar sırası
        O0.append(k0 + i0); O1.append(k1 + i1); m_ = np.ones(len(v), bool); m_[i1] = False; EK.append(k1 + np.flatnonzero(m_)); k0 += len(u); k1 += len(v)
    O0, O1, EK = map(np.concatenate, (O0, O1, EK))
    KOSUL = {'K0 kenarlarının hepsi K1\'de': len(O0) == len(y0), 'ortak kenarlarda etiket aynı': bool(np.array_equal(y0[O0], y1[O1])),
             'ortak + ek = K1': len(O1) + len(EK) == len(y1), 'ek kenarların hepsi negatif': bool(len(EK) > 0 and (y1[EK] == 0).all())}
    print(f'K0 test kenarı {len(y0):,} ({int(y0.sum()):,} pozitif), K1 {len(y1):,} ({int(y1.sum()):,} pozitif); ortak {len(O0):,}, yalnız K1 {len(EK):,}'); print(KOSUL)
    KOSUL_OK = all(KOSUL.values())
    neg_o, neg_e = O1[y1[O1] == 0], EK[y1[EK] == 0]; poz_o = O1[y1[O1] == 1]; w = len(neg_o) / max(len(neg_o) + len(neg_e), 1)
    ort0 = {'y': y0[O0], 'o': g0_['o'][O0], 'olaylar': list(test)}; ort1 = {'y': y1[O1], 'o': g1_['o'][O1], 'olaylar': list(test)}
    GRUPLAR = {'ortak_poz': poz_o, 'ortak_neg': neg_o, 'ek_neg': neg_e, 'tum_ek': EK}; YUZDE = (1, 5, 50, 95, 99)
    T5, DG = [], {}
    for N in (N_IN, N_EGITIM):
        for t in range(5):
            S_ = {}
            for K in ('K0', 'K1'):
                p = P[(K, N)][t]; o = yukle(p['yol']); net = ag_net('in', o['ayar'], t, a10.agirliklar(o)[0])
                for G, g_ in (('K0', g0_), ('K1', g1_)):
                    S_[(K, G)] = np.asarray(e8.graf_tahmin(net, g_['V']), np.float32)
                del net
                fk = abs(dg.auc((y0 if K == 'K0' else y1), S_[(K, K)]) - p['test_auc'])
                assert fk <= 1e-5, f"{p['yol'].name}: kayıtlı test AUC'si yeniden üretilmedi (fark {fk:.1e})"
            r = {'N': N, 'tohum': t, 'w': w}
            for K in ('K0', 'K1'):
                r[f'{K}m_K0g_tum'], r[f'{K}m_K1g_tum'] = dg.auc(y0, S_[(K, 'K0')]), dg.auc(y1, S_[(K, 'K1')])
                for G, te_, s_ in (('K0', ort0, S_[(K, 'K0')][O0]), ('K1', ort1, S_[(K, 'K1')][O1])):
                    d_ = sayim(f't5_n{N}_t{t}_{K}m_{G}g', te_, s_); assert abs(nokta(d_) - dg.auc(te_['y'], s_)) < 1e-9, f'N={N} t{t} {K}m {G}g: sayım (önbellek)'; DG[(N, K, G, t)] = (nokta(d_), dagilim(d_)); r[f'{K}m_{G}g_ortak'] = nokta(d_)
                s_ = S_[(K, 'K1')]
                for et, ix in GRUPLAR.items():                        # skor dağılımı (§10.11 madde 5); boş grupta değer uydurulmaz
                    v = np.asarray(s_[ix], np.float64); assert np.isfinite(v).all()
                    r[f'{K}m_K1g_{et}_n'] = int(v.size)
                    r |= {f'{K}m_K1g_{et}_q{q_:02d}': float(np.quantile(v, q_ / 100)) if v.size else np.nan for q_ in YUZDE}
                r[f'{K}m_K1g_ek'] = dg.auc(np.r_[np.ones(len(poz_o)), np.zeros(len(neg_e))], np.r_[s_[poz_o], s_[neg_e]]) if len(neg_e) else np.nan
                if KOSUL_OK:                                          # özdeşlik: A_tüm = w·A_ortak + (1 − w)·A_ek
                    assert abs(w * r[f'{K}m_K1g_ortak'] + (1 - w) * r[f'{K}m_K1g_ek'] - r[f'{K}m_K1g_tum']) < 1e-9, f'N={N} t{t} {K}: AUC ayrışması tutmadı'
            if KOSUL_OK:
                r['alt_sinir_K1m_ortak'] = 1 - (1 - r['K1m_K1g_tum']) / w; r['alt_sinir_K1m_ek'] = 1 - (1 - r['K1m_K1g_tum']) / (1 - w)
            T5.append(r)
    T5T = pd.DataFrame(T5); f5 = lambda v: f'{v:.5f}'
    IDX5 = a10.idx_cek([['t5', 5]], B, IDX_TOHUM)['t5']; L5 = lambda N, K, G: [DG[(N, K, G, t)] for t in range(5)]
    T5K = []
    for N in (N_IN, N_EGITIM):
        for ne, x, y in (('graf bağlamı, K1 modeli (K1 grafı − K0 grafı)', ('K1', 'K1'), ('K1', 'K0')), ('graf bağlamı, K0 modeli (K1 grafı − K0 grafı)', ('K0', 'K1'), ('K0', 'K0')),
                         ('eğitim, K0 grafında (K1 modeli − K0 modeli)', ('K1', 'K0'), ('K0', 'K0')), ('eğitim, K1 grafında (K1 modeli − K0 modeli)', ('K1', 'K1'), ('K0', 'K1'))):
            p, lo, hi = fark(L5(N, *x), L5(N, *y), IDX5); T5K.append({'N': N, 'karsilastirma': ne, 'tahmin': p, 'alt': lo, 'ust': hi})
    T5K = pd.DataFrame(T5K)
    T5N = []                                                              # ek keşif: aynı farkların N = 200 → 1.000 değişimi (eşli)
    for ne, x, y in (('graf bağlamı, K1 modeli', ('K1', 'K1'), ('K1', 'K0')), ('graf bağlamı, K0 modeli', ('K0', 'K1'), ('K0', 'K0')), ('eğitim, K0 grafında', ('K1', 'K0'), ('K0', 'K0')), ('eğitim, K1 grafında', ('K1', 'K1'), ('K0', 'K1'))):
        p, lo, hi = fark(L5(N_IN, *x), L5(N_IN, *y), IDX5, L5(N_EGITIM, *x), L5(N_EGITIM, *y)); T5N.append({'karsilastirma': ne, 'degisim': p, 'alt': lo, 'ust': hi})
    T5N = pd.DataFrame(T5N)
    print('\n=== Ortak kenarlarda ROC-AUC (tohum ortalaması; satır: eğitilen model, sütun: çalıştırıldığı graf)')
    for N in (N_IN, N_EGITIM):
        q = T5T[T5T.N == N].mean(numeric_only=True)
        print(f'N = {N}' + ('' if N == N_IN else ' (ek keşif)')); print(pd.DataFrame({f'{G} grafı': [q[f'{K}m_{G}g_ortak'] for K in ('K0', 'K1')] for G in ('K0', 'K1')}, index=['K0 modeli', 'K1 modeli']).to_string(float_format=f5))
        print(f"  K1 modeli, K1 grafı: tüm kenarlar {q['K1m_K1g_tum']:.5f}; ortak pozitiflere karşı yalnız ek negatifler {q['K1m_K1g_ek']:.5f}" + (f"; ortak kenarlar için cebirsel alt sınır {q['alt_sinir_K1m_ortak']:.5f}" if KOSUL_OK else ''))
    print('\n=== Farklar (ortak kenarlar, %95 düzeltilmemiş)'); print(T5K.to_string(index=False, float_format=lambda v: f'{v:+.5f}'))
    print(f'\n=== Aynı farkların N = {N_EGITIM} → {N_IN} değişimi (ek keşif)'); print(T5N.to_string(index=False, float_format=lambda v: f'{v:+.5f}'))
    print('\n=== K1 grafında skor yüzdelikleri (5 tohumun ortalaması)')
    print(pd.DataFrame([{'N': N, 'model': K, 'grup': et, 'n': int(len(ix)), **{f'q{q_:02d}': T5T[T5T.N == N][f'{K}m_K1g_{et}_q{q_:02d}'].mean() for q_ in YUZDE}} for N in (N_IN, N_EGITIM) for K in ('K0', 'K1') for et, ix in GRUPLAR.items()]).to_string(index=False, float_format=lambda v: f'{v:.4f}'))
    if not KOSUL_OK:
        print('UYARI: K0 ⊂ K1 ya da "ek kenarlar negatif" koşulu tutmadı; alt sınır ve ayrışma kullanılmadı.')
    assert len(T5T) == 10
    tablo_yaz('t5_tohum', T5T); tablo_yaz('t5_farklar', T5K); tablo_yaz('t5_n_degisimi', T5N); bolum_yaz('t5', 'tamam' if KOSUL_OK else 'koşul tutmadı', {'tohum': len(T5T), 'farklar': len(T5K)}, kosullar=KOSUL, tohumlar=T5, farklar=T5K.to_dict('records'), n_degisimi=T5N.to_dict('records'),
              sayilar={'K0': len(y0), 'K1': len(y1), 'ortak': len(O0), 'ek': len(EK), 'ek_pozitif': int(y1[EK].sum()), 'w': w}, paketler={f'{K}_n{N}_t{t}': {'dosya': v['yol'].name, 'sha256': dosya_ozeti(v['yol'])} for (K, N), d_ in P.items() for t, v in d_.items()})'''

C_T3 = r'''if not CALISTIR['T3']:
    bolum_yaz('t3', 'atlandı')
else:
    bolum_yaz('t3', 'çalışıyor')
    va = bolum('K0', 'val'); VA10, VA3 = va['V'][:10], va['V'][:3]; T3, T3A = [], []
    CT_ESKI = (hb.CT, hb.kq.CT)
    for m in ('qen', 'qen_c1', 'qen_c2_esayar', 'qen_c3'):
        for i, r in manifest_kosulari('8a', m, 'K0'):
            t = int(r['tohum']); net = ag_net(m, r['ayar'], t, manifest_agirligi(r)[0]); kn = net.kenar; Kst = int(r['ayar']['K'])
            logit, ham = [], []
            ic = kn.pqc if hasattr(kn, 'pqc') else kn.orta                 # devre ya da klasik orta katmanın doğrudan çıktısı; C3'te ilk koordinat okunur
            hs = [kn.register_forward_hook(lambda mod, inp, out: logit.append(out.detach())), ic.register_forward_hook(lambda mod, inp, out: ham.append(out.detach()[:, 0]))]
            with torch.no_grad():
                for x, ei, ea, _ in VA10:
                    net(x, ei, ea)
            for h in hs:
                h.remove()
            assert len(logit) == len(ham) == len(VA10) * (Kst + 1), f'{i}: kanca sayısı {len(logit)}'
            a_, b_ = kn.a.item(), kn.b.item(); adim = [torch.cat(logit[j::Kst + 1]) for j in range(Kst + 1)]; o_ = torch.cat(ham[Kst::Kst + 1])
            assert float((a_ * o_ + b_ - adim[-1]).abs().max()) < 1e-4, f'{i}: logit = a·o + b tutmadı'
            o_ = o_.cpu().numpy()
            sat = {'model': m, 'tohum': t, 'a': a_, 'b': b_, 'o_q01': np.quantile(o_, .01), 'o_medyan': np.median(o_), 'o_q99': np.quantile(o_, .99), 'o_doymus_0_99': (np.abs(o_) > .99).mean(), 'logit_std': float(adim[-1].std())}
            for j in range(Kst):
                w_ = torch.sigmoid(adim[j]).cpu().numpy(); sat |= {f'w{j + 1}_ort': w_.mean(), f'w{j + 1}_q05': np.quantile(w_, .05), f'w{j + 1}_q95': np.quantile(w_, .95)}
            T3.append(sat)
            if hasattr(kn, 'pqc'):
                # açı duyarlılığı çift duyarlıkta: 1e-6 eşiği tek duyarlıkta yuvarlama gürültüsüyle karışır
                with torch.no_grad():
                    tek = torch.cat([net(x, ei, ea) for x, ei, ea, _ in VA3])
                    try:
                        hb.CT = hb.kq.CT = torch.complex128
                        net.double()
                        for q_ in net.modules():
                            if isinstance(q_, hb.PQC):
                                q_.R = q_.R.to(torch.complex128)
                        V64 = [(x.double(), ei) for x, ei, _, _ in VA3]; ileri = lambda: torch.cat([net(x, ei) for x, ei in V64])
                        taban = ileri(); assert taban.dtype == torch.float64
                        sat['tek_cift_fark'] = float((taban - tek.double()).abs().max())
                        th = kn.pqc.theta; Lk = th.shape[0]
                        for idx in np.ndindex(*th.shape):
                            eski = th[idx].item(); yon = {}
                            for ad, dl in (('eksi', -0.1), ('arti', 0.1)):
                                th[idx] = eski + dl; f_ = (ileri() - taban).abs(); assert torch.isfinite(f_).all()
                                yon |= {ad: float(f_.max()), f'{ad}_ort': float(f_.mean())}
                            th[idx] = eski; en = max(yon['eksi'], yon['arti'])
                            T3A.append({'model': m, 'tohum': t, 'katman': idx[0], 'qubit': idx[1], 'kapi': ('RY', 'RZ')[idx[2]], 'dlogit_maks': en, 'etkisiz': en < 1e-6, **yon,
                                        'yapisal_beklenen': idx[0] == Lk - 1 and (idx[2] == 1 or idx[1] == 0)})
                        assert torch.equal(ileri(), taban), f'{i}: açılar geri konmadı'
                    finally:
                        hb.CT, hb.kq.CT = CT_ESKI
            del net
    T3T, T3AT = pd.DataFrame(T3), pd.DataFrame(T3A)
    print(T3T.to_string(index=False, float_format=lambda v: f'{v:.4g}'))
    oz = T3AT.groupby(['model', 'tohum']).apply(lambda q: pd.Series({'aci': len(q), 'etkisiz': int(q.etkisiz.sum()), 'yapisal_beklenen': int(q.yapisal_beklenen.sum()), 'ikisi_ayni': bool((q.etkisiz == q.yapisal_beklenen).all()),
              'etkisizlerde_en_buyuk': q[q.etkisiz].dlogit_maks.max(), 'etkililerde_en_kucuk': q[~q.etkisiz].dlogit_maks.min()}), include_groups=False).reset_index()
    print('\nAçı duyarlılığı (±0,1 rad, ilk 3 doğrulama olayı, çift duyarlık; etkisiz: iki yönde de |Δ logit| < 1e-6)'); print(oz.to_string(index=False, float_format=lambda v: f'{v:.2e}'))
    fazla = T3AT[T3AT.etkisiz & ~T3AT.yapisal_beklenen]
    if len(fazla):
        print('\nEşik altı ama yapısal beklenmeyen açılar (yapısal sayılmaz):'); print(fazla[['model', 'tohum', 'katman', 'qubit', 'kapi', 'dlogit_maks']].to_string(index=False))
    n_aci = 2 * 5 * int(np.prod((int(KOS[manifest_kosulari('8a', 'qen', 'K0')[0][0]]['ayar']['L']), 6, 2)))
    assert len(T3T) == 20 and len(T3AT) == n_aci, (len(T3T), len(T3AT))
    tablo_yaz('t3_baslar', T3T); tablo_yaz('t3_acilar', T3AT); bolum_yaz('t3', 'tamam', {'bas': len(T3T), 'aci': len(T3AT)}, olaylar_dagilim=val[:10], olaylar_aci=val[:3], ozet=oz.to_dict('records'))'''

C_T4 = r'''if not CALISTIR['T4']:
    bolum_yaz('t4', 'atlandı')
else:
    bolum_yaz('t4', 'çalışıyor')
    N_A6 = int(KOS['a6:in_qed:t0']['N']); AYAR_C1, Q_C1 = ayar_final('in_qed_c1', 'IV-C1'); KAYNAK4 = []
    assert sorted(Q_C1.tohum) == [0, 1, 2, 3, 4]
    for r in Q_C1.sort_values('tohum').itertuples():                    # C1 manifestte yok; dosya adı tekil olmalı (v2/v3 kurtarma koşuları başka adda)
        g_ = sorted(glob.glob(f"{izinli(Path(SONUC_DIZIN['gelistirme']) / 'ckpt')}/in_qed_c1_n{N_A6}_t{int(r.tohum)}_*.pt"))
        assert len(g_) == 1, f'in_qed_c1 t{r.tohum}: checkpoint tekil bulunamadı ({[Path(x).name for x in g_]}). Bu çıktıyı bana gönder.'
        o = yukle(g_[0]); KAYNAK4.append(('in_qed_c1', AYAR_C1, int(r.tohum), a10.agirliklar(o)[0], float(r.val_auc), Path(g_[0]).name, dosya_ozeti(g_[0]), int(o['epoch'])))
    for m in ('in_qed', 'in_qed_c3'):
        for _, r in manifest_kosulari('a6', m, 'K0'):
            sd, o = manifest_agirligi(r); KAYNAK4.append((m, r['ayar'], int(r['tohum']), sd, r['val_auc_kayit'], Path(r['yol']).name, r['sha256'], int(o['epoch'])))
    assert len({(x[0], x[2]) for x in KAYNAK4}) == len(KAYNAK4) == 15
    OLAY16 = KULLANILABILIR[:16]
    MB = [gf.birlestir(gf.tensorlere(egitim_graflari('K0', 16, dogrulama=False)['gs'][j:j + 4], dev=DEV)) for j in range(0, 16, 4)]; EGITIM.clear(); gc.collect()
    va = bolum('K0', 'val'); T4 = []; DOYMA = 3.8002                     # |ön aktivasyon| > 3,8002 ⇔ |tanh| > 0,999
    for m, p, t, sd, v_kayit, dosya, sh, ep_ in KAYNAK4:
        net = ag_net(m, p, t, sd); al = {'on': []}; hs = [net.C.on.register_forward_hook(lambda mod, inp, out: al['on'].append(out.detach()))]
        if m == 'in_qed_c1':                                            # orta = Tanh, Linear (gizli), Tanh, Linear (çıkış), Tanh
            assert isinstance(net.C.orta[1], nn.Linear) and isinstance(net.C.orta[3], nn.Linear)
            al |= {'gizli': [], 'cikis': []}
            hs += [net.C.orta[1].register_forward_hook(lambda mod, inp, out: al['gizli'].append(out.detach())), net.C.orta[3].register_forward_hook(lambda mod, inp, out: al['cikis'].append(out.detach()))]
        s = np.asarray(e8.graf_tahmin(net, va['V']))
        for h in hs:
            h.remove()
        v = dg.auc(va['y'], s); assert np.isfinite(s).all()
        sat = {'model': m, 'tohum': t, 'dosya': dosya, 'sha256': sh[:12], 'son_epoch': ep_, 'val_auc': v, 'val_auc_kayit': v_kayit, 'uygun': abs(v - v_kayit) <= 1e-5, 'skor_benzersiz': len(np.unique(s)), 'skor_ort': s.mean(), 'skor_std': s.std(), 'a': net.C.a.item(), 'b': net.C.b.item()}
        for ad, L_ in al.items():
            z = torch.cat(L_).abs().cpu().numpy(); sat |= {f'{ad}_abs_medyan': np.median(z), f'{ad}_abs_q99': np.quantile(z, .99), f'{ad}_doymus': (z > DOYMA).mean()}
            if ad == 'on' and m == 'in_qed_c3':
                sat |= {'on0_abs_medyan': np.median(z[:, 0]), 'on0_doymus': (z[:, 0] > DOYMA).mean()}      # C3 yalnız 0. bileşeni okur
        net.train(); c_ids = {id(q) for q in net.C.parameters()}; G = {'C': [], 'geri': []}; yok = 0
        for x, ei, ea, y in MB:
            net.zero_grad(set_to_none=True); nn.BCEWithLogitsLoss()(net(x, ei, ea), y).backward()
            for grup, ps in (('C', [q for q in net.parameters() if id(q) in c_ids and q.requires_grad]), ('geri', [q for q in net.parameters() if id(q) not in c_ids and q.requires_grad])):
                g_ = [q.grad.flatten() for q in ps if q.grad is not None]; yok += sum(q.grad is None for q in ps)
                G[grup].append(float(torch.cat(g_).double().norm()) if g_ else float('nan'))
        for grup, ps in (('C', [q for q in net.parameters() if id(q) in c_ids and q.requires_grad]), ('geri', [q for q in net.parameters() if id(q) not in c_ids and q.requires_grad])):
            n_ = sum(q.numel() for q in ps); nr = np.asarray(G[grup], np.float64); assert len(nr) == len(MB) == 4 and np.isfinite(nr).all(), f'{m} t{t}: gradyan'
            sat |= {f'grad_{grup}_ilk4': nr[0], f'grad_{grup}_ilk4_rms': nr[0] / math.sqrt(n_)}      # ön kayıttaki ölçüm: ilk dört eğitim olayı
            sat |= {f'grad_{grup}_batch{j}': v_ for j, v_ in enumerate(nr, 1)} | {f'grad_{grup}_ort': nr.mean(), f'grad_{grup}_rms_batch_ort': nr.mean() / math.sqrt(n_),
                    f'grad_{grup}_rms_birlesik': math.sqrt((nr ** 2).mean() / n_)}                    # ek: dört mini-batch
        T4.append(sat | {'grad_None': yok}); del net
    T4T = pd.DataFrame(T4)
    print(T4T.drop(columns=['dosya', 'sha256']).T.to_string(header=False, float_format=lambda v: f'{v:.3g}'))
    if not T4T.uygun.all():
        print('UYARI: doğrulama AUC\'si kaydıyla uyuşmayan satırlar yorumlanmaz:', T4T[~T4T.uygun][['model', 'tohum']].values.tolist())
    print('Son ağırlığın doygunluğu, çöküşün ne zaman ve neden başladığını kanıtlamaz; dört sabit mini-batch yerel bir teşhistir.')
    tablo_yaz('t4_cokus', T4T); bolum_yaz('t4', 'tamam', {'kosu': len(T4T), 'uygun': int(T4T.uygun.sum())}, satirlar=T4, gradyan_olaylari=OLAY16)'''

C_T2 = r'''def bellek():
    return {'rss_tepe_mb': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 'gpu_tepe_mb': torch.cuda.max_memory_allocated() / 2 ** 20 if DEV == 'cuda' else 0.0}

def oynat(i, tavan, sabir, ref, beklenen=None):
    r = KOS[i]; ad = 't2_' + i.replace(':', '_'); t = int(r['tohum']); N = N_EGITIM if r['kaynak'] == 'a6' else int(r['N'])
    d = egitim_graflari('K0', N)
    if beklenen:                                                         # N = 8.198: 8c tamamlanma kaydındaki liste ve F0 özeti
        assert (d['liste_ozet'], d['f0_ozet']) == beklenen, f'{i}: eğitim listesi ya da F0 özeti kayıttan farklı. Durdu.'
    imza = {'surum': SURUM, 'deney': '10-3c-T2', 'ad': ad, 'kaynak': KAYNAK['egitim'], 'id': i, 'ayar': r['ayar'], 'tohum': t, 'tavan': tavan, 'sabir': sabir, 'olay_batch': 4, 'esik': 1e-5,
            'veri_ozet': d['veri_ozet'], 'liste_ozet': d['liste_ozet'], 'ortam': ORTAM, 'kod': KOD, 'manifest': MAN_SHA}
    kk = hazir_mi(ad, imza)
    if kk is None:
        Y = kayit_yollari(ad)
        if not Y['imza'].exists():
            json_yaz(Y['imza'], imza)
        tr = egitim_tensor(d); d.pop('gs', None); gc.collect()            # büyük N: numpy kopyası bellekte tutulmaz
        print(f'  {i}: tensörler hazır, bellek {bellek()}', flush=True)
        va, p = bolum('K0', 'val'), r['ayar']
        torch.manual_seed(t); net = a10.model_kur(r['model'], p, t).to(DEV)
        S = egit_gecmisli(net, tr, va['V'], va['y'], float(p['lr']), float(p.get('wd', 0.0)), t, tavan, sabir, ckpt=str(Y['ckpt']), kimlik={'ad': ad, 'imza_sha': imza_ozeti(imza)}, yazdir=print)
        s_va = e8.graf_tahmin(net, va['V']); del net
        kk = bitir(ad, imza, S, tavan, sabir, va['y'], {'va': (s_va, S['en_iyi'])}, {'durum': S['durum']}, {'bellek': bellek()})
    va_auc = dg.auc(bolum('K0', 'val')['y'], np.load(izinli(kayit_yollari(ad)['skor']))['va'])
    EGITIM.clear(); gc.collect()
    return {'id': i, 'replika_son_epoch': kk['epoch'], 'replika_en_iyi_epoch': kk['en_iyi_ep'], 'replika_en_iyi_val': kk['en_iyi_val'], 'replika_val_kayitli_skordan': va_auc, **ref, 'son_epoch_farki': kk['epoch'] - ref['kayit_son_epoch'],
            'en_iyi_val_farki': kk['en_iyi_val'] - ref['kayit_en_iyi_val'], 's_epoch': kk['duvar_s'] / kk['epoch'], **kk['bellek']}, kk['gecmis']

bolum_yaz('t2', 'çalışıyor')
T2, GEC, ATL = [], [], []
if CALISTIR['T2_in_qed']:
    k_ = oku_json(S102 / 'tamamlanan' / 'a6_in_qed_t0.json')
    s_, g_ = oynat('a6:in_qed:t0', int(k_['imza']['yeni_tavan']), int(k_['imza']['sabir']), {'kayit_son_epoch': int(k_['epoch_son']), 'kayit_en_iyi_epoch': int(k_['epoch_son']) - int(k_['bekle_son']), 'kayit_en_iyi_val': float(k_['val_en_iyi_uzun']),
                   'kayit_ilk_epoch': int(k_['epoch_40']), 'kayit_ilk_val': float(k_['val_en_iyi_40'])})
    T2.append(s_); GEC += [{'id': s_['id'], **x} for x in g_]
else:
    ATL.append('a6:in_qed:t0')
i8 = [i for i, r in KOS.items() if (r['kaynak'], r['model'], r['K'], int(r['tohum'])) == ('8c', 'qen_c1', 'K0', 3)]
assert len(i8) == 1, f'8c qen_c1 t3 manifestte tekil değil: {i8}'
if CALISTIR['T2_8198']:
    r8 = KOS[i8[0]]; k_ = oku_json(Path(SONUC_8) / 'tamamlanan' / f"qen_c1_F0_n{r8['N']}_t3_ana.json"); b_ = k_['egitim']['bilgi']
    assert k_['kosu'] == r8['kosu'] and abs(float(b_['val_auc_en_iyi']) - r8['val_auc_kayit']) < 1e-9, '8c tamamlanma kaydı manifestteki koşuya ait değil'
    s_, g_ = oynat(i8[0], int(b_['epoch_tavani']), 5, {'kayit_son_epoch': int(b_['epoch']), 'kayit_en_iyi_epoch': int(b_['en_iyi_epoch']), 'kayit_en_iyi_val': float(b_['val_auc_en_iyi'])},
                   (k_['baglam']['egitim_listesi'], k_['baglam']['girdi']['f0_ozet']))
    T2.append(s_); GEC += [{'id': s_['id'], **x} for x in g_]
else:
    ATL.append(i8[0])
if T2:
    T2T, GT = pd.DataFrame(T2), pd.DataFrame(GEC)
    print(T2T.T.to_string(header=False, float_format=lambda v: f'{v:.6g}')); tablo_yaz('t2_ozet', T2T); tablo_yaz('t2_gecmis', GT)
    print('Not: replika eğrisi, kayıp olan tarihsel eğrinin yerine geçmez; en iyi val farkı büyükse replika ayrı bir koşu olarak okunur.')
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(len(T2), 2, figsize=(7.2, 2.4 * len(T2)), squeeze=False)
    for row, s_ in zip(axs, T2):
        g = GT[GT.id == s_['id']]; row[0].plot(g.epoch, g.val, lw=1); row[0].axhline(s_['kayit_en_iyi_val'], ls='--', lw=0.7, color='#6B6B6B'); row[0].set_title(f"{s_['id']}: doğrulama AUC (kesikli: kayıt)", loc='left', fontsize=8)
        row[1].plot(g.epoch, g.gn_ort, lw=1, label='ortalama'); row[1].plot(g.epoch, g.gn_maks, lw=0.8, ls=':', label='en büyük'); row[1].set_yscale('log'); row[1].set_title('Adım başına gradyan normu', loc='left', fontsize=8); row[1].legend(fontsize=7, frameon=False)
        for ax in row:
            ax.tick_params(labelsize=7); ax.set_xlabel('Epoch', fontsize=8)
    fig.tight_layout(); fig.savefig(izinli(TAB / 't2_egriler.png', yaz=True), dpi=200); plt.show()
bolum_yaz('t2', 'tamam' if not ATL else ('atlandı' if not T2 else 'kısmen atlandı'), {'kosu': len(T2)}, atlanan=ATL, ozet=T2)'''

C_SON = r'''BEKLENEN = {'t1': {'ozet': 2, 'model_olay': 2 * N_TEST}, 't2': {'kosu': 2}, 't3': {'bas': 20, 'aci': 2 * 5 * 12 * int(KOS[manifest_kosulari('8a', 'qen', 'K0')[0][0]]['ayar']['L'])}, 't4': {'kosu': 15, 'uygun': 15}, 't5': {'tohum': 10, 'farklar': 8}}
OZ = []
for b, bek in BEKLENEN.items():
    f = TAB / f'{b}.json'; k = oku_json(f) if f.exists() else None
    if k is None: d_ = 'çalışmadı'
    elif k['surum'] != SURUM or k['kaynak'] != KAYNAK: d_ = 'başka sürüme ait'
    elif k['durum'] == 'çalışıyor': d_ = 'YARIM KALDI'
    elif k['durum'] != 'tamam': d_ = k['durum']
    else: d_ = 'tamam' if all(k['satir'].get(a) == v for a, v in bek.items()) else 'satır sayısı eksik'
    OZ.append({'bolum': b, 'durum': d_, 'satir': k['satir'] if k else {}, 'zaman': k['zaman'] if k else None})
json_yaz(TAB / 'ozet.json', temiz({'surum': SURUM, 'kaynak': KAYNAK, 'bolumler': OZ})); print(pd.DataFrame(OZ).to_string(index=False)); print('Tablolar:', TAB)'''


def nb_c():
    c, md, code = yeni()
    md(r'''# TrackML – Aşama 10-3c (r3): teşhisler (kayıtlı ağırlıklar ve iki yeniden oynatma, T4, keşif)

Ön kayıt: karar kaydı §10.11, §10.11a, §10.11b. Bölümler birbirinden bağımsızdır (1, 2 ve T0'dan sonra istediğin sırada); her biri kendi kaydını yazar, son hücre dosyadan toplar. T2, T3 ve T4 test graflarını açmaz.

| Sıra | Ne | Süre (T4) |
|---|---|---|
| T1 | IN+QED t0 ve C3 t0: ilk ve uzun bütçe ağırlıklarından test skorunun yeniden üretilmesi, olay içi AUC | 3 dk |
| T5 | **IN, K0 ile K1:** iki model × iki graf, ortak kenarlarda AUC; ortak pozitiflere karşı ek negatifler, skor dağılımları (N = 1.000; ek keşif N = 200) | 5–10 dk |
| T3 | QEN ailesi kenar başları: a, b, devre çıktısı, mesaj ağırlıkları; ±0,1 rad açı duyarlılığı (çift duyarlık) | 5–10 dk |
| T4 | IN+QED C1 çöküşü: skor çeşitliliği, üç katmanda doygunluk; gradyan ilk dört olayda (ön kayıt) ve dört mini-batch'te (ek) | 3 dk |
| T2 | Geçmişli yeniden oynatma: `in_qed` t0 (tavan 120) ve 8c `qen_c1` t3 (N = 8.198, ≈ 20 dk) | ≈ 30 dk |

**T5'in önemi.** K0 kenarları K1'in alt kümesiyse ve ek kenarlar negatifse, K1 grafındaki AUC = w·(ortak kenar AUC'si) + (1 − w)·(ek negatif AUC'si), w = ortak negatif payı. Kayıtlı sayılarla (w ≈ 0,582, K1 AUC 0,99668) ortak kenar AUC'si en az ≈ 0,9943 olmalı; kolay negatifler tek başına yetmez. T5 koşulları ve değeri doğrudan ölçer.

''' + KURALLAR.replace('@DIZIN@', 'asama10_3c_r3'))
    ortak(md, code, '10-3c-r3', 'asama10_3c_r3', (C_T2,), (C_T0, C_T1, C_T5, C_T3, C_T4))
    md('## T0. Ortak'); code(C_T0)
    md('## T1. IN+QED t0 ve C3 t0: yeniden üretim ve olay içi AUC\nÖlçüt (10-0): skor farkı ≤ 1e-4, AUC farkı ≤ 1e-5. Dört kaynak dosya da zorunlu. "Uzun", 10-2\'nin gerçek durma epoch\'udur (C3 için 42, 120 değil); ağırlık her zaman seçilmiş en iyi epoch\'undur.')
    code(C_T1)
    md('## T5. IN: K0 ve K1 modelleri iki grafta, ortak kenarlar\nSatır içi fark aynı ağırlıkla graf bağlamının, sütun içi fark aynı grafta eğitimin etkisidir. Gürültünün fiziksel faydasını kanıtlamaz.')
    code(C_T5)
    md('## T3. Kenar başları ve açı duyarlılığı (8a, K0; doğrulama olaylarının alt örneklemi)\nTek Z₀ okuması ve bu kapı sırasıyla son katmanın altı RZ\'si ile qubit 0\'ın RY\'si yapısal olarak etkisiz beklenir. Sonuç QNoN\'a genellenmez.')
    code(C_T3)
    md('## T4. IN+QED C1 çöküşü (a6, K0; doğrulama olayları)')
    code(C_T4)
    md('## T2. Geçmişli yeniden oynatma\nYeni tohum kuralının bilinçli istisnası: özgün tohum ve eğitim büyüklüğü. Bir kez koşulur; benzerlik aramak için tekrarlanmaz.')
    code(C_T2)
    md('## Özet'); code(C_SON)
    md('## Sonraki adım\nBütün bölümlerin çıktısını bana gönder.')
    return c


if __name__ == '__main__':
    d = Path(sys.argv[1]) if len(sys.argv) > 1 else BURASI
    d.mkdir(parents=True, exist_ok=True)
    for ad, f in (('trackml_asama10_3a_girdi_ayristirma', nb_a), ('trackml_asama10_3b_sabir', nb_b), ('trackml_asama10_3c_teshis', nb_c)):
        defter(d / f'{ad}.ipynb', f())
    print('üç defter yazıldı:', d)
