"""Aşama 10-3d defteri (r2): QEN ve QNoN aileleri birlikte, açık geometriyle. Ön kayıt: karar kaydı §10.20.
Ortak hücreler ortak10_3.py'den değişmeden alınır. Çalıştır: python make_nb10_3d.py [çıktı dizini]"""
import sys
from pathlib import Path
BURASI = Path(__file__).resolve().parent
sys.path.insert(0, str(BURASI))
import make_nb10_3 as G

D_TASARIM = r'''S103B = Path(f'{KOK}/sonuclar/asama10_3b_r2')              # QEN'in F0 kolu: 10-3b kayıtları, yalnız okunur
QEN_M  = ['qen', 'qen_c1', 'qen_c2_esayar', 'qen_c3']
QNON_M = ['qnon', 'qnon_c1g', 'qnon_c2', 'qnon_c3', 'qnon_c1g_es', 'qnon_c3_es']   # _es: aynı mimari, QNoN'un öğrenme ayarıyla
MODELLER = QEN_M + QNON_M
KURUCU = {'qnon_c1g_es': 'qnon_c1g', 'qnon_c3_es': 'qnon_c3'}                         # ad -> mimari
AILE = {m: 'QEN' if m in QEN_M else 'QNoN' for m in MODELLER}
TOHUMLAR = list(range(200, 210))
TAVAN, SABIR_UZUN, SABIR_KISA = 120, 20, 5
GEOMETRI = ['deta', 'z0', 'phi_slope', 'dzdr']            # 10-3a B kolu; sütunlar adla seçilir
DUSUK = 0.95                                              # betimsel: en iyi doğrulama AUC'si bunun altında kalan tohum 'düşük' sayılır
KOSU_KOLLARI = [('geo', m) for m in QEN_M] + [(g, m) for m in QNON_M for g in ('geo', 'F0')]   # QEN'in F0'ı yeniden eğitilmez
assert set(GEOMETRI) < set(dg.F1['F1-6'])
AYAR_D = {m: ayar_manifest('8a', m, 'K0') for m in QEN_M} | {m: ayar_manifest('a6', KURUCU.get(m, m) if not m.endswith('_es') else 'qnon', 'K0') for m in QNON_M}
assert AYAR_D['qen_c2_esayar'] == AYAR_D['qen'], 'C2e ayarı QEN ayarıyla aynı olmalı (eş ayar)'
assert AYAR_D['qnon_c2'] == AYAR_D['qnon'], 'QNoN donuk devresinin ayarı QNoN ayarıyla aynı olmalı (eş ayar)'
assert len({(int(AYAR_D[m]['K']), int(AYAR_D[m]['L'])) for m in QNON_M}) == 1 and int(AYAR_D['qnon']['L']) == 1, 'QNoN ailesinde K ve L aynı, L = 1 olmalı'

class OnEk(nn.Module):
    """Kenar ağının ilk doğrusal katmanı + kenar özellikleri: W·z + b + W_ek·ea. W_ek sıfırdan başlar: ilk adımda model F0 modeliyle aynı
    çıktıyı verir ve bütün modeller geometriye aynı noktadan başlar. Girişi (z, ea) ikilisidir."""
    def __init__(self, temel, n_ek):
        super().__init__()
        self.temel = temel
        self.ek = nn.Parameter(torch.zeros(temel.out_features, n_ek, device=temel.weight.device))

    def forward(self, zea):
        z, ea = zea
        return self.temel(z) + ea @ self.ek.T

class SegmentGNNGeo(hb.SegmentGNN):
    """hb.SegmentGNN ile aynı akış; kenar ağı hem mesaj ağırlıklarında hem son skorda kenar özelliklerini de görür. Ek, devreli/kontrollü kenar
    ağında ön katmana (kenar.on), klasik kenar ağında ilk doğrusal katmana (kenar.net[0]) girer. Düğüm ağına ek girdi verilmez."""
    def __init__(self, *a, n_ek=4, **k):
        super().__init__(*a, **k)
        if hasattr(self.kenar, 'net'):
            self.kenar.net[0] = OnEk(self.kenar.net[0], n_ek)
        else:
            self.kenar.on = OnEk(self.kenar.on, n_ek)

    def forward(self, x, ei, ea):
        s, d = ei[:, 0], ei[:, 1]
        H = torch.cat([self.giris(x), x], 1)
        for _ in range(self.K):
            w = torch.sigmoid(self.kenar((torch.cat([H[s], H[d]], 1), ea)))[:, None]
            gelen = torch.zeros_like(H).index_add_(0, d, w * H[s])
            giden = torch.zeros_like(H).index_add_(0, s, w * H[d])
            H = torch.cat([self.dugum(torch.cat([gelen, giden, H], 1)), x], 1)
        return self.kenar((torch.cat([H[s], H[d]], 1), ea))

def model_f0(m, t):
    torch.manual_seed(t)
    return a10.model_kur(KURUCU.get(m, m), AYAR_D[m], t).to(DEV)

def geo_anahtar(k):                                        # F0 ağırlık adı -> geometri modelindeki ad
    return k.replace('kenar.on.', 'kenar.on.temel.').replace('kenar.net.0.', 'kenar.net.0.temel.')
def f0_agirlik(sd):                                        # geometri modelinin F0 karşılığı (ek ağırlık atılır)
    return {k.replace('.temel.', '.'): v for k, v in sd.items() if not k.endswith('.ek')}
def ek_agirlik(net):
    return net.kenar.net[0].ek if hasattr(net.kenar, 'net') else net.kenar.on.ek

def model_geo(m, t):
    """Aynı tohumda F0 modelinin ağırlıkları + sıfır geometri ağırlığı."""
    p, (k_, d_) = AYAR_D[m], a10.SEGMENT[a10.taban_ad(KURUCU.get(m, m))]
    net = SegmentGNNGeo(a10.NQ, int(p['K']), k_, d_, a10.NQ, int(p['L']), t, n_ek=len(GEOMETRI)).to(DEV)
    kalan = net.load_state_dict({geo_anahtar(k): v for k, v in model_f0(m, t).state_dict().items()}, strict=False)
    assert len(kalan.missing_keys) == 1 and kalan.missing_keys[0].endswith('.ek') and not kalan.unexpected_keys and not ek_agirlik(net).any(), kalan
    return net

def model_yap(g, m, t):
    return model_geo(m, t) if g == 'geo' else model_f0(m, t)
def ad_(g, m, t):
    return f'{g}_{m}_t{t}'

# ---- veri ve ölçek (ortalama/std yalnız eğitim olaylarından)
VERI_D = egitim_graflari('K0', N_EGITIM)
OLCEK = gf.kenar_olcegi(VERI_D['gs'], GEOMETRI); OLCEK_OZET = dizi_ozeti(*OLCEK)
geo_tensor = lambda gs: gf.tensorlere(gs, kenar_oz=GEOMETRI, kenar_olcek=OLCEK, dev=DEV)
TR_D, VA_D = geo_tensor(VERI_D['gs']), geo_tensor(bolum('K0', 'val')['gs'])
TRVA = {'geo': (TR_D, VA_D), 'F0': (egitim_tensor(VERI_D), bolum('K0', 'val')['V'])}
for V_, gs_, b_ in ((TR_D, VERI_D['gs'], 'tr'), (VA_D, bolum('K0', 'val')['gs'], 'va')):
    E_ = torch.cat([ea for _, _, ea, _ in V_]).cpu().numpy()
    for j, o in enumerate(GEOMETRI):
        oku_ = lambda q: np.abs(np.concatenate([g['kenar_x'][:, hat.KENAR_OZ.index(o)] for g in q])).astype(np.float64)
        ref_ = oku_(VERI_D['gs']); ham_ = (oku_(gs_) - ref_.mean()) / (ref_.std() + 1e-8)
        assert (np.abs(E_[:, j] - ham_) / (1 + np.abs(ham_))).max() < 1e-3, f'{b_} {o}: sütun ham veriyle uyuşmuyor'
print('Geometri sütunları ham veriyle uyuşuyor:', GEOMETRI)

# ---- QEN'in F0 kolu: 10-3b'nin 40 kaydı tam, sağlam ve aynı veri/ayar/bütçeyle mi?
KAYIT_F0 = {}
for m in QEN_M:
    for t in TOHUMLAR:
        a_ = f'K0_{m}_t{t}'; k_ = oku_json(S103B / 'tamamlanan' / f'{a_}.json'); i_ = k_['imza']
        assert (i_['K'], i_['model'], i_['tohum'], i_['n_egitim'], i_['tavan'], i_['sabir_uzun'], i_['sabir_kisa']) == ('K0', m, t, N_EGITIM, TAVAN, SABIR_UZUN, SABIR_KISA), a_
        assert norm(i_['ayar']) == norm(AYAR_D[m]) and i_['veri_ozet'] == VERI_D['veri_ozet'], f'{a_}: ayar ya da veri özeti bu defterinkinden farklı'
        assert k_['agirlik_sha'] == dosya_ozeti(S103B / 'agirlik' / f'{a_}.pt') and k_['skor_sha'] == dosya_ozeti(S103B / 'skorlar' / f'{a_}.npz'), f'{a_}: dosya özeti'
        KAYIT_F0[(m, t)] = k_
AYNI_ORTAM = all(k_['imza']['ortam'] == norm(ORTAM) for k_ in KAYIT_F0.values())
print(f'10-3b QEN F0 kayıtları: {len(KAYIT_F0)}/{len(QEN_M) * len(TOHUMLAR)} sağlam; yazılım/GPU ortamı aynı: {AYNI_ORTAM}')

# ---- başlangıç: ilk çıktı F0 modeliyle birebir aynı, geometri ağırlığı gradyan alıyor, donuk açılar donuk
BASLANGIC, ETKIN = {}, {}
for m in MODELLER:
    for t in TOHUMLAR:
        f_, n_ = model_f0(m, t), model_geo(m, t); x, ei, ea, y = TR_D[0]
        assert AILE[m] != 'QEN' or durum_ozeti(f_.state_dict()) == KAYIT_F0[(m, t)]['baslangic'], f'{m} t{t}: F0 başlangıcı 10-3b kaydından farklı'
        lf, ln = f_(x, ei), n_(x, ei, ea)
        assert torch.equal(lf, ln), f'{m} t{t}: ilk çıktı F0 modeliyle aynı değil'
        nn.BCEWithLogitsLoss()(ln, y).backward(); g_ = ek_agirlik(n_).grad
        assert float(g_.abs().sum()) > 0, f'{m} t{t}: geometri ağırlığı gradyan almıyor'
        ETKIN.setdefault(m, set()).add(int((g_.abs().sum(1) > 0).sum()) * len(GEOMETRI))
        if m in ('qen_c2_esayar', 'qnon_c2'):
            assert not any(q.theta.requires_grad for net_ in (f_, n_) for q in net_.modules() if isinstance(q, hb.PQC)), f'{m}: devre açıları donuk değil'
        BASLANGIC[ad_('geo', m, t)] = durum_ozeti(n_.state_dict()); BASLANGIC[ad_('F0', m, t)] = durum_ozeti(f_.state_dict())
# QNoN ailesinde gövde, kenar ağı ve düğüm ön katmanı bütün kontrollerde aynı başlar; donuk devre QNoN'un açılarıyla başlar
for t in TOHUMLAR:
    R_ = {m: model_f0(m, t).state_dict() for m in QNON_M}
    for m in QNON_M[1:]:
        assert all(torch.equal(v, R_[m][k]) for k, v in R_['qnon'].items() if k.startswith(('giris.', 'kenar.', 'dugum.on.'))), f'{m} t{t}: ortak ağırlıklar QNoN ile aynı başlamıyor'
    assert torch.equal(R_['qnon']['dugum.pqc.theta'], R_['qnon_c2']['dugum.pqc.theta']), f't{t}: donuk devrenin açıları farklı'
TASARIM = pd.DataFrame([{'aile': AILE[m], 'model': m, 'ayar': AYAR_D[m], 'n_param_F0': model_f0(m, 0).n_param(), 'geo_ek': 4 * a10.NQ, 'geo_ek_etkin': max(ETKIN[m])} for m in MODELLER])
print(TASARIM.to_string(index=False))
json_yaz(S103 / 'kontrol' / 'tasarim.json', temiz({'surum': SURUM, 'tasarim': TASARIM.to_dict('records'), 'geometri': GEOMETRI, 'olcek_ozet': OLCEK_OZET, 'tohumlar': TOHUMLAR,
         'tavan': TAVAN, 'sabir_uzun': SABIR_UZUN, 'sabir_kisa': SABIR_KISA, 'dusuk': DUSUK, 'baslangic': BASLANGIC, 'qen_f0_kaynak': 'asama10_3b_r2', 'ayni_ortam': AYNI_ORTAM}))
print(f'Tasarım ve başlangıç kontrolleri geçti: {len(KOSU_KOLLARI)} kol × {len(TOHUMLAR)} tohum = {len(KOSU_KOLLARI) * len(TOHUMLAR)} koşu.')'''

D_KOS = r'''DOGRU = {}
def imza_d(g, m, t):
    return {'surum': SURUM, 'deney': '10-3d', 'ad': ad_(g, m, t), 'kaynak': KAYNAK['egitim'], 'manifest': MAN_SHA, 'K': 'K0', 'aile': AILE[m], 'girdi': g, 'model': m,
            'kurucu': KURUCU.get(m, m), 'tohum': t, 'ayar': AYAR_D[m], 'geometri': GEOMETRI if g == 'geo' else [], 'olcek_ozet': OLCEK_OZET if g == 'geo' else None,
            'baslangic': BASLANGIC[ad_(g, m, t)], 'n_egitim': N_EGITIM, 'veri_ozet': VERI_D['veri_ozet'], 'liste_ozet': VERI_D['liste_ozet'],
            'olay_batch': 4, 'esik': 1e-5, 'sira': 'tohum*1000+ep', 'tavan': TAVAN, 'sabir_uzun': SABIR_UZUN, 'sabir_kisa': SABIR_KISA, 'ortam': ORTAM, 'kod': KOD}

def kos_d(g, m, t):
    ad = ad_(g, m, t); imza = imza_d(g, m, t); kk = hazir_mi(ad, imza)
    if kk is not None:
        DOGRU[ad] = kk; return kk, False
    Y = kayit_yollari(ad)
    if not Y['imza'].exists():
        json_yaz(Y['imza'], imza)
    (tr, va), y_va, p = TRVA[g], bolum('K0', 'val')['y'], AYAR_D[m]
    net = model_yap(g, m, t); assert durum_ozeti(net.state_dict()) == imza['baslangic'], f'{ad}: başlangıç ağırlığı'
    S = egit_gecmisli(net, tr, va, y_va, float(p['lr']), float(p.get('wd', 0.0)), t, TAVAN, SABIR_UZUN, ckpt=str(Y['ckpt']),
                      kimlik={'ad': ad, 'imza_sha': imza_ozeti(imza)}, sabir_kisa=SABIR_KISA)
    s_u = e8.graf_tahmin(net, va); net.load_state_dict(S['kisa']['durum']); s_k = e8.graf_tahmin(net, va); del net
    kisa = {k: v for k, v in S['kisa'].items() if k != 'durum'}; ayni = durum_ozeti(S['durum']) == durum_ozeti(S['kisa']['durum'])
    assert kisa['epoch'] <= S['epoch'] and kisa['en_iyi_ep'] <= kisa['epoch'] and kisa['en_iyi'] <= S['en_iyi'] + 1e-12, f'{ad}: iki kol tutarsız'
    kk = bitir(ad, imza, S, TAVAN, SABIR_UZUN, y_va, {'va_u': (s_u, S['en_iyi']), 'va_k': (s_k, kisa['en_iyi'])},
               {'uzun': S['durum'], 'kisa': S['kisa']['durum']}, {'kisa': kisa, 'ayni_agirlik': ayni})
    DOGRU[ad] = kk
    return kk, True
print('Koşu fonksiyonu hazır.')'''

D_ESDEGER = r'''t_ = TOHUMLAR[0]; y_va = bolum('K0', 'val')['y']
sifirla = lambda V: [(x, ei, torch.zeros_like(ea), y) for x, ei, ea, y in V]
def tam_kos(net, tr, va, p):
    S = egit_gecmisli(net, tr, va, y_va, float(p['lr']), float(p.get('wd', 0.0)), t_, TAVAN, SABIR_UZUN)
    return [g['val'] for g in S['gecmis']], f0_agirlik(S['durum'])
ES = {}
for m_ in ('qen_c3', 'qnon_c1g', 'qnon'):                  # kenar.on yolu; kenar.net[0] yolu (klasik ve devreli düğüm ağı)
    qen_ = AILE[m_] == 'QEN'
    kf = KAYIT_F0[(m_, t_)] if qen_ else kos_d('F0', m_, t_)[0]          # QNoN'un F0 koşusu burada eğitilir ve asıl kayıt olarak saklanır
    yol = S103 / 'kontrol' / f'esdegerlik_{m_}.json'; imza_k = norm([SURUM, KAYNAK['egitim'], kf['agirlik_sha'], MAN_SHA, ORTAM])
    if yol.exists() and oku_json(yol)['imza'] == imza_k:
        ES[m_] = oku_json(yol)['sonuc']
    else:
        v_geo, sd_geo = tam_kos(model_geo(m_, t_), sifirla(TR_D), sifirla(VA_D), AYAR_D[m_])
        if qen_ and not AYNI_ORTAM:                        # ortam değişmiş: QEN'in F0 karşılığı burada eğitilir
            (v_f0, sd_f0), kay = tam_kos(model_f0(m_, t_), *TRVA['F0'], AYAR_D[m_]), 'bu ortamda yeni F0 eğitimi'
        else:
            f_ = (S103B / 'agirlik' / f'K0_{m_}_t{t_}.pt') if qen_ else kayit_yollari(ad_('F0', m_, t_))['agirlik']
            v_f0, sd_f0, kay = [g['val'] for g in kf['gecmis']], torch.load(izinli(f_), map_location='cpu', weights_only=False)['uzun'], '10-3b kaydı' if qen_ else 'bu defterin F0 koşusu'
        ES[m_] = {'karsilastirilan': kay, 'epoch': [len(v_geo), len(v_f0)], 'val_egrisi_birebir': v_geo == v_f0, 'agirlik_birebir': durum_ozeti(sd_geo) == durum_ozeti(sd_f0)}
        ES[m_]['birebir'] = ES[m_]['val_egrisi_birebir'] and ES[m_]['agirlik_birebir']
        json_yaz(yol, {'imza': imza_k, 'sonuc': ES[m_]})
    print(f"{m_:9s} geometri sıfırken = F0 modeli: birebir = {ES[m_]['birebir']} ({ES[m_]['karsilastirilan']}; epoch {ES[m_]['epoch']})", flush=True)
assert all(e['birebir'] for e in ES.values()), 'Geometri sütunları sıfırken eğitim F0 eğitimiyle aynı değil. Durdu; bu çıktıyı bana gönder.'
if not AYNI_ORTAM:
    print("NOT: ortam 10-3b'den farklı. QEN'de geometri − F0 farkları ortam farkını da içerir; geometri içindeki model farkları ve bütün QNoN sonuçları etkilenmez.")'''

D_EGITIM = r'''SIRA = [(g, m, t) for t in TOHUMLAR for g, m in KOSU_KOLLARI]      # her tohumda iki aile birlikte ilerler
t_bas = time.time()
for g, m, t in SIRA:
    if SADECE_PILOT and t != TOHUMLAR[0] and not kayit_yollari(ad_(g, m, t))['kayit'].exists():
        continue
    kk, yeni_ = kos_d(g, m, t)
    if yeni_:
        print(f"  {kk['ad']:24s} bitti: epoch {kk['epoch']:3d} ({kk['durma']}); sabır {SABIR_KISA} kolu epoch {kk['kisa']['epoch']:3d} | {kk['duvar_s'] / kk['epoch']:.1f} s/epoch | "
              f"toplam {(time.time() - t_bas) / 3600:.2f} sa", flush=True)
sure_tablosu({ad_(g, m, t): (f'{g}_{m}', ad_(g, m, t) in DOGRU) for g, m, t in SIRA}, {f'{g}_{m}': DOGRU[ad_(g, m, TOHUMLAR[0])] for g, m in KOSU_KOLLARI}, TAVAN)
print(f'Kayıtlı: {len(DOGRU)}/{len(SIRA)}.' + (' Kalan koşular için SADECE_PILOT = False yapıp defteri baştan çalıştır.' if SADECE_PILOT and len(DOGRU) < len(SIRA) else ''))'''

D_ANALIZ = r'''BIRINCIL = {'QEN': [('qen', 'qen_c1'), ('qen', 'qen_c2_esayar'), ('qen', 'qen_c3')], 'QNoN': [('qnon', 'qnon_c1g'), ('qnon', 'qnon_c2'), ('qnon', 'qnon_c3')]}
CIFT = [(a, x, y, True) for a, L_ in BIRINCIL.items() for x, y in L_] + [('QNoN', 'qnon', 'qnon_c1g_es', False), ('QNoN', 'qnon', 'qnon_c3_es', False)]
KOLLAR, OLCUT = ('uzun', 'kisa'), ('saflik', 'auc', 'verim')
DUZEY_3 = 1 - 0.05 / 3                                    # her ailede üç birincil karşılaştırma (sabır 20, geometri, saflık); aileler ayrı
KILITLI = {'qnon − qnon_c1g': -0.0062, 'qnon − qnon_c3': -0.0060}      # 10-1 kilitli AUC farkları (H1), yalnız karşılaştırma için
def fark_d(A, Bl, A0=None, B0=None):
    """fark() ile aynı tahmin; %95'e ek olarak DUZEY_3 aralığı."""
    ort = lambda L_: (float(np.mean([p for p, _ in L_])), a8.ortalama(np.stack([d for _, d in L_]), IDX))
    pA, dA = ort(A); pB, dB = ort(Bl); p, D = pA - pB, dA - dB
    if A0 is not None:
        p0A, d0A = ort(A0); p0B, d0B = ort(B0); p, D = p - (p0A - p0B), D - (d0A - d0B)
    return (p, *a8.aralik(D, DUZEY), *a8.aralik(D, DUZEY_3))

if len(DOGRU) < len(SIRA):
    print(f'Karşılaştırma için bütün koşular bitmeli ({len(DOGRU)}/{len(SIRA)}). Pilotta bu beklenen durumdur.')
else:
    print('Veri özeti (eğitim + doğrulama + test, eski usul) 10-2 ile:', tarihsel_veri('K0', N_EGITIM))
    te, y_va = bolum('K0', 'test'), bolum('K0', 'val')['y']; n_ol = len(te['olaylar'])
    IDX = a10.idx_cek([['t103b', len(TOHUMLAR)]], B, IDX_TOHUM)['t103b']      # 10-3b ile aynı tohum çekilişleri
    TE = {'geo': geo_tensor(te['gs']), 'F0': te['V']}; ESKI = pd.read_csv(izinli(S103B / 'tablolar' / 'tohumlar.csv')).set_index('ad')
    DAG, SAT = {}, []
    def ekle(g, m, t, kol, s_te, s_va, bilgi):
        M_ = metrikler(te['y'], s_te, y_va, s_va); dd = sayim(f'{g}_{m}_t{t}_{kol}', te, s_te)
        tp, poz, sec = a8.esikte_sayim(te['y'], s_te, te['o'], M_['esik_99'], n_ol)
        assert abs(tp.sum() / sec.sum() - M_['test_saflik_99']) < 1e-12 and abs(tp.sum() / poz.sum() - M_['test_verim_99']) < 1e-12, (g, m, t, kol)
        w = W_BOOT @ np.stack([tp, poz, sec], 1)
        DAG[(g, m, t, kol, 'auc')] = (nokta(dd), dagilim(dd))
        DAG[(g, m, t, kol, 'saflik')] = (M_['test_saflik_99'], w[:, 0] / w[:, 2]); DAG[(g, m, t, kol, 'verim')] = (M_['test_verim_99'], w[:, 0] / w[:, 1])
        SAT.append({'aile': AILE[m], 'girdi': g, 'model': m, 'tohum': t, 'kol': kol, **M_, 'yanlis_poz_olay': float((sec - tp).sum() / n_ol), 'yanlis_neg_olay': float((poz - tp).sum() / n_ol), **bilgi})
    bilgi_ = lambda k, kol: ({'epoch': k['epoch'], 'en_iyi_ep': k['en_iyi_ep'], 'en_iyi_val': k['en_iyi_val'], 'neden': k['durma']} if kol == 'uzun' else
                             {'epoch': k['kisa']['epoch'], 'en_iyi_ep': k['kisa']['en_iyi_ep'], 'en_iyi_val': k['kisa']['en_iyi'], 'neden': k['kisa']['neden']})
    for g, m in KOSU_KOLLARI:
        for t in TOHUMLAR:
            ad = ad_(g, m, t); kk = DOGRU[ad]; Y = kayit_yollari(ad); W_ = torch.load(izinli(Y['agirlik']), map_location='cpu', weights_only=False); f = np.load(izinli(Y['skor']))
            for kol, va_ad in (('uzun', 'va_u'), ('kisa', 'va_k')):
                ekle(g, m, t, kol, test_skoru(ad, kk, kol, te, TE[g], lambda: model_yap(g, m, t), W_[kol]), f[va_ad], bilgi_(kk, kol))
    for m in QEN_M:                                       # QEN'in F0'ı: 10-3b'nin kayıtlı skorları
        for t in TOHUMLAR:
            kf = KAYIT_F0[(m, t)]; af = f'K0_{m}_t{t}'; ff = np.load(izinli(S103B / 'skorlar' / f'{af}.npz'))
            for kol, va_ad in (('uzun', 'va_u'), ('kisa', 'va_k')):
                with np.load(izinli(S103B / 'skorlar_test' / f'{af}_{kol}.npz')) as q:
                    im = json.loads(str(q['imza'])); s0 = q['te']
                assert im[2:4] == [kf['agirlik_sha'], kol] and im[4] == ozet_birlestir(te['ozet']), f'{af} {kol}: 10-3b test skorunun imzası'
                ekle('F0', m, t, kol, s0, ff[va_ad], bilgi_(kf, kol))
                assert all(abs(SAT[-1][x] - ESKI.loc[af, f'{kol}_{x}']) < 1e-9 for x in ('test_auc', 'test_saflik_99', 'esik_99', 'test_verim_99')), f'{af} {kol}: 10-3b tablosu yeniden üretilemedi'
    TT = pd.DataFrame(SAT); L = lambda g, m, kol, o: [DAG[(g, m, t, kol, o)] for t in TOHUMLAR]
    tohum_d = lambda g, a_, b_, kol, o: np.array([DAG[(g, a_, t, kol, o)][0] - DAG[(g, b_, t, kol, o)][0] for t in TOHUMLAR])
    MT = TT.groupby(['aile', 'girdi', 'model', 'kol'], sort=False).agg(auc_ort=('test_auc', 'mean'), auc_medyan=('test_auc', 'median'), auc_min=('test_auc', 'min'), saflik_ort=('test_saflik_99', 'mean'),
             saflik_medyan=('test_saflik_99', 'median'), saflik_min=('test_saflik_99', 'min'), verim_ort=('test_verim_99', 'mean'), yp_olay=('yanlis_poz_olay', 'mean'), yn_olay=('yanlis_neg_olay', 'mean'),
             en_iyi_ep_medyan=('en_iyi_ep', 'median'), tavanda=('neden', lambda x: int(x.str.contains('tavan').sum())), dusuk=('en_iyi_val', lambda x: int((x < DUSUK).sum()))).reset_index()
    KA = []
    for kol in KOLLAR:
        for o in OLCUT:
            for ai, a_, b_, asil in CIFT:
                p, lo, hi, l3, h3 = fark_d(L('geo', a_, kol, o), L('geo', b_, kol, o)); q = tohum_d('geo', a_, b_, kol, o); bs = (q.sum() - q) / (len(q) - 1)
                p0, lo0, hi0, *_ = fark_d(L('F0', a_, kol, o), L('F0', b_, kol, o))
                pd_, ld, hd, *_ = fark_d(L('geo', a_, kol, o), L('geo', b_, kol, o), L('F0', a_, kol, o), L('F0', b_, kol, o))
                KA.append({'aile': ai, 'kol': kol, 'olcut': o, 'cift': f'{a_} − {b_}', 'birincil': asil and kol == 'uzun' and o == 'saflik', 'geo': p, 'alt': lo, 'ust': hi, 'alt_bonf': l3, 'ust_bonf': h3,
                           'tohum_poz': int((q > 0).sum()), 'tohum_medyan': float(np.median(q)), 'bir_tohum_disarida_min': bs.min(), 'bir_tohum_disarida_maks': bs.max(),
                           'F0': p0, 'F0_alt': lo0, 'F0_ust': hi0, 'degisim': pd_, 'degisim_alt': ld, 'degisim_ust': hd})
    KAT = pd.DataFrame(KA)
    def karar(r):
        """§10.20 kuralı: Bonferroni aralığı sıfırı dışlar ve bir tohum dışarıda bırakılınca işaret değişmezse desteklenir; gerçekleşen verim ters yöndeyse uyarı."""
        if not (r.alt_bonf > 0 or r.ust_bonf < 0):
            return 'ayırt edilemedi'
        if r.bir_tohum_disarida_min * r.bir_tohum_disarida_maks <= 0:
            return 'tek tohuma bağlı'
        v = KAT[(KAT.kol == r.kol) & (KAT.olcut == 'verim') & (KAT.cift == r.cift)].iloc[0]
        return 'çalışma noktası kayması olabilir' if (v.alt > 0 or v.ust < 0) and v.geo * r.geo < 0 else 'fark desteklendi (keşif)'
    KAT['karar'] = [karar(r) if r.birincil else '' for r in KAT.itertuples()]
    GF = []
    for kol in KOLLAR:
        for m in MODELLER:
            for o in ('auc', 'saflik'):
                p, lo, hi, *_ = fark_d(L('geo', m, kol, o), L('F0', m, kol, o)); GF.append({'aile': AILE[m], 'kol': kol, 'model': m, 'olcut': o, 'geo_eksi_F0': p, 'alt': lo, 'ust': hi})
    GFT = pd.DataFrame(GF)
    H1 = []                                               # kilitli kümede doğrulanan iki QNoN satırı, aynı ayarlar ve girdiyle, yeni tohumlarla
    for a_, b_ in (('qnon', 'qnon_c1g'), ('qnon', 'qnon_c3')):
        for kol in ('kisa', 'uzun'):
            p, lo, hi, *_ = fark_d(L('F0', a_, kol, 'auc'), L('F0', b_, kol, 'auc')); q = tohum_d('F0', a_, b_, kol, 'auc'); e_ = TT[(TT.girdi == 'F0') & TT.model.isin([a_, b_]) & (TT.kol == kol)].epoch
            H1.append({'cift': f'{a_} − {b_}', 'sabir': SABIR_KISA if kol == 'kisa' else SABIR_UZUN, 'kilitli_10_1': KILITLI[f'{a_} − {b_}'], 'yeni_tohum': p, 'alt': lo, 'ust': hi, 'tohum_poz': int((q > 0).sum()), 'epoch_40_ustu': int((e_ > 40).sum())})
    H1 = pd.DataFrame(H1)
    OG = []
    for g, m in KOSU_KOLLARI:
        gs_ = [DOGRU[ad_(g, m, t)]['gecmis'] for t in TOHUMLAR]
        for e in [x for x in (1, 2, 5, 10, 20, 40, 60, 80, 100, 120) if x <= TAVAN]:
            OG.append({'girdi': g, 'model': m, 'epoch': e, 'surende': sum(len(x) >= e for x in gs_), 'en_iyi_val_medyan': np.median([max(v['val'] for v in x[:e]) for x in gs_]),
                       'egitim_s_medyan': np.median([sum(v['s'] for v in x[:e]) for x in gs_])})
    OG = pd.DataFrame(OG); GE = pd.DataFrame([{'ad': a_, **x} for a_, kk in DOGRU.items() for x in kk['gecmis']])
    n_m = len(MODELLER)
    assert (len(TT), len(MT), len(KAT), len(GFT), int(KAT.birincil.sum())) == (4 * n_m * len(TOHUMLAR), 4 * n_m, 6 * len(CIFT), 4 * n_m, 6)
    for a_, tab in (('tohumlar', TT), ('modeller', MT), ('ciftler', KAT), ('geometri_etkisi', GFT), ('h1_yeni_tohum', H1), ('ogrenme', OG), ('gecmis', GE)):
        with atomik_yol(S103 / 'tablolar' / f'{a_}.csv') as tmp:
            tab.to_csv(tmp, index=False)
    json_yaz(S103 / 'tablolar' / 'ozet.json', temiz({'surum': SURUM, 'kaynak': KAYNAK, 'esdegerlik': ES, 'ayni_ortam': AYNI_ORTAM, 'modeller': MT.to_dict('records'), 'ciftler': KAT.to_dict('records'), 'geometri_etkisi': GF,
             'h1_yeni_tohum': H1.to_dict('records'), 'B': B, 'tohumlar': TOHUMLAR, 'duzey_bonferroni': DUZEY_3, 'zaman': time.strftime('%Y-%m-%d %H:%M:%S')}))
    f5, fa = (lambda v: f'{v:.5f}'), (lambda v: f'{v:+.5f}')
    for ai in ('QEN', 'QNoN'):
        print(f'\n################ {ai} ailesi')
        print(f'=== Modeller, sabır {SABIR_UZUN} (eski test; düşük: en iyi doğrulama AUC < {DUSUK}; yp/yn: olay başına yanlış pozitif/negatif kenar)')
        print(MT[(MT.aile == ai) & (MT.kol == 'uzun')].drop(columns=['aile', 'kol']).to_string(index=False, float_format=f5))
        print('\n=== BİRİNCİL: geometriyle model farkı, saflık@99, sabır 20 (%95 ve aile içinde üç karşılaştırma için Bonferroni)')
        print(KAT[KAT.birincil & (KAT.aile == ai)][['cift', 'geo', 'alt', 'ust', 'alt_bonf', 'ust_bonf', 'tohum_poz', 'tohum_medyan', 'bir_tohum_disarida_min', 'bir_tohum_disarida_maks', 'karar']].to_string(index=False, float_format=fa))
        print('\n=== İkincil: bütün ölçütler ve kollar; değişim = geometrideki fark − F0\'daki fark (%95, düzeltilmemiş)')
        print(KAT[KAT.aile == ai][['kol', 'olcut', 'cift', 'geo', 'alt', 'ust', 'tohum_poz', 'F0', 'F0_alt', 'F0_ust', 'degisim', 'degisim_alt', 'degisim_ust']].to_string(index=False, float_format=fa))
        print('\n=== Geometrinin her modele etkisi (geometri − F0, sabır 20)'); print(GFT[(GFT.aile == ai) & (GFT.kol == 'uzun')].drop(columns=['aile', 'kol']).to_string(index=False, float_format=fa))
    print('\n=== H1\'in iki QNoN satırı yeni tohumlarla (F0, özgün ayarlar, eski test AUC; kilitli değer 10-1\'den). Özgün tavan 40\'tı; epoch_40_ustu: 40\'ı aşan koşu sayısı (20 koşuda)')
    print(H1.to_string(index=False, float_format=fa))
    print('\n=== Geometriyle öğrenme hızı (doğrulama AUC, tohum medyanı)'); print(OG[(OG.girdi == 'geo') & OG.epoch.isin([5, 20, 60, 120])].drop(columns='girdi').to_string(index=False, float_format=f5))
    import matplotlib.pyplot as plt
    AD_ = {'qen': 'QEN', 'qen_c1': 'C1', 'qen_c2_esayar': 'C2e', 'qen_c3': 'C3', 'qnon': 'QNoN', 'qnon_c1g': 'C1g', 'qnon_c2': 'C2e', 'qnon_c3': 'C3'}
    fig, axs = plt.subplots(2, 3, figsize=(7.2, 5.2))
    for ax, (ai, ciftler) in zip(axs, BIRINCIL.items()):
        ms = [ciftler[0][0]] + [b_ for _, b_ in ciftler]
        for i, (g, r_, mk) in enumerate((('F0', '#8a8a8a', 's'), ('geo', '#2a6fb0', 'o'))):
            for j, m in enumerate(ms):
                q = TT[(TT.girdi == g) & (TT.model == m) & (TT.kol == 'uzun')]; x_ = j + (i - 0.5) * 0.36 + np.linspace(-0.1, 0.1, len(q))
                for a_, v in ((ax[0], 1 - q.test_auc), (ax[1], q.test_saflik_99)):
                    a_.scatter(x_, v, s=9, color=r_, marker=mk, label={'F0': 'yalnız F0', 'geo': 'F0 + geometri'}[g] if j == 0 else None)
                    a_.plot([x_.min() - 0.03, x_.max() + 0.03], [v.median()] * 2, color='black', lw=1.1)
        ax[0].set_yscale('log'); ax[0].tick_params(axis='y', which='both', labelsize=7); ax[0].set_ylabel('1 − test AUC (küçük iyi)', fontsize=8); ax[1].set_ylabel('Saflık, %99 verim eşiği', fontsize=8)
        for j, (a_, b_) in enumerate(ciftler):
            q = tohum_d('geo', a_, b_, 'uzun', 'saflik'); ax[2].scatter(j + np.linspace(-0.13, 0.13, len(q)), q, s=9, color='#2a6fb0'); r = KAT[KAT.birincil & (KAT.cift == f'{a_} − {b_}')].iloc[0]
            ax[2].errorbar([j + 0.28], [r.geo], yerr=[[r.geo - r.alt_bonf], [r.ust_bonf - r.geo]], fmt='D', ms=4, color='black', lw=1)
        ax[2].axhline(0, color='#6B6B6B', lw=0.7); ax[2].set_ylabel('Saflık farkı (geometriyle)', fontsize=8)
        for a_, e_, b_ in ((ax[0], [AD_[m] for m in ms], f'{ai}: hata'), (ax[1], [AD_[m] for m in ms], f'{ai}: saflık'), (ax[2], [f'{AD_[ms[0]]} −\n{AD_[b]}' for b in ms[1:]], f'{ai}: eşli fark')):
            a_.set_xticks(range(len(e_))); a_.set_xticklabels(e_); a_.tick_params(labelsize=7); a_.set_title(b_, loc='left', fontsize=9); a_.spines[['top', 'right']].set_visible(False); a_.margins(0.08)
    fig.legend(*axs[0, 0].get_legend_handles_labels(), loc='lower center', ncol=2, fontsize=7, frameon=False); fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(izinli(S103 / 'tablolar' / 'geometri.png', yaz=True), dpi=200); plt.show()
    print('Sabır 20, tohum 200–209; çizgi: medyan; elmas: tohum ortalaması ve Bonferroni (%98,33) olay × tohum bootstrap aralığı. Tablolar:', S103 / 'tablolar')'''

D_KAPALI = r'''class Carpim(nn.Module):
    """L = 1 devresinin ideal çıktısı: c_i = cos(x_i + θ_i); z_0 = c_1…c_(n−1), z_i = c_0…c_i. RZ açıları kullanılmaz."""
    def __init__(self, pqc):
        super().__init__(); assert pqc.L == 1 and pqc.n_out == pqc.n
        self.aci = pqc.theta.detach()[0, :, 0]
    def forward(self, A):
        c = torch.cos(A[:, :, 0] + self.aci)
        return torch.cat([c[:, 1:].prod(1, keepdim=True), torch.cumprod(c, 1)[:, 1:]], 1)

if len(DOGRU) < len(SIRA):
    print(f'Bütün koşular bitince çalışır ({len(DOGRU)}/{len(SIRA)}).')
else:
    KF, CT_ESKI, y_va = [], (hb.CT, hb.kq.CT), bolum('K0', 'val')['y']
    for g in ('geo', 'F0'):
        for m in ('qnon', 'qnon_c2'):
            for t in TOHUMLAR:
                net = model_yap(g, m, t); net.load_state_dict(torch.load(izinli(kayit_yollari(ad_(g, m, t))['agirlik']), map_location='cpu', weights_only=False)['uzun']); net.eval()
                try:                                       # çift duyarlık: formül farkı yuvarlama gürültüsüyle karışmasın
                    hb.CT = hb.kq.CT = torch.complex128; net.double(); q = net.dugum.pqc; q.R = q.R.to(torch.complex128)
                    V64 = [(x.double(), ei, ea.double() if ea is not None else None) for x, ei, ea, _ in TRVA[g][1]]
                    with torch.no_grad():
                        ileri = lambda: torch.cat([net(*v) for v in V64])
                        devre = ileri(); eski = q.theta[0, :, 1].clone(); q.theta[0, :, 1] = 0.0; rz0 = ileri(); q.theta[0, :, 1] = eski; net.dugum.pqc = Carpim(q); formul = ileri()
                finally:
                    hb.CT, hb.kq.CT = CT_ESKI
                KF.append({'girdi': g, 'model': m, 'tohum': t, 'logit_farki': float((devre - formul).abs().max()), 'rz_sifir_farki': float((devre - rz0).abs().max()), 'logit_std': float(devre.std()),
                           'val_auc_devre': dg.auc(y_va, devre.cpu().numpy()), 'val_auc_formul': dg.auc(y_va, formul.cpu().numpy())}); del net
    KF = pd.DataFrame(KF); KF['auc_farki'] = (KF.val_auc_devre - KF.val_auc_formul).abs()
    with atomik_yol(S103 / 'tablolar' / 'kapali_form.csv') as tmp:
        KF.to_csv(tmp, index=False)
    print('Eğitilmiş QNoN ağırlıklarında devre yerine klasik çarpım formülü (doğrulama kenarlarının tamamı, çift duyarlık):')
    print(KF.groupby(['girdi', 'model'], sort=False).agg(kosu=('tohum', 'size'), logit_farki_maks=('logit_farki', 'max'), rz_sifir_farki_maks=('rz_sifir_farki', 'max'), logit_std_min=('logit_std', 'min'), auc_farki_maks=('auc_farki', 'max')).to_string(float_format=lambda v: f'{v:.2e}'))
    tut = bool((KF.logit_farki < 1e-9).all() and (KF.rz_sifir_farki < 1e-9).all())
    print('Formül devreyle', 'aynı' if tut else 'AYNI DEĞİL', '(ölçüt: en büyük |Δ logit| < 1e-9). Bu, ideal çıktının klasik hesabıdır; performans farkının nedenini açıklamaz.')'''


def nb_d():
    c, md, code = G.yeni()
    md(r'''# TrackML – Aşama 10-3d (r2): QEN ve QNoN, açık geometriyle (T4, keşif)

**Soru.** Kenarın açık geometrisi verildiğinde, kenardaki devre (QEN) ve düğümdeki devre (QNoN) klasik ve donuk devreli kontrollerinden ayrılıyor mu? Ön kayıt: karar kaydı §10.20. Bu sürüm yalnız QEN'i içeren r1'in yerini alır; hiçbir 10-3d sonucu görülmeden hazırlandı.

**Tasarım.** K0, N = 200, tohumlar 200–209, sabır 5/20, tavan 120. Geometri = `deta, z0, phi_slope, dzdr` (10-3a B kolu; ölçek yalnız eğitim olaylarından).

| Aile | Modeller | Girdi | Koşu |
|---|---|---|---:|
| QEN (L = 4) | `qen`, `qen_c1`, `qen_c2_esayar`, `qen_c3`; 8a ayarları | geometri (F0 kolu 10-3b'den okunur) | 40 |
| QNoN (L = 1) | `qnon`, `qnon_c1g`, `qnon_c2` (donuk, eş ayarlı), `qnon_c3`; kendi a6 ayarları | geometri ve F0 | 80 |
| QNoN, eş ayar | `qnon_c1g_es`, `qnon_c3_es`: aynı kontroller QNoN'un öğrenme ayarıyla | geometri ve F0 | 40 |

**Geometri nereye girer?** Her iki ailede kenar ağının ilk doğrusal katmanına (QEN'de devrenin ön katmanı, QNoN'da klasik kenar ağının ilk katmanı), hem mesaj ağırlıklarında hem son skorda. Düğüm devresine doğrudan verilmez. 24 yeni ağırlık **sıfırdan** başlar; her model ilk adımda F0 karşılığıyla birebir aynıdır. `qen_c3` tek koordinat okuduğu için 24'ün yalnız 4'ünü kullanabilir.

**Birincil karşılaştırmalar (sonuçtan önce sabit).** Sabır 20, geometri, saflık@99 (eşik doğrulamada). İki ayrı aile, her birinde Bonferroni:
- **QEN** − C1, − C2e, − C3
- **QNoN** − C1g, − C2e, − C3 (kontroller kendi ayarlarıyla, 10-1'deki H1 satırları gibi)

**İkincil.** AUC, gerçekleşen verim, sabır 5, F0'a göre değişim, eş ayarlı QNoN kontrolleri. Ayrıca H1'in iki QNoN satırı F0'da yeni tohumlarla yeniden sınanır. Bölüm 7, QNoN devresinin klasik çarpım formülüne eşitliğini eğitilmiş ağırlıklarda denetler.

**Okuma sınırları.** Ayarlar F0'da seçildi. **QEN ile QNoN birbirine karşı okunmaz:** derinlikleri (4 ve 1) ve öğrenme ayarları farklı. Bütün modeller tavana yakınsa farkın ölçülememesi eşdeğerlik değildir. Kenar saflığı iz bulma verimi değildir.

''' + G.PILOT + r'''

| Bölüm | Ne | Süre (T4) |
|---|---|---|
| 1–2 | Ortam, veri, yardımcılar, kısa sınamalar | 2–3 dk |
| 3 | Tasarım: sütunlar, 10-3b kayıtları, başlangıç kontrolleri | 1–3 dk |
| 4 | Eşdeğerlik: geometri sıfırken F0 ile birebir aynı mı (üç model) | ≈ 15 dk |
| 5 | **Eğitim.** Önce pilot (tohum 200, 16 koşu, ≈ 1 sa), sonra `SADECE_PILOT = False` | toplam ≈ 10 sa |
| 6 | Test skorları, karşılaştırmalar, şekil | ≈ 15–25 dk |
| 7 | QNoN devresi = klasik formül mü (eğitilmiş ağırlıklar) | 1–2 dk |

Her tohumda iki aile birlikte ilerler; oturum koparsa tamamlanan tohumlar iki ailede de eşlidir.

''' + G.KURALLAR.replace('@DIZIN@', 'asama10_3d_r2').replace('§10.11, §10.11a', '§10.20'))
    G.ortak(md, code, '10-3d-r2', 'asama10_3d_r2', (D_TASARIM, D_KOS), (D_TASARIM, D_ANALIZ, D_KAPALI))
    md('## 3. Tasarım ve başlangıç kontrolleri\nBuradaki her ölçüt sonuçtan önce sabittir.')
    code(G.ANAHTAR); code(G.SURE); code(D_TASARIM); code(D_KOS)
    md('## 4. Eşdeğerlik kontrolü\nGeometri sütunları sıfırlanmış eğitim, F0 eğitimiyle **birebir** aynı olmalı (doğrulama eğrisi ve seçilen ağırlıklar). `qen_c3` 10-3b kaydıyla, `qnon_c1g` ve `qnon` bu defterin F0 koşularıyla karşılaştırılır; o iki F0 koşusu asıl kayıt olarak saklanır.')
    code(D_ESDEGER)
    md('## 5. Eğitim\nÖnce tohum 200\'ün 16 koşusu (pilot), sonra kalan tohumlar.')
    code(D_EGITIM)
    md('## 6. Test skorları ve karşılaştırmalar (eski test, keşif)\nHiyerarşik olay × tohum bootstrap\'ı (B = 50.000); bütün modeller ve iki girdi aynı olay ağırlıklarını ve tohum indekslerini paylaşır. Eşikler doğrulamadan sabittir.')
    code(D_ANALIZ)
    md('## 7. QNoN devresi klasik formüle eşit mi?\nTek katmanlı devrenin ideal çıktısı kosinüs çarpımlarıyla yazılabilir (karar kaydı §10.19). Eğitilmiş 40 modelde devre yerine formül konur.')
    code(D_KAPALI)
    md('## Sonraki adım\nPilottan sonra Bölüm 3–5\'in, bütün koşular bitince Bölüm 6 ve 7\'nin çıktısını (şekille birlikte) bana gönder.')
    return c


if __name__ == '__main__':
    d = Path(sys.argv[1]) if len(sys.argv) > 1 else BURASI
    d.mkdir(parents=True, exist_ok=True)
    G.defter(d / 'trackml_asama10_3d_geometri.ipynb', nb_d()); print('10-3d r2 yazıldı:', d)
