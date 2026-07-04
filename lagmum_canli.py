#!/usr/bin/env python3
# =======================================================================
#  lagmum_canli.py  —  CANLI İŞLEM BOTU
#  Strateji: A %7 girişi (DÜZ) · ratchet adaptif-α Laguerre çıkışı
#            + hedef %25 (fiyat) + SL %65 (ROE) · 10x · 5 USDT marjin
#  Borsa: Binance USDM futures (ccxt + ccxt.pro websocket)
#
#  GİRİŞ (motordaki gen_a_signals ile BİREBİR aynı):
#   - Laguerre(α0.80) renk DÖNÜŞÜ (flip).
#   - flip yönünde GÖVDE(açılış→kapanış) >= %7:
#       * geçmiş-5 mumda (flip mumu dahil) varsa -> flip mumunun KAPANIŞINDA gir
#       * yoksa gelecek-5 mumda (yeni flip olana kadar) ilk gövde mumunun KAPANIŞINDA gir
#   - yon=up  -> LONG (yukarıyı takip) ; yon=down -> SHORT (aşağıyı takip)   [DÜZ]
#   - giriş fiyatı = giriş mumunun KAPANIŞI.
#
#  ÇIKIŞ (her mum kapanışında + tick'te; ilk tetiklenen kazanır, SL önce):
#   - SL %65 ROE  = fiyat %6.5 aleyhte (wick) -> kapat
#   - hedef %25   = favorable FİYAT %25 (wick) = ROE %250 -> kapat
#   - ratchet Laguerre: α = tepe favorable FİYAT %'sine göre (A çizelgesi),
#       Laguerre(α) giriş-flip renginden DÖNÜNCE -> kapat
#
#  ⚠️ GERÇEK PARA. Önce küçük/test ile doğrula. Backtest idealize (slipaj/gecikme yok).
# =======================================================================
import os, time, json, math, signal, asyncio, logging
from collections import deque
from datetime import datetime, timezone
import numpy as np
import pandas as pd
import requests
import ccxt
import ccxt.pro as ccxtpro
from dotenv import load_dotenv
load_dotenv("/root/.env")

# =======================================================================
# PARAMETRELER
# =======================================================================
# --- API (Binance USDM futures) ---
API_KEY    = os.environ.get("BINANCE_API_KEY", "")      # ortam değişkeninden ya da buraya
API_SECRET = os.environ.get("BINANCE_API_SECRET", "")

TELEGRAM_TOKEN   = os.environ.get("TELEGRAM_BOT_TOKEN", "")        # boşsa Telegram kapalı
TELEGRAM_CHAT_ID = os.environ.get("TELEGRAM_CHAT_ID", "")

# --- Zaman / mum ---
TIMEFRAME        = "5m"
MUM_DAKIKA       = 5
OHLCV_MUM_SAYISI = 200       # Laguerre için tutulan geçmiş mum (>=120 önerilir)

# --- GİRİŞ: A %10 (motordaki gen_a_signals ile aynı) ---
A_ESIK            = 7.0     # flip yönünde GÖVDE eşiği % (geçmiş ve gelecek kolu AYNI eşik)
A_GECMIS_PENCERE  = 5        # flip anında geriye bakılan mum (flip mumu dahil)
A_GELECEK_PENCERE = 5        # flip sonrası gövde beklenen mum (yeni flip olunca iptal = bayat-fix)

# --- Laguerre ---
LAG_ALPHA_GIRIS   = 0.80     # giriş flip'i bu alpha'da izlenir

# --- RATCHET çıkış alpha çizelgesi (A) : (tepe_favorable_FİYAT_%, alpha) eşik-üstü ---
#  <%4 ->0.80 · >=%4 ->0.65 · >=%7 ->0.50 · >=%35 ->0.40 · >=%60 ->0.65 (yalnız YUKARI ratchet)
RATCHET = [(60.0, 0.65), (35.0, 0.40), (7.0, 0.50), (4.0, 0.65), (0.0, 0.80)]

# --- ÇIKIŞ sistemleri ---
HEDEF_FIYAT_PCT   = 25.0     # hedef: favorable FİYAT %25 (=ROE %250 @10x) -> TP
SL_ROE_PCT        = 65.0     # SL: ROE %65 (=fiyat %6.5 @10x) -> stop

# --- Pozisyon ---
LEVERAGE          = 10
MARJIN_USDT       = 7.0      # işlem başına teminat (notional = MARJIN*LEVERAGE = 50 USDT)
MARGIN_MODE       = "isolated"   # 'isolated' | 'cross'
MAX_ESZAMANLI     = 40       # aynı anda en fazla açık pozisyon (sermaye kontrolü)
DONDUR_KAT        = 2.0      # eşik = DONDUR_KAT * MARJIN_USDT  (2x marjin)
DONDUR_SAAT       = 12       # eşik aşılınca coini kaç saat dondur
DONDUR_ESIK_USDT  = DONDUR_KAT * MARJIN_USDT   # MARJIN degisince OTOMATIK
TEK_POZ_PER_COIN  = True     # coin başına tek pozisyon

# --- Evren / kara liste ---
SADECE = []                  # boşsa tüm USDT-perp; ['BTC/USDT',...] verilirse sadece bunlar
KARA_LISTE = set()           # işleme alınmayacak coin'ler (örn {"ATA","FARM"})

# --- Çalışma ---
CANLI_EMIR        = True    # ⚠️ False = DRY-RUN (emir göndermez, sadece loglar). Gerçek için True.
LOG_DOSYA         = "lagmum_canli.log"
DURUM_DOSYA       = "lagmum_canli_durum.json"   # açık pozisyon snapshot (restart için)

# =======================================================================
# LOG / TELEGRAM
# =======================================================================
logging.basicConfig(level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    handlers=[logging.FileHandler(LOG_DOSYA, encoding="utf-8"), logging.StreamHandler()])
log = logging.getLogger("canli")

def tg(msg):
    if not TELEGRAM_TOKEN or not TELEGRAM_CHAT_ID: return
    try:
        requests.post(f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendMessage",
                      data={"chat_id": TELEGRAM_CHAT_ID, "text": msg}, timeout=8)
    except Exception as e:
        log.warning(f"tg hata: {e}")

# =======================================================================
# LAGUERRE (motorla ve lagmum72 ile birebir)
# =======================================================================
def laguerre_renkler(df, alpha):
    g = 1 - alpha
    s = (df["high"] + df["low"]) / 2
    n = len(s)
    L0=np.zeros(n); L1=np.zeros(n); L2=np.zeros(n); L3=np.zeros(n)
    for i in range(1, n):
        L0[i]=(1-g)*s.iloc[i]+g*L0[i-1]
        L1[i]=-g*L0[i]+L0[i-1]+g*L1[i-1]
        L2[i]=-g*L1[i]+L1[i-1]+g*L2[i-1]
        L3[i]=-g*L2[i]+L2[i-1]+g*L3[i-1]
    lagf=(L0+2*L1+2*L2+L3)/6
    c=["red"]*n
    for i in range(1, n):
        c[i]="green" if lagf[i]>lagf[i-1] else "red"
    return c

def son_renk(sym, alpha):
    dq = mumlar.get(sym)
    if not dq or len(dq) < 5: return None
    df = pd.DataFrame(list(dq), columns=["timestamp","open","high","low","close"])
    return laguerre_renkler(df, alpha)[-1]

def ratchet_alpha(peak_fav_pct):
    for esik, a in RATCHET:        # büyükten küçüğe
        if peak_fav_pct >= esik: return a
    return RATCHET[-1][1]

# =======================================================================
# DURUM
# =======================================================================
mumlar   = {}     # sym -> deque[(ts,o,h,l,c)] kapanmış mumlar
canli    = {}     # sym -> {"ts","open","high","low","close"} oluşan mum
son_ts   = {}     # sym -> son görülen oluşan-mum ts
lag_renk = {}     # sym -> son Laguerre rengi (α giriş)
izleme   = {}     # sym -> {"yon","kalan"} aktif gelecek-pencere gövde izleyici (giriş için)
pozlar   = {}     # sym -> açık pozisyon dict
coin_cum    = {}  # sym -> [gün_str, kümülatif_net_pnl]
coin_dondur = {}  # sym -> dondurma_bitiş_ms
kilit    = asyncio.Lock()

EX = None         # ccxt (senkron, emir + hesap)
MARKETS = {}

def _body_yon(o, c, yon, esik):
    if o <= 0: return False
    if yon == "up"   and c > o and (c-o)/o*100 >= esik: return True
    if yon == "down" and c < o and (o-c)/o*100 >= esik: return True
    return False

def gecmis_govde_var_mi(sym, yon, esik):
    dq = mumlar.get(sym)
    if not dq: return False
    for (ts,o,h,l,c) in list(dq)[-A_GECMIS_PENCERE:]:   # flip mumu dahil son N kapanmış
        if _body_yon(o, c, yon, esik): return True
    return False

# =======================================================================
# EMİR / POZİSYON
# =======================================================================
def borsa_kur():
    ex = ccxt.binance({
        "apiKey": API_KEY, "secret": API_SECRET,
        "enableRateLimit": True, "timeout": 20000,
        "options": {"defaultType": "future"},
    })
    return ex

def kaldirac_ayarla(sym):
    ok = True
    try:
        EX.set_leverage(LEVERAGE, sym)
    except Exception as e:
        ok = False
        if "-4028" in str(e) or "not valid" in str(e):
            log.info(f"{sym} {LEVERAGE}x desteklenmiyor, atlandı")
        else:
            log.warning(f"{sym} set_leverage: {e}")
    try: EX.set_margin_mode(MARGIN_MODE, sym)
    except Exception as e:
        if "No need to change" not in str(e): log.warning(f"{sym} margin_mode: {e}")
    return ok

def miktar_hesapla(sym, fiyat):
    notional = MARJIN_USDT * LEVERAGE
    qty = notional / fiyat
    try: qty = float(EX.amount_to_precision(sym, qty))
    except Exception: qty = round(qty, 3)
    return qty

def poz_ac(sym, yon, fiyat, ts):
    """yon=up->LONG(buy), yon=down->SHORT(sell). DÜZ."""
    side = "buy" if yon == "up" else "sell"
    long = (yon == "up")
    qty = miktar_hesapla(sym, fiyat)
    if qty <= 0:
        log.warning(f"{sym} qty=0, atlandı"); return None
    entry_color = "green" if yon == "up" else "red"   # giriş flip rengi
    if CANLI_EMIR:
        if not kaldirac_ayarla(sym):
            return None
        try:
            o = EX.create_order(sym, "market", side, qty, params={"reduceOnly": False})
            fiyat = float(o.get("average") or o.get("price") or fiyat)
        except Exception as e:
            log.error(f"{sym} AÇMA HATASI: {e}"); tg(f"❌ {sym} açma hata: {e}"); return None
    poz = {"sym": sym, "yon": yon, "long": long, "side": side, "qty": qty,
           "entry": fiyat, "entry_ts": ts, "entry_color": entry_color,
           "peak_fav": 0.0, "acilis_iso": datetime.now(timezone.utc).isoformat()}
    pozlar[sym] = poz
    durum_yaz()
    msg = f"{'🔻SHORT' if not long else '🔺LONG'} {sym} @ {fiyat:.6g}  qty={qty}  (A7 düz flip, marjin {MARJIN_USDT}$ x{LEVERAGE})"
    log.info(("[CANLI] " if CANLI_EMIR else "[DRY] ") + msg); tg(msg)
    return poz

def poz_kapat(sym, fiyat, neden):
    poz = pozlar.get(sym)
    if not poz: return
    side = "buy" if poz["side"] == "sell" else "sell"   # ters yön, reduceOnly
    fav = (fiyat-poz["entry"])/poz["entry"]*100 if poz["long"] else (poz["entry"]-fiyat)/poz["entry"]*100
    roe = fav * LEVERAGE
    if CANLI_EMIR:
        try:
            o = EX.create_order(sym, "market", side, poz["qty"], params={"reduceOnly": True})
            fiyat = float(o.get("average") or o.get("price") or fiyat)
            fav = (fiyat-poz["entry"])/poz["entry"]*100 if poz["long"] else (poz["entry"]-fiyat)/poz["entry"]*100
            roe = fav * LEVERAGE
        except Exception as e:
            es = str(e)
            if "-2022" in es or "-4046" in es or "ReduceOnly" in es:
                log.warning(f"{sym} borsada poz yok (ReduceOnly red) -> hayalet temizlendi")
                tg(f"♻ {sym} hayalet poz temizlendi (borsada kapalı)")
                pozlar.pop(sym, None); coin_dondur.pop(sym, None); durum_yaz(); return
            log.error(f"{sym} KAPAMA HATASI: {e}"); tg(f"❌ {sym} kapama hata: {e}"); return
    pnl = MARJIN_USDT * roe/100.0
    _gun = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    ck = coin_cum.get(sym)
    if not ck or ck[0] != _gun:
        coin_cum[sym] = [_gun, 0.0]
    coin_cum[sym][1] += pnl
    if coin_cum[sym][1] <= -DONDUR_ESIK_USDT:
        coin_dondur[sym] = int(datetime.now(timezone.utc).timestamp()*1000) + DONDUR_SAAT*3600*1000
        log.info(f"{sym} DONDURULDU: kümülatif {coin_cum[sym][1]:+.2f}$ <= -{DONDUR_ESIK_USDT:.0f}$ -> {DONDUR_SAAT}s")
        tg(f"❄ {sym} donduruldu ({coin_cum[sym][1]:+.1f}$, {DONDUR_SAAT}s)")
    pozlar.pop(sym, None); durum_yaz()
    msg = f"✖ KAPAT {sym} @ {fiyat:.6g}  neden={neden}  ROE {roe:+.0f}%  P/L {pnl:+.2f}$"
    log.info(("[CANLI] " if CANLI_EMIR else "[DRY] ") + msg); tg(msg)

def durum_yaz():
    try:
        with open(DURUM_DOSYA, "w", encoding="utf-8") as f:
            json.dump({"ts": datetime.now(timezone.utc).isoformat(), "pozlar": pozlar}, f, ensure_ascii=False)
    except Exception as e:
        log.warning(f"durum_yaz: {e}")

# =======================================================================
# GİRİŞ TESPİTİ (mum kapanışında) — gen_a_signals ile aynı
# =======================================================================
def giris_kontrol(sym, kapanan, eski_renk, yeni_renk):
    ts,o,h,l,c = kapanan
    # 1) yeni flip -> geçmiş-5 gövde kontrolü (flip mumu dahil) ; yoksa gelecek-pencere aç
    if eski_renk is not None and yeni_renk is not None and yeni_renk != eski_renk:
        yon = "up" if yeni_renk == "green" else "down"
        if gecmis_govde_var_mi(sym, yon, A_ESIK):
            _giris_yap(sym, yon, c, ts, "gecmis")
            izleme.pop(sym, None)
        else:
            izleme[sym] = {"yon": yon, "kalan": A_GELECEK_PENCERE}   # gelecek-5 bekle
    else:
        # 2) aktif gelecek-pencere izleyici: bu kapanan mumda gövde var mı?
        iz = izleme.get(sym)
        if iz:
            yon = iz["yon"]
            if _body_yon(o, c, yon, A_ESIK):
                _giris_yap(sym, yon, c, ts, "gelecek")
                izleme.pop(sym, None)

def _giris_yap(sym, yon, fiyat, ts, kol):
    coin = sym.split("/")[0]
    if coin in KARA_LISTE: return
    if TEK_POZ_PER_COIN and sym in pozlar: return            # coin meşgul
    _now = int(datetime.now(timezone.utc).timestamp()*1000)
    _fz = coin_dondur.get(sym, 0)
    if _fz:
        if _now < _fz:
            log.info(f"{sym} dondurulmuş, atlandı ({kol})"); return
        else:
            coin_dondur.pop(sym, None); coin_cum.pop(sym, None)
    if len([p for p in pozlar]) >= MAX_ESZAMANLI:
        log.info(f"{sym} sinyal ama MAX_ESZAMANLI dolu ({MAX_ESZAMANLI})"); return
    poz_ac(sym, yon, fiyat, ts)

# =======================================================================
# ÇIKIŞ KONTROLÜ
# =======================================================================
def cikis_kontrol_tick(sym):
    """Oluşan mumun anlık high/low'u ile SL/hedef (wick) — hızlı tepki."""
    poz = pozlar.get(sym); cm = canli.get(sym)
    if not poz or not cm: return
    e = poz["entry"]
    if poz["long"]:
        fav_wick = (cm["high"]-e)/e*100; adv_wick = (e-cm["low"])/e*100
    else:
        fav_wick = (e-cm["low"])/e*100;  adv_wick = (cm["high"]-e)/e*100
    # SL önce (ROE bazlı): adv fiyat >= SL_ROE/LEVERAGE
    if adv_wick >= SL_ROE_PCT/LEVERAGE:
        poz_kapat(sym, e*(1 - SL_ROE_PCT/LEVERAGE/100) if poz["long"] else e*(1 + SL_ROE_PCT/LEVERAGE/100), "SL"); return
    if fav_wick >= HEDEF_FIYAT_PCT:
        poz_kapat(sym, e*(1 + HEDEF_FIYAT_PCT/100) if poz["long"] else e*(1 - HEDEF_FIYAT_PCT/100), "hedef"); return

def cikis_kontrol_kapanis(sym, kapanan):
    """Mum kapanışında: SL/hedef (wick) + ratchet Laguerre (close)."""
    poz = pozlar.get(sym)
    if not poz: return
    ts,o,h,l,c = kapanan; e = poz["entry"]
    if poz["long"]:
        fav_wick=(h-e)/e*100; adv_wick=(e-l)/e*100; fav_close=(c-e)/e*100
    else:
        fav_wick=(e-l)/e*100; adv_wick=(h-e)/e*100; fav_close=(e-c)/e*100
    if adv_wick >= SL_ROE_PCT/LEVERAGE:
        poz_kapat(sym, e*(1 - SL_ROE_PCT/LEVERAGE/100) if poz["long"] else e*(1 + SL_ROE_PCT/LEVERAGE/100), "SL"); return
    if fav_wick >= HEDEF_FIYAT_PCT:
        poz_kapat(sym, e*(1 + HEDEF_FIYAT_PCT/100) if poz["long"] else e*(1 - HEDEF_FIYAT_PCT/100), "hedef"); return
    # ratchet: tepe favorable (close) -> alpha -> Laguerre(α) giriş renginden döndü mü
    if fav_close > poz["peak_fav"]: poz["peak_fav"] = fav_close
    a = ratchet_alpha(poz["peak_fav"])
    col = son_renk(sym, a)
    if col is not None and col != poz["entry_color"]:
        poz_kapat(sym, c, f"ratchet(α{a})")

# =======================================================================
# WEBSOCKET MUM AKIŞI
# =======================================================================
def mum_kapandi(sym, kapanan):
    dq = mumlar.setdefault(sym, deque(maxlen=OHLCV_MUM_SAYISI+10))
    if dq and dq[-1][0] == kapanan[0]: return
    dq.append(kapanan)
    yeni = son_renk(sym, LAG_ALPHA_GIRIS)
    eski = lag_renk.get(sym)
    if yeni is not None: lag_renk[sym] = yeni
    # gelecek-pencere sayaç
    iz = izleme.get(sym)
    if iz:
        iz["kalan"] -= 1
        if iz["kalan"] <= 0: izleme.pop(sym, None)
    # önce AÇIK pozisyonun çıkışını bu kapanan mumla değerlendir
    cikis_kontrol_kapanis(sym, kapanan)
    # sonra yeni giriş sinyali
    giris_kontrol(sym, kapanan, eski, yeni)

def ws_guncelle(sym, candles):
    if not candles: return
    latest = candles[-1]; ts = latest[0]
    onceki = canli.get(sym); onceki_ts = son_ts.get(sym)
    if onceki_ts is not None and ts > onceki_ts and onceki is not None:
        kapanan = (onceki["ts"], onceki["open"], onceki["high"], onceki["low"], onceki["close"])
        mum_kapandi(sym, kapanan)
    canli[sym] = {"ts": ts, "open": float(latest[1]), "high": float(latest[2]),
                  "low": float(latest[3]), "close": float(latest[4])}
    son_ts[sym] = ts
    cikis_kontrol_tick(sym)   # her tick'te SL/hedef (hızlı)

# =======================================================================
# RESTART: borsadan açık pozisyonları çek
# =======================================================================
def pozisyonlari_yukle():
    if not CANLI_EMIR: 
        # dry-run: durum dosyasından oku
        try:
            with open(DURUM_DOSYA, encoding="utf-8") as f:
                d = json.load(f); pozlar.update(d.get("pozlar", {}))
                log.info(f"durum dosyasından {len(pozlar)} poz yüklendi (dry)")
        except Exception: pass
        return
    try:
        ps = EX.fetch_positions()
        for p in ps:
            amt = float(p.get("contracts") or 0)
            if amt == 0: continue
            sym = p["symbol"]; long = (p.get("side")=="long")
            entry = float(p.get("entryPrice") or 0)
            pozlar[sym] = {"sym":sym,"yon":("up" if long else "down"),"long":long,
                           "side":("buy" if long else "sell"),"qty":abs(amt),"entry":entry,
                           "entry_ts":0,"entry_color":("green" if long else "red"),
                           "peak_fav":0.0,"acilis_iso":"restart"}
        log.info(f"borsadan {len(pozlar)} açık poz yüklendi")
        tg(f"♻ restart: {len(pozlar)} açık pozisyon devralındı")
    except Exception as e:
        log.error(f"poz yükleme hata: {e}")

# =======================================================================
# ANA DÖNGÜ
# =======================================================================
async def calistir():
    global EX, MARKETS
    EX = borsa_kur()
    MARKETS = EX.load_markets()
    # evren
    if SADECE:
        semboller = [s for s in SADECE if s in MARKETS]
    else:
        semboller = [s for s,m in MARKETS.items()
                     if m.get("swap") and m.get("quote")=="USDT" and m.get("active")
                     and s.split("/")[0] not in KARA_LISTE]
    log.info(f"{len(semboller)} sembol izlenecek · CANLI_EMIR={CANLI_EMIR} · A%{A_ESIK} ratchet hedef%{HEDEF_FIYAT_PCT} SL{SL_ROE_PCT} x{LEVERAGE} marjin {MARJIN_USDT}$")
    tg(f"▶ lagmum_canli başladı · {len(semboller)} sembol · {'CANLI' if CANLI_EMIR else 'DRY-RUN'} · A7 DÜZ hedef25 SL65 x10 5$")
    pozisyonlari_yukle()

    wsx = ccxtpro.binance({"options":{"defaultType":"future"}, "enableRateLimit":True})
    # geçmiş mumları doldur (Laguerre başlangıcı)
    for s in semboller:
        try:
            oc = await wsx.fetch_ohlcv(s, TIMEFRAME, limit=OHLCV_MUM_SAYISI)
            dq = mumlar.setdefault(s, deque(maxlen=OHLCV_MUM_SAYISI+10))
            for k in oc[:-1]:
                dq.append((k[0], float(k[1]), float(k[2]), float(k[3]), float(k[4])))
            lag_renk[s] = son_renk(s, LAG_ALPHA_GIRIS)
        except Exception as e:
            log.warning(f"{s} geçmiş yok: {e}")
    log.info("geçmiş mumlar yüklendi, websocket başlıyor")

    # ccxt.pro toplu izleme; bazı sürümlerde watch_ohlcv_for_symbols var
    subs = [[s, TIMEFRAME] for s in semboller]
    while True:
        try:
            data = await wsx.watch_ohlcv_for_symbols(subs)
            for sym, tfdata in data.items():
                for _tf, candles in tfdata.items():
                    async with kilit:
                        ws_guncelle(sym, candles)
        except Exception as e:
            log.error(f"ws döngü hata: {e}; 5sn sonra tekrar")
            await asyncio.sleep(5)

def _dur(signum, frame):
    log.info("durduruluyor..."); tg("⏹ lagmum_canli durdu")
    durum_yaz(); os._exit(0)

if __name__ == "__main__":
    signal.signal(signal.SIGINT, _dur); signal.signal(signal.SIGTERM, _dur)
    asyncio.run(calistir())
