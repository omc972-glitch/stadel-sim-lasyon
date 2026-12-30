# STADEL • Sanal TEM ve STADEL tutu (Monte Carlo / EDS)

> **Eğitim ve Araştırma Prototipi / Educational Prototype**  
> Bu proje yalnızca eğitim, görselleştirme ve keşif amaçlı bir simülasyon prototipidir. Deneysel cihaz kalibrasyonu, klinik tanı veya nicel mikroanaliz doğrulaması iddiası taşımaz. Üçüncü taraf mikroskop üreticileri veya ticari yazılımlarla bağlantılı değildir.

**STADEL**, Python tabanlı bir sanal Transmisyon Elektron Mikroskobu (**TEM**) arayüzü ile **STADEL tutu** adlı bağımsız düz-katman **Monte Carlo elektron taşınımı ve EDS (X-ışını) analiz** modülünü birleştiren açık kaynak sürümüdür.

## Özellikler
- **STADEL 3.0 TEM Laboratuvarı (`src/stadel3.py`, `src/console_ui.py`):**
  - Cihaz başlangıç akışı: *Tutucuyu tak → Vakumu başlat → Akımı başlat → Demeti aç*
  - Sentetik `Au / C` ızgara, `.pdb`, `.ent`, `.sdf`, `.mol`, `.mol2`, `.xyz` (çok kareli yörünge dahil) ve gri görüntü yükleme
  - Yeşil fosfor ekran, `512 × 512` kamera integrasyonu, `FOCUS`, `STIG X/Y`, `INTENSITY`, `BEAM Ø`, `TILT X/Y`, `Alan FFT`, `LutMonitor` ve meta verili PNG dışa aktarımı
- **STADEL tutu (`src/tutu_ui.py`, `src/tutu_engine.py`, `src/tutu_eds.py`):**
  - STADEL’de `Capture` edilen ham kare, gerilim, çizgi profili ve histogramı doğrudan devralır
  - `1–200 keV` aralığında 1 veya 2 düz katman için Monte Carlo elektron taşınımı, açı dağılımı ve enerji kaybı
  - `xraylib 4.3.0` tabanlı `data/atomic43.npz` ve `data/relax43.npz` ile Lotz kabuk iyonlaşması, Kramers bremsstrahlung, Auger/Coster–Kronig gevşeme ve tekil 3B foton takibi
  - Örnek ince film (`Tutu-280`, `Tutu-210`), `Tutu-200F` ve `Tutu Oksit` ön ayar profilleri
  - Tüm çıktıları tek bir `STADEL_tutu.zip` arşivinde dışa aktarır

## Kurulum ve Çalıştırma

### En Kolay Yol (Windows — Tek Tık)
1. Depoyu `git clone` ile indirin veya **Code → Download ZIP** ile indirip klasöre çıkarın.
2. **`baslat.bat`** dosyasına çift tıklayın (doğrudan Monte Carlo / EDS penceresi için **`tutu_baslat.bat`**).
3. İlk çalıştırmada `.venv` sanal ortamı otomatik oluşturulur ve `requirements.txt` paketleri kurulur. Sonraki açılışlarda doğrudan program başlar.

### Manuel Kurulum (Windows / Linux / macOS — Python 3.10–3.13 önerilir)
```bash
git clone <repo-url>
cd Stadel_guvenli
python -m venv .venv
```
Sanal ortamı etkinleştirin:
- Windows (PowerShell): `.venv\Scripts\Activate.ps1`
- Linux / macOS: `source .venv/bin/activate`

Paketleri kurun, ortamı kontrol edin ve çalıştırın:
```bash
python -m pip install -r requirements.txt
python run.py --check

# Sanal TEM laboratuvarı
python run.py

# Doğrudan STADEL tutu (Monte Carlo / EDS) penceresi
python run.py --tutu

# OpenGL sürücüsü sorun çıkarırsa CPU çizimi
python run.py --cpu
```
Linux / macOS üzerinde tek komutla başlatmak için `bash run.sh` (veya `bash run.sh --tutu`) kullanabilirsiniz.

## İlk 60 Saniye — Nasıl Kullanılır?
1. **Görüntüyü açın:** `Live` düğmesine basın (veya alttaki ana düğmeden sırayla *Tutucuyu tak → Vakumu başlat → Akımı başlat → Demeti aç* adımlarını izleyin).
2. **İsterseniz örnek numune yükleyin (tutucu dışarıdayken):** `Dosya aç` ile `examples/au_fcc_kristal_12x12x12.xyz` veya `examples/su.pdb` dosyasını seçin.
3. **Ölçüm alın ve Monte Carlo/EDS çalıştırın:** `Kamera` → `Capture` → `STADEL tutu’ya aktar` → katman/kalınlık seçip `Hesapla` → `Sonuçları ZIP kaydet`.

## Testler ve Doğrulama
```bash
# Ortam ve veri dosyası kontrolü
python run.py --check

# Hızlı arayüz + yakalama testi
python run.py --self-test

# Birim testleri
python -m unittest discover -s src -v
```

## Sorun Giderme
- **Eksik paket / veri uyarısı:** `python run.py --check` komutu eksik bileşenleri ve çözüm komutunu net biçimde listeler.
- **OpenGL siyah ekran veya çökme:** `python run.py --cpu` (Windows'ta `baslat.bat --cpu`) ile CPU çizimini kullanın.
- **`PySide6-Essentials` kurulamıyorsa:** Python 3.15+ gibi çok yeni sürümlerde henüz hazır wheel bulunmayabilir; Python `3.10–3.13` kullanmanız önerilir.
- **Linux başsız/minimal ortamlar:** `specimen.py` içindeki `tkinter` bağımlılığı yalnızca eski düzenleyici çağrıldığında yüklenir; ana arayüz ve testler `python3-tk` olmadan da çalışır.

## Opsiyonel Elastik Saçılma Tabloları
Varsayılan olarak `src/tutu_engine.py`, üçüncü taraf ikili veya tablo gerektirmeyen yerleşik **analitik ekranlanmış Rutherford** kesit/açı modelini (`1–200 keV`) kullanır.  
İsterseniz kendi yasal olarak edindiğiniz uyumlu `.TOT`/`.R` tablolarını `data/mott/` dizinine koyabilir veya `STADEL_MOTT_DIR` ortam değişkeniyle gösterebilirsiniz; bu durumda `≤ 30 keV` aralığında tablolar otomatik kullanılır.

## Örnek Dosyalar (`examples/`)
- `su.pdb`, `su.sdf`, `su.mol2`, `su.xyz`, `iki_kayit.sdf` — Küçük molekül ve çoklu kayıt testleri
- `au_fcc_kristal_12x12x12.xyz` — `Au` FCC `12×12×12` süper hücresi (`6.912` atom, `a = 4.0782 Å`)

## Lisans ve Sorumluluk Reddi
Kaynak kodlar `MIT` lisansı ([LICENSE](LICENSE)) altındadır. Üçüncü taraf kütüphane, veri dosyası ve literatür bildirimleri için [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) dosyasına bakın.

---

### English Summary
**STADEL** is an open-source, educational Python virtual TEM console bundled with **STADEL tutu**, an independent slab Monte Carlo electron transport and analog photon EDS simulator (`1–200 keV`). On Windows, double-click `baslat.bat` (or `tutu_baslat.bat`); on Linux/macOS, run `bash run.sh` or use `python run.py` after `pip install -r requirements.txt` (Python 3.10–3.13 recommended). Run `python run.py --check` to verify dependencies and data files, or `python run.py --cpu` if OpenGL fails. No proprietary executables, textbooks, or third-party scattering binaries are included in this repository. By default, `tutu_engine.py` runs an analytic screened Rutherford model and uses offline atomic tables generated from `xraylib 4.3.0` (`BSD-3-Clause`). All outputs are illustrative simulation data and are not experimentally calibrated.
