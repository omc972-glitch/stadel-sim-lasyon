"""In-process result transfer and independent transport workspace."""
from PySide6.QtWidgets import (QDialog,QVBoxLayout,QHBoxLayout,QLabel,QPushButton,QComboBox,QDoubleSpinBox,
    QSpinBox,QFileDialog,QMessageBox,QWidget,QGridLayout,QTabWidget,QSizePolicy)
from PySide6.QtCore import Qt,QTimer,QPointF,QRectF
from PySide6.QtGui import QImage,QPainter,QColor,QPen,QPolygonF
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event
from collections import Counter
import json
import numpy as np
import molecule
import tutu_engine as engine

STANDARDS={'Tutu Fe₂O₃':'Fe','Tutu MgO':'Mg','Tutu TiO₂':'Ti'}
MAT={'Mn':7.21,'Fe–Mn':7.86,'Au':19.32,'C':2.26,'Si':2.33,'Al':2.7,'Cu':8.96,'Fe':7.87,'H₂O':1.}
class Graph(QWidget):
    def __init__(self,desk,kind):
        super().__init__();self.d=desk;self.kind=kind
        self.setMinimumSize(295,230);self.setSizePolicy(QSizePolicy.Expanding,QSizePolicy.Expanding)
    def paintEvent(self,event):
        d=self.d;p=QPainter(self);p.fillRect(self.rect(),QColor('#101418'))
        w,h=self.width(),self.height();p.setPen(QColor('#b8d4ed'));p.setRenderHint(QPainter.Antialiasing)
        if self.kind=='image' and d.frame is not None:
            n=min(w,h);l=(w-n)/2;t=(h-n)/2
            p.drawImage(QRectF(l,t,n,n),QImage(d.frame.data,512,512,512,QImage.Format_Grayscale8))
            line=d.meta.get('line_px')
            if line is None or d.meta.get('annotation') in ('Ellipse','Rectangle'):line=[0,256,511,256]
            x,y,u,v=line;p.setPen(QPen(QColor('#4bece5'),1.4))
            p.drawLine(QPointF(l+x*n/512,t+y*n/512),QPointF(l+u*n/512,t+v*n/512))
        elif self.kind in ('image','angular') and d.mc:
            tem=d.mc[0]['tem']
            y=np.array(tem['angular_counts'])
            bins=np.array(tem['bins_mrad'])
            x=np.log1p(bins)/np.log1p(bins[-1])
            p.drawText(10,19,'Geçiş açısı  •  mrad  •  kutu başına elektron')
            for angle in (0,1,10,100,1000):
                px=12+int(np.log1p(angle)/np.log1p(bins[-1])*(w-42))
                p.setPen(QColor('#30404b'));p.drawLine(px,34,px,h-29)
                p.setPen(QColor('#bdd4ed'));p.drawText(px,h-10,str(angle))
            p.setPen(QColor('#45b4e6'))
            for j,total in enumerate(y):
                if not total:continue
                height=int((h-72)*np.log1p(total)/np.log1p(y.max()))
                p.fillRect(12+int(x[j]*(w-42)),h-30-height,max(1,int((x[j+1]-x[j])*(w-42))),height,QColor('#45b4e6'))
            px=12+int(np.log1p(tem['aperture_mrad'])/np.log1p(bins[-1])*(w-42))
            p.setPen(QColor('#f2bf55'));p.drawLine(px,34,px,h-30)
            p.drawText(10,37,f"Log ölçek   •   Sarı çizgi açıklık   •   En yüksek {y.max()}")
        elif self.kind in ('profile','hist') and d.frame is not None:
            v=d.profile[:,1] if self.kind=='profile' else d.hist
            title=('Mesafe   0 – %.4g %s'%(d.profile[-1,0],d.meta['unit'])) if self.kind=='profile' else 'Piksel değeri   0 – 255'
            p.drawText(12,h-10,title);p.drawText(12,18,'Yoğunluk  0 – 255' if self.kind=='profile' else f'Piksel sayısı   0 – {v.max()}')
            mx=255 if self.kind=='profile' else v.max()
            for j in range(5):
                p.setPen(QColor('#30404b'));p.drawLine(12,25+j*(h-55)//4,w-12,25+j*(h-55)//4)
            p.setPen(QPen(QColor('#35cbea'),1.4))
            p.drawPolyline(QPolygonF([QPointF(12+i*(w-24)/(len(v)-1),h-30-float(y)*(h-55)/mx) for i,y in enumerate(v)]))
        elif self.kind=='tracks' and d.mc:
            info,tracks,end=d.mc
            depth=sum(a[2] for a in info['layer_inputs'])
            span=max(depth*.5,max(abs(a[0]) for t in tracks for a in t))
            scale=min((w-30)/(2*span),(h-54)/depth)
            p.drawText(10,16,f'X / Z   •   {depth:g} nm   •   ilk {len(tracks)} yörünge')
            p.setPen(QColor('#7a92a3'))
            for z in np.cumsum([0]+[a[2] for a in info['layer_inputs']]):
                p.drawLine(QPointF(5,28+z*scale),QPointF(w-5,28+z*scale))
            for i,track in enumerate(tracks):
                p.setPen(QPen(QColor(['#bbbbbb','#ffad52','#4acbff','#6bf58e'][int(end[i,0])]),1))
                p.drawPolyline(QPolygonF([QPointF(w/2+x*scale,28+z*scale) for x,y,z,e in track]))
            p.setPen(QColor('#bbd4ed'));p.drawText(10,h-7,'Turuncu  geri     Mavi  geçen     Yeşil  duran')
        else:p.drawText(self.rect(),Qt.AlignCenter,'Hesap bekleniyor' if self.kind in ('tracks','image','angular') else 'STADEL ölçümü bekleniyor')
        p.end()

class Spectrum(QWidget):
    def __init__(self,desk):
        super().__init__()
        self.d=desk
        self.setMinimumSize(290,150)
        self.setMouseTracking(True)
    def series(self):
        data=self.d.mc[0]['eds']['data']
        limit=(2000,len(data)-1,200,500,1000,4000)[self.d.span.currentIndex()]
        return data[:limit+1]
    def mouseMoveEvent(self,event):
        if self.d.mc is None:return
        a=self.series()
        i=int(np.clip(round((event.position().x()-12)*(len(a)-1)/(self.width()-24)),0,len(a)-1))
        x,y=a[i,0],a[i,self.d.signal.currentIndex()+1]
        self.d.cursor.setText(f'{x:.2f} keV    {y:.4g} sayım / 10 eV')
    def paintEvent(self,event):
        p=QPainter(self)
        try:
            p.fillRect(self.rect(),QColor('#101418'))
            p.setPen(QColor('#bbd4ed'))
            if self.d.mc is None:
                p.drawText(self.rect(),Qt.AlignCenter,'Spektrum için Hesapla düğmesine basın.')
                return
            a=self.series()
            w,h=self.width()-24,self.height()-50
            y=a[:,1+self.d.signal.currentIndex()]
            scale=y.max()
            xmax=a[-1,0]
            p.drawText(12,16,f'0 – {scale:.4g} sayım / 10 eV')
            p.drawText(w-24,h+44,'keV')
            for i in range(5):
                x=12+i*w//5
                p.setPen(QColor('#30404b'));p.drawLine(x,23,x,24+h)
                p.setPen(QColor('#bbd4ed'));p.drawText(x,h+44,f'{xmax*i/5:g}')
            p.setPen(QColor('#f2bf55'))
            # Retain narrow maxima when reducing many channels to a single pixel.
            bars=np.zeros(w+1)
            np.maximum.at(bars,np.rint(a[:,0]*w/xmax).astype(int),y)
            for i,v in enumerate(bars):
                p.drawLine(12+i,24+h,12+i,24+h-round(h*v/max(1e-30,scale)))
            p.setPen(QColor('#bde4ff'))
            if self.d.signal.currentIndex() in (0,2,6,7,8):
                lines=self.d.mc[0]['eds']['lines_per_electron']
                peaks=[]
                for line in lines:
                    energy=line['keV']
                    if energy>xmax:continue
                    j=int(round(energy*100))
                    field='fluorescence' if self.d.signal.currentIndex()==2 else 'primary'
                    if line[field]>0:peaks.append((line[field],j,line))
                used=[[],[]]
                for _,j,line in sorted(peaks,key=lambda r:-r[0]):
                    px=min(w-40,12+int(j*w/(len(a)-1)))
                    if y[j]<scale*.003 or scale==0:continue
                    if any(abs(px-x)<14 for row in used for x in row):continue
                    for lane,row in enumerate(used):
                        if any(abs(px-x)<51 for x in row):continue
                        row.append(px)
                        p.drawText(px,32+14*lane,line['element']+' '+line['shell'])
                        break
        finally:p.end()


class Tutu(QDialog):
    def __init__(self,parent=None):
        super().__init__(parent);self.setWindowTitle('STADEL tutu   /   Ölçüm ve Monte Carlo')
        self.resize(1070,700);self.setAttribute(Qt.WA_DeleteOnClose)
        self.worker=ThreadPoolExecutor(1);self.stop=Event();self.future=None
        self.meta={};self.mc=self.frame=None;self.counts=None
        self.timer=QTimer(self);self.timer.timeout.connect(self.poll)
        col=QVBoxLayout(self)
        def row():
            a=QHBoxLayout();col.addLayout(a);return a
        def btn(a,t,fn):
            b=QPushButton(t);b.clicked.connect(fn);a.addWidget(b);return b
        def lab(a,t,kind=''):
            b=QLabel(t);b.setObjectName(kind);a.addWidget(b);return b
        a=row();lab(a,'  STADEL tutu  ','section');a.addStretch()
        self.openbtn=btn(a,'STADEL PNG aç',self.open)
        self.material=btn(a,'XYZ / PDB bileşimi',self.import_atoms)
        self.savebtn=btn(a,'Sonuçları ZIP kaydet',self.save);self.savebtn.setEnabled(False)
        self.title=lab(col,'Ölçüm aktarmak için STADEL’de Capture yapın veya kayıtlı bir PNG açın.','caption')
        self.title.setTextFormat(Qt.PlainText);self.title.setWordWrap(True);a=row()
        self.photo=Graph(self,'image');a.addWidget(self.photo,1)
        self.tabs=QTabWidget();a.addWidget(self.tabs,1)
        for kind,name in [('profile','Yoğunluk profili'),('hist','Histogram'),('tracks','Elektron yolları')]:
            self.tabs.addTab(Graph(self,kind),name)
        pane=QWidget();layout=QVBoxLayout(pane);layout.setContentsMargins(3,3,3,3)
        controls=QHBoxLayout();layout.addLayout(controls)
        self.span=QComboBox();self.span.addItems(['0–20 keV','Tüm aralık','0–2 keV','0–5 keV','0–10 keV','0–40 keV'])
        self.signal=QComboBox();self.signal.addItems(['Karakteristik','Frenleme','Floresans','Saçılan fotonlar','Si kaçış','Toplam piki','Beklenen toplam','Poisson örneği'])
        self.signal.setCurrentIndex(6)
        self.spectrum=Spectrum(self)
        for selector in (self.span,self.signal):
            controls.addWidget(selector);selector.currentIndexChanged.connect(self.spectrum.update)
        self.tracebtn=btn(controls,'Foton izi',self.inspect_photon)
        self.tracebtn.setEnabled(False)
        layout.addWidget(self.spectrum,1)
        self.cursor=lab(layout,'Kanalı okumak için spektrum üzerinde gezinin.')
        self.tabs.addTab(pane,'EDS')
        self.angular=Graph(self,'angular');self.tabs.addTab(self.angular,'Açı')
        self.tabs.setTabVisible(4,False)
        self.summary=lab(col,'Turkuaz çizgi profilin alındığı hattı gösterir.','value')
        self.physics=lab(col,'Monte Carlo   •   1–200 kV   •   Düz katman   •   EDS tahmini, kalibre edilmemiş','section')
        self.physics.setWordWrap(True)
        self.form=QWidget();col.addWidget(self.form);g=QGridLayout(self.form)
        def number(i,j,t,v,lo,hi,integer=False):
            a=QSpinBox() if integer else QDoubleSpinBox()
            a.setRange(lo,hi);a.setValue(v);g.addWidget(QLabel(t),i,j);g.addWidget(a,i,j+1)
            a.valueChanged.connect(self.invalidate)
            return a
        self.layers=[]
        for i in range(2):
            b=QComboBox();b.addItems((['Yok'] if i else ['Seçin'])+[el for el in MAT if not (i and el=='Fe–Mn')]+([] if i else list(STANDARDS)))
            g.addWidget(QLabel(f'Katman {i+1}'),i,0);g.addWidget(b,i,1)
            rho=number(i,2,'Yoğunluk (g/cm³)',1,.01,30)
            thickness=number(i,4,'Kalınlık (nm)',50,.1,10000)
            self.layers.append((b,rho,thickness));b.currentTextChanged.connect(lambda t,i=i:self.select(i,t))
        self.energy=number(2,0,'Gerilim (kV)',120,1,200)
        self.n=number(2,2,'Elektron',2000,1,50000,True)
        self.seed=number(2,4,'Tohum',42,0,2147483647,True)
        self.aperture=number(3,0,'Açıklık (mrad)',10,.1,1500)
        self.current=number(3,2,'Akım (pA)',100,.01,100000)
        self.duration=number(3,4,'Süre (s)',10,.01,100000)
        from tutu_eds import DEFAULT
        self.detector=dict(DEFAULT,photons=True,tutu_200=False)
        self.layers[0][0].setToolTip('Fe–Mn örneği yaklaşık %1,45 Mn içerir.')
        self.note=lab(col,'Yoğunluk ve kalınlık giriş değerleridir. TEM görüntüsünden element tayini yapılmaz.')
        self.note.setWordWrap(True)
        a=row();self.go=btn(a,'Hesapla',self.run);self.go.setObjectName('primary')
        self.setup=btn(a,'EDS ayarları',self.configure)
        self.oxidebtn=btn(a,'Tutu Oksit',self.oxide_dialog)
        self.oxide_trace=False
        self.calbtn=btn(a,'Tutu % / ζ',self.quant)
        self.cancel=btn(a,'Durdur',self.stop.set);self.cancel.setEnabled(False)
        self.status=lab(a,'Hazır','stats');a.addStretch()
        self.select(1,'Yok')
    def inspect_photon(self):
        from PySide6.QtWidgets import QPlainTextEdit
        ev=self.mc[0]['eds']['events']
        box=QDialog(self);box.setWindowTitle('Foton geçmişi  •  Konumlar nm, enerji keV')
        col=QVBoxLayout(box);row=QHBoxLayout();col.addLayout(row)
        row.addWidget(QLabel('Foton kimliği'))
        from PySide6.QtWidgets import QLineEdit
        control=QLineEdit('0');control.setMaxLength(19);row.addWidget(control)
        pane=QPlainTextEdit();pane.setReadOnly(True);col.addWidget(pane)
        def show():
            if not control.text().isascii() or not control.text().isdigit():
                pane.setPlainText('Sayısal kimlik girin.');return
            ident=int(control.text())
            if ident>=ev['primary']+ev['children']:
                pane.setPlainText('Foton bulunamadı.');return
            entries=list(ev['blocks'].find(ident))
            if not entries:return
            first=entries[0]
            names=['Sınır','Çıktı','Soğuruldu','Rayleigh','Compton','Pencere kaybı','Sensör kaybı',
                   'Darbe','Si kaçış','Eşik altı','Adım sınırı','Zaman kaybı']
            lines=[f"#{ident}   {ev['kinds'][first['kind']]}   t = {first['time_s']:.9f} s   Ana foton = {first['parent']}"]
            for r in entries:
                lines.append(f"Katman {r['layer']+1}   {names[r['event']]}   {r['start_keV']:.4f} → {r['end_keV']:.4f} keV")
                lines.append(f"({r['x0']:.2f}, {r['y0']:.2f}, {r['z0']:.2f}) → ({r['x1']:.2f}, {r['y1']:.2f}, {r['z1']:.2f})")
            pulses=ev['pulses']
            for pulse in pulses.find(ident):
                lines.append(['Sayıldı','Başka darbeyle birleşti','Ölü sürede','Aralık dışı'][int(pulse[3])])
                if pulse[3]==0:lines.append(f'Ölçülen {pulse[4]:.4f} keV   Kanal {int(pulse[5])}')
            pane.setPlainText(chr(10).join(lines))
        control.editingFinished.connect(show)
        def jump(n):
            control.setText(str(n));show()
        button=QPushButton('Göster');row.addWidget(button);button.clicked.connect(show)
        if ev['children']:
            b=QPushButton('İlk floresans');row.addWidget(b);b.clicked.connect(lambda:jump(ev['primary']))
        counted=next((p[p[:,3]==0] for p in ev['pulses'] if (p[:,3]==0).any()),[])
        if len(counted):
            b=QPushButton('İlk sayım');row.addWidget(b);b.clicked.connect(lambda:jump(int(counted[0,1])))
        show();box.resize(670,330);box.exec();box.deleteLater()
    def oxide_dialog(self):
        import tutu_oxide
        from PySide6.QtWidgets import QLineEdit,QCheckBox
        box=QDialog(self);box.setWindowTitle('Tutu Oksit • 15 kV')
        layout=QVBoxLayout(box)
        select=QComboBox();select.addItems(list(STANDARDS));layout.addWidget(select)
        note=QLabel();note.setWordWrap(True);layout.addWidget(note)
        entry=QLineEdit();layout.addWidget(entry)
        solve=QPushButton('Net piklerden ikili kütle yüzdesi hesapla');layout.addWidget(solve)
        result=QLabel();result.setWordWrap(True);layout.addWidget(result)
        single=QCheckBox('Tekil fotonları izle  •  Çok büyük geçici dosyalar oluşabilir')
        layout.addWidget(single)
        button=QPushButton('Standart ayarlarını yükle');layout.addWidget(button)
        def refresh():
            el=STANDARDS[select.currentText()]
            rec=tutu_oxide.reference()['profiles'][el]
            entry.clear();entry.setPlaceholderText(f'Net {el} Kα ve O Kα alanlarını boşlukla ayırın')
            result.clear()
            note.setText(f"15 kV   •   1 nA   •   {rec['real_s']:.2f} s örnek süre\n"
                         f"Yalnızca {el} ve O varsayılır. "
                         "Aynı koşullarda örneklenmiş ikili oksitler içindir. Diğer elementler hesaba katılmaz.")
        def estimate():
            el=STANDARDS[select.currentText()]
            try:
                metal,oxygen=map(float,entry.text().replace(',','.').split())
                pct=tutu_oxide.percent(metal,oxygen,tutu_oxide.reference()['profiles'][el]['k'])
                result.setText(f'{el} %{pct:.3f}    O %{100-pct:.3f}  •  ikili kütle oranı')
            except ValueError:result.setText('İki pozitif net alan girin.')
        refresh();select.currentIndexChanged.connect(refresh);solve.clicked.connect(estimate)
        button.clicked.connect(box.accept);box.resize(510,265)
        if box.exec():
            self.layers[0][0].setCurrentText(select.currentText())
            self.select(0,select.currentText())
            self.oxide_trace=single.isChecked()
            self.tabs.setCurrentIndex(3)
        box.deleteLater()
    def quant(self):
        from tutu_calibration import K,composition,zeta_wt,zeta_net
        from PySide6.QtWidgets import QLineEdit
        box=QDialog(self);box.setWindowTitle('Tutu  /  İnce film referansları')
        form=QVBoxLayout(box)
        mode=QComboBox()
        mode.addItems(['Tutu-280   •   Fe / Mn   •   ζ   •   200 kV',
                       'Tutu-210   •   Si referanslı Cliff–Lorimer   •   200 kV'])
        form.addWidget(mode)
        note=QLabel();note.setWordWrap(True);form.addWidget(note)
        prediction=QLabel();prediction.setWordWrap(True);form.addWidget(prediction)
        entry=QLineEdit();form.addWidget(entry)
        go=QPushButton('Net piklerden kütle yüzdesi hesapla');form.addWidget(go)
        result=QLabel();result.setWordWrap(True);result.setTextFormat(Qt.PlainText);form.addWidget(result)
        def refresh():
            result.clear();entry.clear();prediction.clear()
            if mode.currentIndex()==0:
                note.setText('Tutu-280 • 20° eğim • Fe–Mn ince film • 970 pA, 60 s referans. '
                             'Soğurma ihmal edilir. Kα net sayımları ayrı bir tahmindir. Genel spektruma uygulanmaz.')
                entry.setPlaceholderText('Ölçülen net sayımlar   Fe=… Mn=…')
                z=self.mc[0]['eds']['zeta'] if self.mc else None
                if z:
                    prediction.setText(('Referans dozu' if z['reference_conditions'] else 'Doza göre ölçeklendi')+
                        '   •   Beklenen net Kα   '+ '    '.join(f'{el} {v:.1f}' for el,v in z['net_Ka'].items()))
                else:
                    prediction.setText('Net tahmin için 200 kV, tek Fe, Mn veya Fe–Mn katmanı (≤150 nm) seçin ve Hesapla düğmesini kullanın.')
            else:
                note.setText('Tutu-210 • Homojen, çok ince numune. '
                    'Yalnızca girilen elementler %100’e tamamlanır. Desteklenenler   '+', '.join(K))
                entry.setPlaceholderText('Ölçülen net K sayımları   Si=… Al=… Mg=…')
        def calc():
            try:
                pairs=[s.split('=') for s in entry.text().split()]
                data={key:float(v.replace(',','.')) for key,v in pairs}
                if len(data)!=len(pairs):raise ValueError('Tekrarlı element.')
                weights=(composition if mode.currentIndex() else zeta_wt)(data)
                result.setText('Kütle %    '+'    '.join(f'{key} {v:.3f}' for key,v in weights.items()))
            except ValueError as err:result.setText('Giriş kontrolü   '+str(err))
        refresh();mode.currentIndexChanged.connect(refresh);go.clicked.connect(calc)
        box.resize(530,270);box.exec();box.deleteLater()
    def configure(self):
        if self.layers[0][0].currentText() in STANDARDS:return self.oxide_dialog()
        from PySide6.QtWidgets import QCheckBox
        box=QDialog(self);box.setWindowTitle('EDS  •  Si dedektör')
        form=QGridLayout(box);values={}
        for i,(key,name,lo,hi) in enumerate([
            ('takeoff_deg','Çıkış açısı (°)',1,90),('solid_sr','Katı açı (sr)',.0001,1),
            ('silicon_um','Etkin Si (µm)',1,5000),('carbon_nm','Karbon pencere (nm)',0,5000),
            ('noise_eV','Elektronik gürültü (eV RMS)',1,200),('dead_us','Ölü süre (µs)',0,100),('pair_us','Darbe ayrımı (µs)',0,10)]):
            val=QDoubleSpinBox();val.setDecimals(4);val.setRange(lo,hi);val.setValue(self.detector[key])
            values[key]=val;form.addWidget(QLabel(name),i,0);form.addWidget(val,i,1)
        photons=QCheckBox('Tekil foton takibi  •  Geçmiş geçici diskte saklanır')
        photons.setChecked(self.detector['photons']);form.addWidget(photons,i+1,0,1,2)
        tutu200=QCheckBox('Tutu-200F 200 kV  •  Pik ve süre profili')
        tutu200.setChecked(self.detector['tutu_200']);form.addWidget(tutu200,i+2,0,1,2)
        def sync():
            for key in ('noise_eV','dead_us','pair_us'):values[key].setEnabled(not tutu200.isChecked())
        tutu200.toggled.connect(sync);sync()
        apply=QPushButton('Uygula');apply.clicked.connect(box.accept);form.addWidget(apply,i+3,1)
        if box.exec():
            self.detector.update(photons=photons.isChecked(),tutu_200=tutu200.isChecked())
            self.detector.update({k:v.value() for k,v in values.items()});self.invalidate()
        box.deleteLater()
    def invalidate(self):
        self.mc=None
        self.future=None;self.tracebtn.setEnabled(False)
        if self.signal.count()>8:
            self.signal.setCurrentIndex(6);self.signal.removeItem(8)
        if self.frame is None:self.summary.setText('Açısal dağılım hesap sonrası gösterilir.')
        self.angular.update();self.photo.update();self.spectrum.update();self.cursor.setText('Kanalı okumak için spektrum üzerinde gezinin.')
        self.physics.setText('Monte Carlo   •   1–200 kV   •   Düz katman   •   EDS tahmini, kalibre edilmemiş')
        self.savebtn.setEnabled(self.frame is not None)
        self.tabs.widget(2).update()
        if hasattr(self,'status'):self.status.setText('Parametreleri kontrol edin.')
    def select(self,i,t):
        _,rho,thick=self.layers[i]
        for a in (rho,thick):a.setEnabled(t!='Yok')
        rho.setValue(MAT.get(t,1.));self.invalidate()
        if i==0:
            import tutu_oxide
            active=t in STANDARDS
            for w in (rho,thick,self.energy,self.current,self.layers[1][0]):
                w.setEnabled(not active)
            self.oxide_trace=False
            if active:
                el=STANDARDS[t]
                rec=tutu_oxide.reference()['profiles'][el]
                self.layers[1][0].setCurrentText('Yok')
                rho.setValue(tutu_oxide.SAMPLES[el][1]);thick.setValue(10000)
                self.energy.setValue(15);self.current.setValue(1000);self.duration.setValue(rec['real_s'])
                self.note.setText('Tutu Oksit • 15 kV örnek profil. Tekil izleme seçimi Tutu Oksit düğmesindedir.')
            elif self.note.text().startswith('Tutu Oksit'):
                self.note.setText('Yoğunluk, gerilim ve kalınlığı kontrol edin.')
                thick.setValue(50);self.current.setValue(100);self.duration.setValue(10)
    def set_counts(self,counts):
        b=self.layers[0][0]
        if b.findText('Numune')<0:b.addItem('Numune')
        b.setCurrentText('Numune');self.counts=dict(counts);self.invalidate()
        self.note.setText('Atom sayıları   '+'   '.join(f'{k} {v}' for k,v in sorted(counts.items()))[:155]+'   •   Yoğunluk ve kalınlık varsayımdır.')
    def transfer(self,a,m):
        self.profile,self.hist=engine.measurement(a,m)
        kv=m.get('voltage_kV')
        if isinstance(kv,(float,int)) and 1<=kv<=200:self.energy.setValue(kv)
        self.tabs.setTabVisible(4,True)
        self.frame=a.copy(order='C');self.meta=json.loads(json.dumps(m,allow_nan=False))
        self.title.setText(f"{str(m.get('sample',''))[:110]}    •    ×{m.get('magnification','—')}    •    {m.get('frames','—')} kare × {m.get('exposure_ms','—')} ms    •    {m['scale']:.6g} {m['unit']}/px")
        self.summary.setText(f'512 × 512     Min {a.min()}     Ortalama {a.mean():.2f}     Maks {a.max()}     •     Profil {self.profile[-1,0]:.5g} {m["unit"]}')
        self.counts=None;self.layers[0][0].setCurrentIndex(0);self.layers[1][0].setCurrentIndex(0)
        self.note.setText('Malzeme seçin veya kaynak XYZ / PDB dosyasını yükleyin. Görüntüden kimyasal bileşim türetilmez.')
        self.invalidate()
        if isinstance(m.get('atom_counts'),dict) and m['atom_counts']:self.set_counts(m['atom_counts'])
        elif m.get('sample_type')=='Au':
            self.layers[0][0].setCurrentText('Au');self.layers[1][0].setCurrentText('C')
            self.note.setText('Au ve C için temsili düz katmanlar. Kalınlıkları kontrol edin.')
        self.savebtn.setEnabled(True);self.tabs.setCurrentIndex(0);self.photo.update()
        for j in range(3):self.tabs.widget(j).update()
    def open(self):
        path,_=QFileDialog.getOpenFileName(self,'Ölçüm aç',str(engine.ROOT),'STADEL (*.png)')
        if path:
            try:self.transfer(*engine.read_png(path))
            except Exception as e:QMessageBox.warning(self,'STADEL tutu',str(e))
    def import_atoms(self):
        path,_=QFileDialog.getOpenFileName(self,'Katman bileşimi',str(engine.ROOT),'Koordinatlar (*.xyz *.pdb *.mol2 *.sdf)')
        if not path:return
        try:
            fmt,parts=molecule.records(path)
            if len(parts)!=1:raise ValueError('Tek kayıt içeren bir koordinat dosyası seçin.')
            self.set_counts(Counter(a[0] for a in molecule.read_atoms(fmt,parts[0])))
        except Exception as e:QMessageBox.warning(self,'Bileşim',str(e))
    def busy(self,active):
        for w in (self.form,self.go,self.openbtn,self.material,self.setup,self.calbtn,self.oxidebtn):w.setEnabled(not active)
        self.cancel.setEnabled(active);self.savebtn.setEnabled(not active and self.frame is not None)
    def run(self):
        layers=[]
        for box,rho,t in self.layers:
            el=box.currentText()
            if el=='Yok':continue
            counts=self.counts if el=='Numune' else {'Fe':6686,'Mn':100} if el=='Fe–Mn' else {'H':2,'O':1} if el=='H₂O' else {el:1}
            if not counts or el=='Seçin':
                self.status.setText('İlk katman için malzeme seçin.');return
            layers.append((counts,rho.value(),t.value()))
        self.invalidate();self.busy(True);self.stop.clear();self.stop.progress=None;self.status.setText('Hesaplanıyor…')
        det=dict(self.detector,current_pA=self.current.value(),duration_s=self.duration.value())
        el=STANDARDS.get(self.layers[0][0].currentText())
        if el:
            import tutu_oxide
            layers=[(*tutu_oxide.SAMPLES[el],10000)]
            det=dict(oxide=el,photons=self.oxide_trace,current_pA=1000,duration_s=self.duration.value())
        self.future=self.worker.submit(engine.run,layers,self.energy.value(),self.n.value(),self.seed.value(),self.stop,
            aperture=self.aperture.value(),detector=det)
        self.timer.start(100)
    def poll(self):
        if not self.future.done():
            progress=getattr(self.stop,'progress',None)
            if progress:
                done,total,rows=progress
                self.status.setText(f'Foton  %{100*done/total:.1f}  •  {done} / {total}  •  {rows} yol')
            return
        self.timer.stop();self.busy(False)
        try:
            self.mc=self.future.result();self.savebtn.setEnabled(True);r=self.mc[0];n=r['N']
            self.status.setText(f"Geri %{100*r['back']/n:.2f}    Geçen %{100*r['through']/n:.2f}    Duran %{100*r['stopped']/n:.2f}    Tamamlanmayan {r['pending']} / {n}")
            t=r['tem'];d=r['eds']
            ev=d['events']
            msg='Tutu-200F pik/süre' if d['detector'].get('tutu_200') else 'Genel Si'
            if d['detector'].get('oxide'):
                msg='Tutu Oksit  •  15 kV'
                if not d['detector']['reference_time']:msg+='  •  Süre ölçekli'
            if ev['enabled']:
                self.tracebtn.setEnabled(ev['primary']>0)
                self.signal.addItem('İzlenen fotonlar');self.signal.setCurrentIndex(8)
                msg+=f"   •   {ev['primary']} kaynak + {ev['children']} floresans   •   {ev['detected']} sayım"
            if d['zeta']:msg+='   •   Tutu-280 net tahmini Tutu % / ζ içinde'
            if d['detector'].get('tutu_200') and not 19<=d['raw_rate_cps']<=1196:msg+='   •   Hız referans dışında'
            if not ev['enabled']:msg+=f"   •   EDS tahmini {d['expected']:.4g}"
            self.physics.setText(f"λ {t['wavelength_pm']:.4f} pm   •   Açıklık içinde {t['bf']}/{n}   •   "+msg)
            if d['no_tabulated_lines']:
                self.note.setText('EDS için çizgi verisi bulunmayan elementler   '+', '.join(d['no_tabulated_lines']))
            elif self.note.text().startswith('EDS için çizgi'):
                self.note.setText('Kalınlık ve yoğunluğu numuneye göre ayarlayın.')
            self.angular.update();self.photo.update();self.spectrum.update()
            if self.frame is None:
                self.summary.setText('Açısal dağılım   •   Yalnızca geçen elektronlar   •   Sayımlar logaritmik ölçekte')
            if self.tabs.currentIndex()!=3:self.tabs.setCurrentIndex(3 if ev['enabled'] else 2)
            self.tabs.widget(2).update()
        except InterruptedError:self.status.setText('Durduruldu.')
        except Exception as e:self.status.setText(str(e)[:100])
    def save(self):
        path,_=QFileDialog.getSaveFileName(self,'Analizi kaydet','STADEL_tutu.zip','ZIP (*.zip)')
        if path:
            try:engine.archive(path,self.frame,self.meta,self.mc);self.status.setText('Kaydedildi  •  '+Path(path).name)
            except Exception as e:QMessageBox.warning(self,'Kayıt',str(e))
    def done(self,result):
        self.stop.set();self.timer.stop();self.worker.shutdown(wait=False,cancel_futures=True);super().done(result)
