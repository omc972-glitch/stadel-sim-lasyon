import sys,time,math,json
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from PySide6.QtWidgets import (QApplication,QMainWindow,QWidget,QLabel,QPushButton,
    QVBoxLayout,QHBoxLayout,QComboBox,QDial,QProgressBar,QFileDialog,QInputDialog,QMessageBox)
from PySide6.QtCore import Qt,QTimer,QRectF,QPointF,QUrl
from PySide6.QtGui import QImage,QPainter,QColor,QPen,QDesktopServices,QOpenGLContext
try:
    from PySide6.QtOpenGLWidgets import QOpenGLWidget
except ImportError:
    QOpenGLWidget=None
from PIL import Image,ImageOps
from PIL.PngImagePlugin import PngInfo
import numpy as np
import instrument as eng
import gold,molecule
from tutu_ui import Tutu
from collections import Counter

ROOT=Path(sys.executable).parent if getattr(sys,'frozen',False) else Path(__file__).resolve().parent.parent
MAG=gold.MAG
from console_ui import Console,STYLE
def layout(host,h=False):
    box=(QHBoxLayout if h else QVBoxLayout)()
    box.setContentsMargins(0,0,0,0);box.setSpacing(3)
    if isinstance(host,QWidget):host.setLayout(box)
    else:host.addLayout(box)
    return box

def label(box,text='',kind=''):
    w=QLabel(text);w.setObjectName(kind);w.setTextFormat(Qt.PlainText)
    box.addWidget(w);return w

def button(box,text,slot,kind=''):
    w=QPushButton(text);w.setObjectName(kind);w.clicked.connect(slot);box.addWidget(w);return w

def combo(box,items):
    w=QComboBox();w.addItems(items);box.addWidget(w);return w

def dial(box,title,start,end,value,suffix=''):
    c=layout(box);name=label(c,title);name.setAlignment(Qt.AlignCenter)
    d=QDial();d.setRange(start,end);d.setValue(value);d.setNotchesVisible(True)
    d.setFixedSize(64,64);c.addWidget(d,0,Qt.AlignCenter)
    v=label(c,'','value');v.setAlignment(Qt.AlignCenter)
    def update(n):v.setText(f'{n}{suffix}')
    update(value);d.valueChanged.connect(update)
    return d

def viewport(base):
    class View(base):
        def __init__(self,desk):
            super().__init__()
            self.desk=desk;self.anchor=None;self.setMinimumSize(260,235);self.setMouseTracking(True)
            self.setCursor(Qt.CrossCursor)
        def square(self):
            n=min(self.width(),self.height())*self.desk.zoomfactor
            return QRectF((self.width()-n)/2,(self.height()-n)/2,n,n)
        def point(self,e):
            r=self.square()
            return np.clip([(e.position().x()-r.x())*512/r.width(),(e.position().y()-r.y())*512/r.height()],0,511)
        def mousePressEvent(self,e):
            if not self.square().contains(e.position()):return
            self.anchor=self.point(e)
            self.measure=bool(e.modifiers()&Qt.ShiftModifier) or self.desk.tool not in ('Hand','Pointer')
            self.desk.shape='Line' if e.modifiers()&Qt.ShiftModifier else self.desk.tool
            self.start=self.desk.xy.copy()
        def mouseReleaseEvent(self,e):
            self.mouseMoveEvent(e);self.anchor=None
        def mouseMoveEvent(self,e):
            d=self.desk
            if d.frame is not None and self.square().contains(e.position()):
                x,y=map(int,self.point(e));v=d.frame[y,x]
                d.cursorinfo.setText(f'X {x}   Y {y}    Intensity {int(v if d.frame.ndim==2 else v[1])}')
            if self.anchor is None or d.frame is None:return
            pt=self.point(e)
            if self.measure:
                d.line=[*self.anchor,*pt];self.update()
            elif d.tool=="Hand" and not d.locked and not d.fft.isChecked():
                d.xy=self.start+(self.anchor-pt)*d.pitch;d.line=None
        def wheelEvent(self,e):
            d=self.desk
            if d.locked:return
            n=1 if e.angleDelta().y()>0 else -1
            if e.modifiers()&Qt.ControlModifier:d.focus.setValue(d.focus.value()+n)
            else:d.zoom(n)
        def draw(self):
            d=self.desk;p=QPainter(self)
            p.fillRect(self.rect(),QColor('#333333'))
            r=self.square();p.translate(r.topLeft());p.scale(r.width()/512,r.height()/512)
            p.setRenderHint(QPainter.Antialiasing)
            if d.frame is None:
                p.setPen(QPen(QColor('#24404a'),2));p.drawEllipse(12,12,488,488)
                p.setPen(QColor('#86a6b7'));p.drawText(QRectF(0,0,512,512),Qt.AlignCenter,'STADEL   /   TEM     •     '+d.state())
            else:
                a=np.ascontiguousarray(d.lut[d.frame])
                kind=QImage.Format_RGB888 if a.ndim==3 else QImage.Format_Grayscale8
                p.drawImage(0,0,QImage(a.data,512,512,a.strides[0],kind))
                p.setPen(QPen(QColor(100,230,244,190),.85))
                if d.overlay['Cross'].isChecked():
                    p.drawLine(0,256,512,256);p.drawLine(256,0,256,512)
                if d.overlay['Circle'].isChecked():p.drawEllipse(64,64,384,384)
                if d.overlay['Square'].isChecked():p.drawRect(64,64,384,384)
                if d.overlay['Grid'].isChecked():
                    for k in range(64,512,64):p.drawLine(0,k,512,k);p.drawLine(k,0,k,512)
                if d.barbutton.isChecked():
                    length=min((v*10.**i for v in (1,2,5) for i in range(-12,13)),key=lambda x:abs(x/d.scale*d.zoomfactor-90))
                    p.save();p.resetTransform()
                    box=self.square().intersected(QRectF(self.rect()))
                    x=box.right()-12;y=box.bottom()-18
                    pixels=length/d.scale*r.width()/512
                    text=f'{length:g} {d.unit}'
                    w=p.fontMetrics().horizontalAdvance(text)
                    p.fillRect(QRectF(x-w-pixels-21,y-13,pixels+w+27,25),QColor(0,0,0,140))
                    p.setPen(QPen(Qt.white,1.5));p.drawRect(QRectF(x-w-pixels-10,y-3,pixels,6))
                    p.drawText(QPointF(x-w,y+4),text);p.restore()
                if d.line:
                    x,y,u,v=d.line;p.setPen(QPen(QColor('#ffca44'),2))
                    box=QRectF(QPointF(x,y),QPointF(u,v)).normalized()
                    if d.shape=='Ellipse':p.drawEllipse(box)
                    elif d.shape=='Rectangle':p.drawRect(box)
                    else:
                        p.drawLine(QPointF(x,y),QPointF(u,v))
                        if d.shape=='Arrow':
                            for offset in (-.45,.45):
                                t=math.atan2(v-y,u-x)+offset
                                p.drawLine(QPointF(u,v),QPointF(u-14*math.cos(t),v-14*math.sin(t)))
            p.end()
    if QOpenGLWidget is not None and base is QOpenGLWidget:View.paintGL=View.draw
    else:View.paintEvent=lambda self,event:self.draw()
    return View

class Desk(QMainWindow,Console):
    def __init__(self,gl=True):
        super().__init__();self.setWindowTitle('STADEL 3.0   •   TEM Laboratuvarı')
        self.resize(1320,760)
        self.pool=ThreadPoolExecutor(1);self.job=None;self.frame=None
        self.line=None;self.xy=np.zeros(2);self.locked=False
        self.timer=QTimer(self);self.timer.timeout.connect(self.tick)
        host=QWidget();self.setCentralWidget(host);page=layout(host);page.setContentsMargins(5,3,5,3)
        self.setup_console(page,viewport(QOpenGLWidget if gl else QWidget),MAG,layout,label,button,combo)
        self.reset(eng.gold_sample());self.timer.start(42)

    def tutu(self):
        dialog=Tutu(self)
        if self.frozen:
            dialog.transfer(self.frame,dict(self.meta,line_px=self.line,annotation=self.shape))
        dialog.show()
    def classic(self):
        self.tutu()
    def load(self):
        path,_=QFileDialog.getOpenFileName(self,'Numune seç',str(ROOT/'examples'),'Tüm dosyalar (*);;Yapı (*.pdb *.sdf *.mol2 *.xyz *.mol *.cif);;Görüntü (*.png *.jpg *.tif *.bmp)')
        if not path:return
        p=Path(path)
        try:
            if p.suffix.lower() in ('.png','.jpg','.jpeg','.tif','.tiff','.webp','.bmp'):
                with Image.open(p) as src:
                    rgba=ImageOps.exif_transpose(src).convert('RGBA')
                    im=Image.alpha_composite(Image.new('RGBA',rgba.size,(230,230,230,255)),rgba).convert('L')
                pixel,ok=QInputDialog.getDouble(self,'Ölçek','nm / piksel',1,.000001,10000,6)
                if not ok:return
                s=dict(type='L',data=im,pixel=pixel,span=max(im.size)*pixel*50000,name=p.name)
            else:
                fmt,parts=molecule.records(p);i=1
                if len(parts)>1:
                    i,ok=QInputDialog.getInt(self,'Yapı','Kayıt',1,1,len(parts))
                    if not ok:return
                data=molecule.sample(molecule.read_atoms(fmt,parts[i-1]),p.name)
                s=dict(type='XYZ',data=data,span=molecule.extent(data)*50000,name=p.name)
            self.reset(s)
        except Exception as e:QMessageBox.warning(self,'Numune açılamadı',str(e))
    def reset(self,sample):
        self.quick=False;self.shape='Line';self.digital(0);self.reset_lut()
        self.samplelabel.setText(sample['name']);self.samplelabel.setToolTip(sample['name'])
        for b in self.presets:b.setChecked(False)
        self.sample=sample;self.col=eng.Column()
        self.name.setText(self.name.fontMetrics().elidedText(sample['name'],Qt.ElideMiddle,220));self.name.setToolTip(sample['name'])
        self.index=0 if sample['type']=='Au' else MAG.index(40000)
        self.xy=np.zeros(2);self.pos=self.xy.copy();self.frame=self.line=None
        self.cache=self.filtered=None;self.generation=getattr(self,'generation',0)+1
        self.last=time.monotonic();self.next=0;self.locked=False;self.frozen=False
        self.fft.setChecked(False);self.result.clear()
        for d,v in zip([self.focus,self.ax,self.ay,self.tilt,self.turn,self.light,self.diameter],([0,0,0] if sample['type']=='XYZ' else [72,38,-24])+[0,0,90,92]):d.setValue(v)
        self.refresh();self.monitor();self.view.update()

    def clear(self):self.line=None;self.view.update()
    def center(self):
        if not self.locked:self.xy[:]=0;self.clear()
    def invalidate(self):
        self.frame=None;self.line=None;self.next=0;self.monitor();self.view.update()
    def camera(self):
        if self.col.phase!=6 or self.locked:return
        self.col.camera=not self.col.camera
        if not self.col.camera:self.fft.setChecked(False)
        self.invalidate()
    def advance(self):
        if self.locked:return
        self.col.advance();self.invalidate();self.refresh()
    def zoom(self,n):
        if self.locked or self.fft.isChecked():return
        self.index=max(0,min(len(MAG)-1,self.index+n));self.invalidate()
    @property
    def pitch(self):return self.sample['span']/MAG[self.index]/512
    def state(self):
        return ['Tutucu dışarıda','Tutucu takıldı','Vakum oluşuyor','Vakum hazır','Akım yükseliyor','Demet kapalı','Demet açık'][self.col.phase]
    def key(self):
        return (self.generation,MAG[self.index],*self.pos,self.tilt.value(),self.turn.value())
    def settings(self):
        return (self.focus.value(),self.ax.value(),self.ay.value(),self.fft.isChecked())
    def refresh(self):
        c=self.col;n=c.phase
        for w in self.controls:w.setEnabled(not self.locked)
        for w in (self.loadbtn,self.goldbtn,self.pick):w.setEnabled(n==0)
        self.eject.setEnabled(0<n<6 and not self.locked and not self.quick)
        for w in (self.tilt,self.turn):w.setEnabled(self.sample['type']=='XYZ' and not self.locked)
        self.action.setText(['Tutucuyu tak','Vakumu başlat','Pompalanıyor…','Akımı başlat','Kararlı hâle geliyor…','Demeti aç','Demeti kes'][n])
        self.action.setEnabled(n not in (2,4) and not self.locked and not self.quick)
        self.status.setText(self.state())
        self.progress.setValue(int(100*(min(1,c.elapsed/5) if n==2 else c.stability if n==4 else float(n>=3))))
        self.pressure.setText(f'P   {c.pressure:.2e} bağıl\nI   {100*c.stability:5.1f} %     D {c.dose:.1f}')
        self.coord.setText(f'X {self.pos[0]:+.5g} nm\nY {self.pos[1]:+.5g} nm')
        self.zoomtext.setText(f'{MAG[self.index]:,} ×'.replace(',','.'))
        self.cam.setEnabled(n==6 and not self.locked);self.cam.setText('Fosfor' if c.camera else 'Kamera')
        self.fft.setEnabled(c.camera and not self.locked)
        self.savebtn.setEnabled(self.frozen)
        self.sendbtn.setEnabled(self.frozen)
        self.record.setEnabled(c.camera and self.frame is not None and self.cache==self.key() and np.array_equal(self.pos,self.xy))
        self.live.setChecked(self.quick or (c.camera and not self.locked))
        self.live.setEnabled(not self.locked or self.frozen)
        self.live.setText('İptal' if self.quick else 'Live')
        self.record.setText('Devam' if self.frozen else 'Durdur' if self.locked else 'Capture')
        self.record.setCheckable(True);self.record.setChecked(self.locked)
        mode='ALAN FFT' if self.fft.isChecked() else 'KAMERA' if c.camera else 'FOSFOR'
        state='SABİT' if self.frozen else 'POZLANIYOR' if self.locked else 'CANLI' if n==6 else 'BEKLEME'
        self.title.setText(f"  {self.sample['name']}    /    ×{MAG[self.index]}     •     {mode}    /    {state}")
        for b in self.presets:b.setEnabled(not self.locked)
        text='Shift + sürükle   •   mesafe ölç'
        if self.line:
            x,y,u,v=self.line;text=f'Ölçüm   {math.hypot(x-u,y-v)*self.scale:.5g} {self.unit}'
        if self.line and self.shape in ('Rectangle','Ellipse'):
            text=f'{abs(x-u)*self.scale:.4g} × {abs(y-v)*self.scale:.4g} {self.unit}'
        self.readout.setText(text)
        hint=['Au / C hazır. Kendi dosyanı da seçebilirsin. Tutucuyu takarak başla.',
              'Vakumu başlat. Sanal basınç göstergesini izle.',
              'Vakumun kararlı hâle gelmesini bekle.',
              'Akımı başlat ve yükselişi izle.',
              'Akım kararlı hâle gelince demet açılabilir.',
              'Demeti aç. Fosfor ekranda numuneyi ara.',
              'Tekerlekle büyüt ve sürükleyerek alanı ortala.'][n]
        if n==6:
            if self.frozen:hint='Shift ile sürükleyerek ölç. PNG kaydet veya canlı görüntüye dön.'
            elif self.locked:hint='Kareler ortalanıyor. Durdur ile mevcut kareleri sabitle.'
            elif self.fft.isChecked():hint='Merkezdeki dairenin Fourier güç spektrumu. Deneysel kırınım değildir.'
            elif self.sample['type']=='Au' and MAG[self.index]<40000:hint='Aydınlık bir ızgara gözünü merkeze sürükle. Tekerlekle 40.000× ve üzerine çık.'
            elif max(abs(v) for v in self.settings()[:3])>5:hint='FOCUS ve STIG X/Y ile kenarları netleştir. Eğitim için sıfıra yaklaş. Ctrl + tekerlek ince odak.'
            elif not c.camera:hint='Kamera düğmesiyle gri tonlu canlı görüntüye geç.'
            else:hint='Pozlama ve kare sayısını seç. Capture ile integrasyonu başlat.'
        if self.mode.currentIndex():hint='Tabla • sürükle     Büyütme • tekerlek     Odak • Ctrl + tekerlek'
        self.guide.setText(hint)

    def capture(self):
        if self.frozen:
            self.locked=self.frozen=False;self.result.clear();self.invalidate()
        elif self.locked:
            if self.count:self.finish()
            else:self.locked=False;self.result.clear()
        elif self.frame is not None and self.col.camera and self.key()==self.cache:
            self.locked=True;self.count=0;self.total=np.zeros((512,512),'f')
            self.target=int(self.frames.currentText().split()[0]);self.next=time.monotonic()+self.ms/1000
            self.result.setText(f'0 / {self.target} kare')
        self.refresh()
    @property
    def ms(self):return int(self.exp.currentText().split()[0])
    def finish(self):
        self.frozen=True
        self.result.setText(f'{self.count} kare  ·  {self.ms*self.count} ms')
        self.meta=dict(simulation=True,sample_type=self.sample['type'],voltage_kV=120,
            atom_counts=dict(Counter(self.sample['data']['atoms'])) if self.sample['type']=='XYZ' else None,
            sample=self.sample['name'],frames=self.count,exposure_ms=self.ms,
            scale=self.scale,unit=self.unit,xy_nm=self.pos.tolist(),relative_dose=self.col.dose,
            magnification=MAG[self.index],tilt=[self.tilt.value(),self.turn.value()],
            focus_nm=self.focus.value(),stig=[self.ax.value(),self.ay.value()],fft=self.fft.isChecked(),
            intensity=self.light.value(),diameter=self.diameter.value())
    def export(self,path):
        info=PngInfo();info.add_text('STADEL',json.dumps(dict(self.meta,line_px=self.line,annotation=self.shape)))
        Image.fromarray(self.frame).save(path,format='PNG',pnginfo=info)
    def save(self):
        path,_=QFileDialog.getSaveFileName(self,'Ölçümü kaydet','STADEL.png','PNG (*.png)')
        if path:
            self.lastdir=Path(path).parent
            try:self.export(path)
            except OSError as e:QMessageBox.warning(self,'Kayıt',str(e))

    def tick(self):
        now=time.monotonic();dt=now-self.last;self.last=now
        c=self.col;c.step(dt,self.light.value())
        if self.quick:self.continue_live()
        if c.phase==6 and not self.frozen:
            try:self.render_frame(now,dt)
            except Exception as e:
                self.job=None;self.locked=False;c.advance();self.invalidate()
                QMessageBox.warning(self,'Görüntü',str(e))
        self.refresh();self.monitor();self.view.update()

    def render_frame(self,now,dt):
        just_received=False
        if self.job:
            if not self.job.done():return
            job,self.job=self.job,None
            if self.pending==self.key():
                self.field=job.result();self.cache=self.pending;self.filtered=None;self.next=0;just_received=True
        if not self.locked and not just_received:
            self.pos+=(self.xy-self.pos)*(1-math.exp(-dt*14))
            if np.linalg.norm(self.xy-self.pos)<self.pitch*.45:self.pos=self.xy.copy()
        if self.cache!=self.key():
            self.pending=self.key()
            self.job=self.pool.submit(eng.project,self.sample,*self.pending[1:]);return
        if now<self.next:return
        if self.filtered!=self.settings():
            self.image=eng.optics(self.field,*self.settings(),pitch=self.pitch);self.filtered=self.settings()
        fft=self.fft.isChecked()
        self.scale=1/(512*self.pitch) if fft else self.pitch
        self.unit='nm⁻¹' if fft else 'nm'
        ms=self.ms if self.col.camera else 40
        self.next=now+ms/1000
        drift=(.6*math.sin(now*.9),.45*math.cos(now*1.3))
        a=eng.expose(self.image,self.light.value(),self.diameter.value(),ms,drift,fft)
        if self.locked:
            self.total+=a;self.count+=1;a=self.total/self.count
            self.result.setText(f'{self.count} / {self.target} kare')
            if self.count>=self.target:self.finish()
        if not self.col.camera:
            a[eng.radius>254]=0;a=np.stack([a*.38,a,a*.63],axis=2)
        self.frame=np.ascontiguousarray(a,dtype='uint8')

    def closeEvent(self,event):
        self.timer.stop();self.pool.shutdown(wait=False,cancel_futures=True);event.accept()

def main(argv=None):
    argv=list(sys.argv if argv is None else argv)
    app=QApplication(argv);app.setStyle('Fusion');app.setStyleSheet(STYLE)
    if '--tutu' in argv or Path(sys.executable).stem.lower()=='stadel tutu':
        dialog=Tutu()
        images=[v for v in argv[1:] if v.lower().endswith('.png')]
        if images:
            from tutu_engine import read_png
            try:dialog.transfer(*read_png(images[0]))
            except Exception as e:QMessageBox.warning(None,'STADEL tutu',str(e))
        dialog.show();return app.exec()
    gl=False
    if QOpenGLWidget is not None and '--cpu' not in argv:
        context=QOpenGLContext()
        gl=context.create() and context.format().majorVersion()>=3
    desk=Desk(gl)
    if '--self-test' in argv:
        desk.timer.stop()
        for _ in range(2):desk.advance()
        desk.col.step(6,90);desk.advance();desk.col.step(4,90);desk.advance();desk.camera()
        desk.tick();desk.job.result(timeout=15);desk.tick()
        assert desk.frame.shape==(512,512)
        desk.frames.setCurrentIndex(0);desk.capture();desk.next=0;desk.tick()
        assert desk.frozen and desk.meta['frames']==1
        assert desk.minimumSizeHint().height()<=740
        desk.close()
        return 0
    desk.showMaximized()
    return app.exec()

if __name__=='__main__':
    sys.exit(main())

