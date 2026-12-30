"""STADEL microscope desktop and display-only LUT."""
import time
import numpy as np
from PySide6.QtWidgets import (QWidget,QLabel,QHBoxLayout,QVBoxLayout,QPushButton,QCheckBox,
    QSlider,QProgressBar,QSpinBox,QTabWidget,QFrame,QSizePolicy,QButtonGroup,QToolButton,QComboBox)
from PySide6.QtCore import Qt,QPointF,QRectF
from PySide6.QtGui import QPainter,QColor,QPen,QPolygonF,QFont,QIcon,QPixmap

STYLE="""
QWidget {background:#252526;color:#f0f0f0;font:9pt 'Segoe UI'}
QLabel {background:transparent;padding:1px}
QLabel#section {background:#0072bc;color:white;padding:2px 5px}
QLabel#caption {background:#303033;padding:3px 5px}
QLabel#value {color:#97ecff}
QLabel#stats {color:#77ed73}
QLabel#guide {color:#cee9f8}
QMenuBar,QMenu {background:#242424;padding:1px}
QMenuBar::item {padding:3px 8px}
QMenuBar::item:selected,QMenu::item:selected {background:#006dae}
QMenu::item {padding:5px 24px}
QFrame#ribbon {background:#353535;border-bottom:1px solid #111}
QFrame#group {background:#353535;border-right:1px solid #505050}
QPushButton {background:#585858;border:1px solid #616161;padding:3px 6px}
QPushButton:hover,QToolButton:hover {background:#365667;border:1px solid #268cd2}
QPushButton:checked,QPushButton#primary {background:#0a9616;border:1px solid #10a41b;color:white}
QPushButton:disabled,QComboBox:disabled,QSpinBox:disabled {background:#323232;color:#898989;border-color:#444}
QToolButton {background:#353535;border:1px solid transparent;padding:1px;font:8pt 'Segoe UI'}
QToolButton:checked {background:#184664;border:1px solid #0785c4}
QComboBox,QSpinBox {background:#191919;border:1px solid #676767;padding:2px 4px}
QProgressBar {border:0;background:#454545;max-height:5px}
QProgressBar::chunk {background:#12b836}
QTabWidget::pane {border:1px solid #424248}
QTabBar::tab {background:#2e2e31;border:1px solid #414147;padding:2px 7px}
QTabBar::tab:selected {background:#1c1c1c;color:#85d9ff}
QSlider::groove:horizontal {height:6px;background:#121212}
QSlider::handle:horizontal {background:#ccc;width:8px;margin:-4px 0}
QSlider::sub-page:horizontal {background:#0083c8}
"""
class Histogram(QWidget):
    def __init__(self,d):
        super().__init__();self.d=d;self.setMinimumHeight(60);self.setMaximumHeight(140)
        self.setSizePolicy(QSizePolicy.Expanding,QSizePolicy.Expanding)
    def paintEvent(self,e):
        p=QPainter(self);w=self.width()-2;h=self.height()-2
        p.fillRect(self.rect(),Qt.black);p.setPen(QColor('#909090'));p.drawRect(0,0,w+1,h+1)
        hist=self.d.hist
        if hist is not None:
            a=np.sqrt(hist);a*=h/max(1,a.max())
            pts=[QPointF(1,h+1)]+[QPointF(1+i*w/255,h+1-v) for i,v in enumerate(a)]+[QPointF(w+1,h+1)]
            p.setPen(Qt.NoPen);p.setBrush(QColor('#198ff5'));p.drawPolygon(QPolygonF(pts))
        p.setPen(QPen(QColor('#45ed32'),2))
        p.drawPolyline(QPolygonF([QPointF(1+i*w/255,1+h*(1-v/255)) for i,v in enumerate(self.d.lut)]));p.end()

def icon(glyph):
    pm=QPixmap(30,30);pm.fill(QColor('#181818'));p=QPainter(pm)
    p.fillRect(2,2,26,26,QColor('#404040'));p.setPen(QColor('white'))
    p.setFont(QFont('Segoe UI Symbol',15));p.drawText(pm.rect(),Qt.AlignCenter,glyph);p.end()
    return QIcon(pm)

class Console:
    def setup_console(self,page,view,mags,layout,label,button,combo):
        self.mags=mags;self.hist=None;self.lut=np.arange(256,dtype=np.uint8)
        self.latest=None;self.zoomfactor=1.;self.tool='Hand';self.overlay={};self.frames_seen=0;self.fps=0;self.since=time.monotonic()
        def row(box):return layout(box,True)
        def group(box,name):
            w=QFrame();w.setObjectName('group');box.addWidget(w)
            col=layout(w);col.setSpacing(0);col.setContentsMargins(4,2,4,1)
            a=row(col);a.setSpacing(1)
            label(col,name).setAlignment(Qt.AlignCenter)
            return a
        def tool(box,glyph,title,fn=None,check=False):
            b=QToolButton();b.setIcon(icon(glyph));b.setIconSize(b.icon().availableSizes()[0])
            b.setToolButtonStyle(Qt.ToolButtonTextUnderIcon);b.setText(title);b.setCheckable(check)
            if fn:b.clicked.connect(fn)
            box.addWidget(b);return b
        def pane(box,title):
            tabs=QTabWidget();tabs.setTabPosition(QTabWidget.South);box.addWidget(tabs)
            w=QWidget();tabs.addTab(w,title);v=layout(w);v.setSpacing(4);v.setContentsMargins(5,4,5,4)
            return v,tabs
        def head(box,t):label(box,'⊙  '+t,'section')
        def adjust(box,t,start,end,val,suffix=''):
            a=row(box);label(a,t);b=QSpinBox();b.setRange(start,end);b.setValue(val);b.setSuffix(suffix);a.addWidget(b,1)
            return b
        ribbon=QFrame();ribbon.setObjectName('ribbon');page.addWidget(ribbon);bar=layout(ribbon,True);bar.setSpacing(0)
        a=group(bar,'File')
        self.loadbtn=tool(a,'↥','Dosya aç',self.load)
        self.savebtn=tool(a,'▣','PNG',self.save)
        a=group(bar,'Guideline')
        for glyph,key in [('╋','Cross'),('⊕','Circle'),('▦','Grid'),('□','Square')]:
            self.overlay[key]=tool(a,glyph,key,self.view_update,True)
        a=group(bar,'Micron bar')
        self.barbutton=tool(a,'━','Scale',self.view_update,True);self.barbutton.setChecked(True)
        tool(a,'⌖','Reset',self.center)
        a=group(bar,'Annotation && Measurement')
        self.tools=QButtonGroup(self)
        for glyph,key in [('↖','Pointer'),('✋','Hand'),('╱','Line'),('↗','Arrow'),('○','Ellipse'),('▭','Rectangle')]:
            b=tool(a,glyph,key,lambda _,k=key:self.choose(k),True)
            self.tools.addButton(b);b.setChecked(key=='Hand')
        tool(a,'×','Clear',self.clear)
        a=group(bar,'Image Zoom')
        tool(a,'⊞','AutoZoom',lambda:self.digital(0))
        tool(a,'−','Out',lambda:self.digital(-1));tool(a,'+','In',lambda:self.digital(1))
        self.zlabel=label(a,'100%')
        bar.addStretch()
        main=row(page);page.setStretch(page.count()-1,1)
        l,self.lefttabs=pane(main,'LutMonitor')
        self.lefttabs.setMinimumWidth(217);self.lefttabs.setMaximumWidth(330)
        self.lefttabs.setSizePolicy(QSizePolicy.Ignored,QSizePolicy.Expanding)
        label(l,'LutMonitor','caption')
        self.auto=button(l,'◐   Auto Contrast / Brightness',self.auto_lut)
        self.auto.setStyleSheet('color:#35ff96;background:#20372e;padding:5px')
        a=row(l);self.invert=QCheckBox('Invert LUT');a.addWidget(self.invert)
        button(a,'Reset LUT',self.reset_lut)
        label(l,'Intensity Histogram and LUT')
        self.graph=Histogram(self);l.addWidget(self.graph,1)
        head(l,'Adjustment / Signal Indicator')
        self.levels=[]
        for t in ['Dark','Bright']:
            a=row(l);label(a,t).setFixedWidth(43)
            b=QSlider(Qt.Horizontal);b.setRange(0,255);b.setValue(len(self.levels)*255);a.addWidget(b,1)
            v=label(a,str(b.value()));v.setFixedWidth(30)
            b.valueChanged.connect(lambda n,v=v:v.setText(str(n)))
            b.valueChanged.connect(self.update_lut);self.levels.append(b)
        self.invert.toggled.connect(self.update_lut)
        head(l,'Intensity');self.stats=label(l,'Min  —    Avg  —    Max  —','stats')
        head(l,'Image Information');self.info=label(l,'512 × 512    •    uint8','stats')
        self.cursorinfo=label(l,'Position  —','value')
        l.addStretch()
        explorer=QWidget();self.lefttabs.addTab(explorer,'DataExplorer');ex=layout(explorer)
        label(ex,'DataExplorer','caption');self.name=label(ex);self.name.setWordWrap(True)
        button(ex,'Numune seç…',self.loadbtn.click);button(ex,'Au / C',lambda:self.goldbtn.click())
        button(ex,'Kayıt klasörü',self.open_results);ex.addStretch()
        mid=layout(main);mid.setSpacing(1);main.setStretch(0,15);main.setStretch(1,69)
        a=row(mid);label(a,' Live ','section');a.addStretch();self.readout=label(a,'','value')
        self.title=label(mid,'','section');self.title.setSizePolicy(QSizePolicy.Ignored,QSizePolicy.Preferred)
        self.view=view(self);mid.addWidget(self.view,1)
        r,self.righttabs=pane(main,'Camera');main.setStretch(2,16)
        self.righttabs.setMinimumWidth(230);self.righttabs.setMaximumWidth(350)
        self.righttabs.setSizePolicy(QSizePolicy.Ignored,QSizePolicy.Expanding)
        label(r,'Camera','caption');head(r,'Managed Camera Control')
        a=row(r);self.presets=[]
        for i,t in enumerate(['Search','Focus','Record']):
            b=button(a,t,lambda _,i=i:self.preset(i));b.setCheckable(True);self.presets.append(b)
        head(r,'Camera Control')
        label(r,'STADEL CMOS     •     512 × 512 px')
        a=row(r);label(a,'Exp. Time')
        self.exp=combo(a,['40 ms','100 ms','250 ms','500 ms']);self.exp.setCurrentIndex(1)
        self.frames=combo(a,['1 kare','4 kare','8 kare','16 kare','32 kare']);self.frames.setCurrentIndex(2)
        a=row(r);self.cam=button(a,'Kamera',self.camera)
        self.fft=button(a,'Alan FFT',self.invalidate);self.fft.setCheckable(True)
        a=row(r)
        self.live=button(a,'Live',self.start_live);self.live.setCheckable(True)
        self.record=button(a,'Capture',self.capture)
        self.record.setToolTip('Kareleri entegre et, ölçümü durdur veya canlıya dön')
        self.live.setToolTip('Tutucuyu tak, vakumu ve akımı hazırla, kamerayı aç')
        self.quick=False
        self.result=label(r,'','value')
        self.sendbtn=button(r,'STADEL tutu’ya aktar',self.tutu)
        self.sendbtn.setToolTip('Capture ile sabitlenen ham ölçümü aktar')
        head(r,'Specimen Holder')
        self.samplelabel=label(r);self.samplelabel.setSizePolicy(QSizePolicy.Ignored,QSizePolicy.Preferred)
        a=row(r);self.pick=button(a,'Dosya aç',self.loadbtn.click);self.goldbtn=button(a,'Au / C',lambda:self.reference())
        self.eject=button(r,'Tutucuyu çıkar',lambda:self.reset(self.sample))
        self.mode=combo(r,['Eğitim','Serbest kullanım']);r.addStretch()
        eds=QWidget();self.righttabs.addTab(eds,'EDS');ee=layout(eds)
        head(ee,'EDS');button(ee,'STADEL tutu aç',self.tutu);ee.addStretch()
        label(page,' TEM Control','caption')
        bottom=row(page)
        def column():
            c=layout(bottom);c.setSpacing(3);return c
        c=column();label(c,'Acc. Voltage     •     Operation')
        label(c,'120 kV     /     TEM','value')
        self.action=button(c,'Tutucuyu tak',self.advance,'primary')
        self.progress=QProgressBar();self.progress.setTextVisible(False);c.addWidget(self.progress)
        c=column();label(c,'Column');self.status=label(c,'','stats');self.pressure=label(c,'','value')
        c=column();label(c,'Mag / Cam Length')
        a=row(c);button(a,'−',lambda:self.zoom(-1))
        self.zoomtext=label(a,'','value');self.zoomtext.setAlignment(Qt.AlignCenter)
        button(a,'+',lambda:self.zoom(1));self.coord=label(c,'','value')
        c=column();self.tilt=adjust(c,'Tilt X',-70,70,0,'°');self.turn=adjust(c,'Tilt Y',-70,70,0,'°')
        c=column();self.light=adjust(c,'Intensity',5,170,90,'%');self.diameter=adjust(c,'Beam Ø',20,160,92,'%')
        c=column();self.focus=adjust(c,'Focus',-200,200,72,' nm')
        self.ax=adjust(c,'Stig X',-100,100,38);self.ay=adjust(c,'Stig Y',-100,100,-24)
        bottom.addStretch()
        a=row(page);label(a,' TEM Control  │','value');self.guide=label(a,'','guide');a.addStretch()
        self.controls=[self.tilt,self.turn,self.light,self.diameter,self.focus,self.ax,self.ay,self.fft,self.cam,self.exp,self.frames,self.action,self.eject,*self.presets]
        for title,items in [
            ('File',[('Dosya aç',self.loadbtn),('PNG kaydet',self.savebtn),('Kapat',self.close)]),
            ('STADEL tutu',[('Analiz penceresini aç',self.tutu),('Ölçümü aktar',self.sendbtn)]),
            ('Tutu Analiz',[('STADEL tutu aç',self.tutu)]),
            ('Image',[('Auto Contrast',self.auto),('Invert LUT',self.invert),('Reset LUT',self.reset_lut)]),
            ('Data',[('DataExplorer',lambda:self.lefttabs.setCurrentIndex(1)),('Kayıt klasörü',self.open_results)]),
            ('Tools',[('Ölçümü temizle',self.clear),('Merkeze dön',self.center)]),
            ('Worksheet',[('LutMonitor',lambda:self.lefttabs.setCurrentIndex(0)),('Camera',lambda:self.righttabs.setCurrentIndex(0))]),
            ('Display',[('AutoZoom',lambda:self.digital(0)),('Alan FFT',self.fft)]),
            ('My Setting',[('Eğitim',lambda:self.mode.setCurrentIndex(0)),('Serbest kullanım',lambda:self.mode.setCurrentIndex(1))])]:
            menu=self.menuBar().addMenu(title)
            for name,fn in items:
                action=menu.addAction(name)
                action.triggered.connect(fn.click if hasattr(fn,'click') else fn)
    def start_live(self):
        if self.frozen:self.capture()
        if self.locked:return
        if self.quick:self.quick=False;return
        self.quick=True
        self.continue_live()
    def continue_live(self):
        while self.quick and self.col.phase not in (2,4,6):self.advance()
        if self.quick and self.col.phase==6:
            self.quick=False
            if not self.col.camera:self.camera()
    def reference(self):
        import instrument
        self.reset(instrument.gold_sample())
    def open_results(self):
        from PySide6.QtGui import QDesktopServices
        from PySide6.QtCore import QUrl
        from pathlib import Path
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(getattr(self,'lastdir',Path.home()))))
    def preset(self,i):
        for j,b in enumerate(self.presets):b.setChecked(j==i)
        self.exp.setCurrentIndex([0,1,2][i]);self.frames.setCurrentIndex([0,0,2][i])
        if not self.col.camera and not self.quick:self.start_live()
    def choose(self,k):
        self.tool=k;self.clear()
        self.view.setCursor(Qt.OpenHandCursor if k=='Hand' else Qt.CrossCursor)
    def digital(self,n):
        self.zoomfactor=1 if not n else max(.5,min(4,self.zoomfactor*2**n))
        self.zlabel.setText(f'{self.zoomfactor:.0%}');self.view.update()
    def view_update(self):self.view.update()
    def reset_lut(self):
        self.invert.setChecked(False);self.levels[0].setValue(0);self.levels[1].setValue(255)
    def auto_lut(self):
        if self.frame is None:return
        a=self.frame
        if a.ndim==3:a=a[:,:,1]
        vals=a[a>1]
        if not vals.size:return
        lo,hi=np.percentile(vals,[1,99])
        self.levels[1].setValue(min(255,int(hi)+1));self.levels[0].setValue(min(254,int(lo)))
    def update_lut(self):
        lo,hi=[b.value() for b in self.levels]
        if hi<=lo:
            if self.sender()==self.levels[0]:
                self.levels[0].setValue(hi-1)
            else:self.levels[1].setValue(lo+1)
            return
        t=np.clip((np.arange(256)-lo)*255/(hi-lo),0,255).astype('uint8')
        self.lut=255-t if self.invert.isChecked() else t
        self.graph.update();self.view.update()
    def monitor(self):
        if self.latest is self.frame:return
        self.latest=self.frame
        if self.frame is None:
            self.hist=None;self.stats.setText('Min  —    Avg  —    Max  —')
            self.info.setText('512 × 512    •    uint8');self.cursorinfo.setText('Position  —')
        else:
            a=self.frame
            if a.ndim==3:a=a[:,:,1]
            self.hist=np.bincount(a.ravel(),minlength=256)
            self.frames_seen+=1;t=time.monotonic()
            if t-self.since>=1:
                self.fps=self.frames_seen/(t-self.since);self.frames_seen=0;self.since=t
            self.stats.setText(f'Min {a.min()}    Avg {a.mean():.1f}    Max {a.max()}')
            self.info.setText(f'512 × 512    •    uint8    •    {0 if self.frozen else self.fps:.1f} fps')
        self.graph.update()
