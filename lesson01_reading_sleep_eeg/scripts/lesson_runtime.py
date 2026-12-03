"""Replay the selected, aligned NeuraDock and PSG teaching excerpts."""
from pathlib import Path
import json
import hashlib
import numpy as np
from scipy import signal
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Polygon
from IPython.display import display, Markdown, HTML, FileLink
import plotly.graph_objects as go
from plotly.subplots import make_subplots

BASE = Path(__file__).resolve().parents[1]
MANIFEST = json.loads((BASE / 'data' / 'cases.json').read_text(encoding='utf-8'))
SAMPLE_FILE = BASE / 'data' / 'lesson01_samples.npz'
if hashlib.sha256(SAMPLE_FILE.read_bytes()).hexdigest() != MANIFEST['samples_sha256']:
    raise ValueError('Teaching excerpt checksum mismatch. Get a fresh copy of the repository.')
DATA = np.load(SAMPLE_FILE, allow_pickle=False)
CASES = {c['id']: c for c in MANIFEST['cases']}
EXPORTS = BASE / 'outputs'
EXPORTS.mkdir(exist_ok=True)
PLOTLY_EMBEDDED = False
plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})
print(f'Loaded {len(CASES)} recorded examples. PSG is sampled at 200 Hz and NeuraDock at 250 Hz. All cases use the shared alignment.')

def filtered(x, fs, band=(0.3, 30), times=None):
    """Filter real contiguous sections independently; do not fill missing samples."""
    x = np.asarray(x, float)
    out = np.full_like(x, np.nan)
    if times is None:
        split = []
    else:
        split = np.flatnonzero((np.diff(times) <= 0) | (np.diff(times) > 0.04)) + 1
    edges = np.r_[0, split, x.shape[-1]]
    sos = signal.butter(3, band, btype='bandpass', fs=fs, output='sos')
    for lo, hi in zip(edges[:-1], edges[1:]):
        if hi - lo > 6 * fs:
            out[..., lo:hi] = signal.sosfiltfilt(sos, x[..., lo:hi], axis=-1)
    return out

def prepared(case_id, band=(0.3, 30)):
    c = CASES[case_id]
    p = DATA[case_id + '_psg']
    n = DATA[case_id + '_nd']
    tp = DATA[case_id + '_psg_t'] - c['center_s']
    tn = DATA[case_id + '_nd_t'] - c['center_s']
    p = filtered(p, 200, band, tp)
    n = filtered(n, 250, band, tn)
    # PSG F4 and C4 have the same A1 reference, which cancels by subtraction.
    # C is only the report's algebraic channel name, not a verified scalp site.
    rows = [
        ('PSG F4-A1', tp, p[0], '#24334a'),
        ('PSG F4-C4', tp, p[0]-p[2], '#24334a'),
        ('ND CH1', tn, n[0], '#176cbd'),
        ('ND -CH2', tn, -n[1], '#176cbd'),
        ('ND C=(CH1-CH2)/2', tn, (n[0]-n[1])/2, '#176cbd'),
    ]
    return c, rows

def static_case(case_id, show=True, reveal=True):
    c, rows = prepared(case_id)
    detail = c['detail_s']
    fig, axes = plt.subplots(5, 2, figsize=(13, 8), sharex='col', constrained_layout=True)
    for r, (label, t, y, color) in enumerate(rows):
        for col, lim in enumerate([(-15, 15), detail]):
            ax = axes[r, col]
            keep = (t >= lim[0]-0.1) & (t <= lim[1]+0.1)
            ax.plot(t[keep], y[keep], color=color, lw=.8)
            ax.axvspan(*c['focus_s'], color='#ffcd67', alpha=.22)
            ax.set_xlim(*lim)
            ax.grid(alpha=.18)
            if col == 0:
                ax.set_ylabel(label + ('\n(report uV, uncal.)' if label.startswith('ND ') else '\n(uV)'))
            if r == 0:
                ax.set_title('30-second context' if col == 0 else 'Detail: shared time axis')
            if r == 4:
                ax.set_xlabel('Seconds from teaching landmark')
    caption = f"{case_id} | {c['name_en']}" if reveal else 'What happens in the shaded interval?'
    fig.suptitle(caption + ' | 0.3-30 Hz | Native samples, independent vertical scales', fontsize=12)
    name = f'{case_id}.png' if reveal else f'{case_id}_question.png'
    fig.savefig(EXPORTS / name, dpi=140)
    if show:
        display(fig)
    plt.close(fig)
    return fig

def interactive_case(case_id, band=(0.3, 30), inline=True):
    global PLOTLY_EMBEDDED
    c, rows = prepared(case_id, band)
    titles = [x[0] + (' · reported µV (uncalibrated)' if x[0].startswith('ND ') else ' · uV') for x in rows]
    fig = make_subplots(rows=5, cols=1, shared_xaxes=True, vertical_spacing=.045, subplot_titles=titles)
    for r, (label, t, y, color) in enumerate(rows, start=1):
        keep = (t >= -15) & (t <= 15)
        tx = t[keep]
        unit = 'reported µV (uncalibrated)' if label.startswith('ND ') else 'uV'
        fig.add_trace(go.Scatter(x=tx.tolist(), y=y[keep].tolist(), mode='lines',
                      line=dict(color=color, width=1), name=label,
                      hovertemplate='%{x:.3f} s<br>%{y:.2f} '+unit+'<extra>'+label+'</extra>'), row=r,col=1)
        fig.add_vrect(x0=c['focus_s'][0], x1=c['focus_s'][1], fillcolor='#ffcd67', opacity=.18,
                      line_width=0, row=r, col=1)
        fig.update_yaxes(title_text='reported µV' if label.startswith('ND ') else 'uV', row=r, col=1)
    fig.update_xaxes(range=c['detail_s'], showgrid=True, gridcolor='#e9eef5')
    fig.update_xaxes(title_text='Seconds from the teaching landmark', rangeslider=dict(visible=True, thickness=.055, range=[-15,15]), row=5,col=1)
    fig.update_layout(height=950, template='plotly_white', showlegend=False, dragmode='zoom',
        title=dict(text=f"{c['name']} · PSG × NeuraDock · {band[0]}–{band[1]} Hz",x=.02),
        margin=dict(t=120,b=85,l=75,r=25), font=dict(family='Arial, sans-serif'),
        updatemenus=[dict(type='buttons',direction='right',x=1,y=1.13,xanchor='right',buttons=[
            dict(label='30-second context',method='relayout',args=[{'xaxis5.range':[-15,15]}]),
            dict(label='Event detail',method='relayout',args=[{'xaxis5.range':c['detail_s']}])])],
        annotations=list(fig.layout.annotations)+[dict(x=0,y=-.12,xref='paper',yref='paper',showarrow=False,
        text='Shared time axis and independent amplitude scales. Shading marks the observation interval.')])
    slug = case_id + ('_band' if band != (0.3,30) else '')
    output = EXPORTS / (slug + '.html')
    fig.write_html(output, include_plotlyjs='directory', full_html=True,
                   config={'scrollZoom': True, 'displaylogo': False})
    if inline:
        # Publish standard MIME directly, without requiring nbformat at runtime.
        html = fig.to_html(include_plotlyjs=not PLOTLY_EMBEDDED, full_html=False,
                           config={'scrollZoom':True,'displaylogo':False})
        display({'application/vnd.plotly.v1+json':json.loads(fig.to_json()), 'text/html':html}, raw=True)
        PLOTLY_EMBEDDED = True
    display(Markdown('Drag to zoom, hover for values, and double-click an axis to reset it. Open the standalone browser version below.'))
    display(FileLink(str(output.relative_to(Path.cwd())) if output.is_relative_to(Path.cwd()) else str(output)))
    return fig

def show_case(case_id):
    c = CASES[case_id]
    display(Markdown(f"**{c['name']} | Case `{case_id}`**\n\n{c['observation']}"))
    static_case(case_id)
    interactive_case(case_id)

def spindle_check(case_id='spindle'):
    c, rows = prepared(case_id)
    result = []
    for idx, fs in [(1,200),(4,250)]:
        label,t,y,_ = rows[idx]
        k=(t>=c['focus_s'][0])&(t<=c['focus_s'][1])&np.isfinite(y)
        yy=y[k]
        if len(yy)<int(.5*fs):
            continue
        f,p=signal.periodogram(yy,fs=fs,window='hann',detrend='constant',nfft=8*fs)
        valid=(f>=11)&(f<=16)
        peak=float(f[valid][np.argmax(p[valid])])
        result.append((label,peak, len(yy)/fs, fs/len(yy)))
    print('Sigma-band spectral peaks within the marked interval, for visual interpretation:')
    for label,peak,duration,resolution in result:
        print(f'{label}: {peak:.1f} Hz | Interval {duration:.2f} s | Native frequency resolution about {resolution:.2f} Hz')
    print('Zero-padding only adds points to the frequency grid. Check broadband shape and timing alongside any similarity in peak frequencies.')

def montage():
    fig,ax=plt.subplots(figsize=(8,5))
    ax.add_patch(Circle((0,0),1,fill=False,lw=2,color='#24334a'))
    ax.add_patch(Polygon([(-.12,.99),(0,1.15),(.12,.99)],closed=False,fill=False,lw=2))
    positions={'F3':(-.38,.48),'F4':(.38,.48),'C3':(-.42,0),'C4':(.42,0),'O1':(-.28,-.72),'O2':(.28,-.72),'A1':(-1.12,-.2),'A2':(1.12,-.2)}
    for name,(x,y) in positions.items():
        ax.plot(x,y,'o',color='#176cbd',ms=10); ax.text(x,y-.12,name,ha='center')
    ax.text(0,1.3,'PSG electrode schematic (not measured coordinates)',ha='center')
    ax.text(1.7,.6,'This session: ND forehead recording\nCH1, CH2: exported indices 0, 1\nExact sites/reference: not provided\nC = (CH1 - CH2) / 2\nC is a derived name, not a scalp site',va='top',linespacing=1.8)
    ax.set_xlim(-1.5,4); ax.set_ylim(-1.4,1.5); ax.set_aspect('equal'); ax.axis('off')
    display(fig); plt.close(fig)
