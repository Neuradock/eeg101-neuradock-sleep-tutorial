"""Render English waveform figures from the archived Night 5 teaching windows."""

import json
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
from scipy.signal import butter, sosfiltfilt


FOCUS = {246: (14.44, 15.45), 274: (24.47, 25.62)}
PSG_COLOR = '#285478'
DEVICE_COLOR = '#08776d'
ORIGINAL_COLOR = '#946387'
EYE_COLOR = '#997341'


def bandpass(samples, low, high):
    return sosfiltfilt(butter(3, (low, high), fs=100, btype='bandpass', output='sos'), samples)


def case_tracks(epoch, psg, nd, gain):
    def eeg(channel, label):
        return label, [(psg[f'EEG {channel}'], None, PSG_COLOR)]

    def band(trace, label, low, high):
        return label, [(bandpass(trace, low, high), None, PSG_COLOR)]

    if epoch == 172:
        tracks = [eeg('O2-A1', 'PSG O2−A1 occipital EEG'),
                  band(psg['EEG O2-A1'], 'PSG O2−A1 alpha (8–12 Hz)', 8, 12),
                  eeg('C4-A1', 'PSG C4−A1 central EEG'),
                  ('PSG left and right EOG', [(psg['EOG LOC-A2'], 'LOC', PSG_COLOR),
                                              (psg['EOG ROC-A2'], 'ROC', EYE_COLOR)])]
    elif epoch == 224:
        tracks = [eeg('C4-A1', 'PSG C4−A1 central EEG'),
                  band(psg['EEG C4-A1'], 'PSG C4−A1 sigma (11–16 Hz)', 11, 16),
                  eeg('F4-A1', 'PSG F4−A1 frontal EEG')]
    elif epoch == 274:
        tracks = [eeg('F4-A1', 'PSG F4−A1 frontal EEG'), eeg('C4-A1', 'PSG C4−A1 central EEG')]
    else:
        bipolar = psg['EEG F3-A2'] - psg['EEG C3-A2']
        tracks = [('PSG F3−C3 EEG', [(bipolar, None, PSG_COLOR)]),
                  band(bipolar, 'PSG F3−C3 sigma (11–16 Hz)', 11, 16)]
    tracks.append(('NeuraDock half-difference', [(gain * nd, f'×{gain:g} input', DEVICE_COLOR),
                                                (nd, '×1 original', ORIGINAL_COLOR)]))
    return tracks


def render(path, case, grid, tracks, stages, context, gain):
    epoch = case['epoch_id']
    focal = FOCUS.get(epoch)
    windows = [(0, 30), (focal[0] - 1.4, focal[1] + 1.4)] if focal else [(0, 30)]
    within = (grid >= 0) & (grid < 30)
    time = grid[within]
    fig, axes = plt.subplots(len(tracks), len(windows), squeeze=False,
                             figsize=(11.6, 2 + len(tracks) * 1.16))
    fig.subplots_adjust(left=.111, right=.977, bottom=.15, top=.79, hspace=.62, wspace=.22)
    fig.text(.08, .972, f'Epoch {epoch} · {case["title"]}', fontsize=21, weight='bold',
             color='#19374d', va='top')
    fig.text(.08, .894, f'PSG report {stages.psg_ref}    RF {stages.rf}    YASA ×{gain:g} {stages.yasa}',
             fontsize=12, color=DEVICE_COLOR, weight='bold')
    fig.text(.08, .847, f'Adjacent PSG report stages  {context}', fontsize=9.8, color='#4c6578')
    for row_index, (name, traces) in enumerate(tracks):
        is_device = row_index == len(tracks) - 1
        for column, limits in enumerate(windows):
            ax = axes[row_index, column]
            selected = (time >= limits[0]) & (time <= limits[1])
            if focal:
                ax.axvspan(*focal, color='#f4dc9b', linewidth=0, alpha=.6)
            for values, label, color in traces:
                ax.plot(time[selected], values[within][selected], label=label, color=color, lw=.88)
            ax.axhline(0, color='#bfcad3', lw=.55, zorder=0)
            ax.set_xlim(limits)
            ax.yaxis.set_major_locator(MaxNLocator(nbins=3))
            ax.tick_params(labelsize=9, length=2, color='#9eacb7')
            ax.grid(axis='x', color='#e2e8ed', linewidth=.55)
            ax.spines[['top', 'right']].set_visible(False)
            ax.spines[['bottom', 'left']].set_color('#b5c3ce')
            if column == 0:
                ax.set_title(name, loc='left', fontsize=10.6, pad=3, color='#19374d', weight='bold')
                ax.set_ylabel('Nominal µV' if is_device else 'µV', fontsize=9)
                if len(traces) > 1:
                    ax.legend(loc='lower right', bbox_to_anchor=(1, 1), ncols=2, fontsize=8.4, frameon=False)
            elif row_index == 0:
                ax.set_title('Detail of the highlighted interval', loc='left', fontsize=10.3,
                             pad=3, color='#19374d', weight='bold')
            if is_device:
                ax.set_xlabel('Seconds in epoch', fontsize=9.5)
            else:
                ax.tick_params(labelbottom=False)
    note = f'PSG uses EDF calibration. The device trace is shown before YASA filtering. ×{gain:g} is software scaling.'
    if focal:
        note += ' The detail column has independent vertical axes.'
    fig.text(.08, .043, note, fontsize=9, color='#4c6578')
    fig.savefig(path, dpi=175, facecolor='white')
    plt.close(fig)


def write_guided_cases(data, predictions, waveform, gain, output):
    cases = json.loads((data / 'gain5_cases.json').read_text(encoding='utf-8'))['cases']
    frame = predictions.set_index('epoch_id')
    output.mkdir()
    with np.load(data / 'guided_case_psg.npz', allow_pickle=False) as replay:
        grid = replay['seconds']
        if not np.array_equal(grid, np.arange(-100, 3100) / 100):
            raise ValueError('Expected the 100 Hz teaching grid with one second of padding at each end')
        for case in cases:
            epoch = case['epoch_id']
            stage = frame.loc[epoch]
            if not stage.common or stage.recovery != 'original_replay_unchanged' or any(
                stage[key] for key in ('psg_ref_noise', 'nd_report_qbad_s', 'nd_report_onebad_s')
            ):
                raise ValueError(f'Unexpected replay quality for teaching case {epoch}')
            psg = {name.split('|', 1)[1]: replay[name] for name in replay.files if name.startswith(f'{epoch}|')}
            if any(values.shape != grid.shape or not np.isfinite(values).all() for values in psg.values()):
                raise ValueError(f'Invalid PSG excerpts for teaching case {epoch}')
            nd = np.zeros_like(grid, dtype=float)
            nd[(grid >= 0) & (grid < 30)] = waveform[epoch]
            tracks = case_tracks(epoch, psg, nd, gain)
            neighbors = frame.loc[epoch - 2:epoch + 2, 'psg_ref']
            context = ' / '.join(f'[{label}]' if index == epoch else label for index, label in neighbors.items())
            render(output / Path(case['plot']).name, case, grid, tracks, stage, context, gain)
