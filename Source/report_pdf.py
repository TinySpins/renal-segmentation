# Source/report_pdf.py
"""PDF QA report for kmeans-morph pipeline."""
from __future__ import print_function

import os
import textwrap
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import matplotlib.patches as mpatches


def _ensure_dir(path):
    d = os.path.dirname(path)
    if d:
        try:
            os.makedirs(d)
        except OSError:
            pass


def _wrap_log_lines(lines, max_chars):
    """Hard-wrap each log line to max_chars (continuation lines indented)."""
    out = []
    for ln in lines:
        if not ln.strip():
            out.append('')
            continue
        out.extend(textwrap.wrap(
            ln, width=max_chars, subsequent_indent='    ',
            break_long_words=True, break_on_hyphens=False))
    return out


def _fit_log_text(log_lines, fig_w_in, fig_h_in, left=0.04, right=0.02,
                  top=0.93, bottom=0.03, max_fs=7.0, min_fs=5.0):
    """
    Return (text, fontsize) for the monospace log page so the whole text
    stays inside the page. Shrinks the font first (max_fs -> min_fs); if it
    still does not fit, keeps the first third and the last two thirds of the
    lines and marks the omitted middle.
    """
    raw = '\n'.join(log_lines).split('\n') if log_lines else ['(no log lines)']
    avail_w = (1.0 - left - right) * fig_w_in * 72.0      # points
    avail_h = (top - bottom) * fig_h_in * 72.0
    fs = float(max_fs)
    while True:
        chars = max(20, int(avail_w / (0.62 * fs)))        # monospace advance
        lines = _wrap_log_lines(raw, chars)
        cap = int(avail_h / (1.25 * fs))                   # line height
        if len(lines) <= cap or fs <= min_fs:
            break
        fs = max(float(min_fs), fs - 0.5)
    if len(lines) > cap:
        n_keep = max(2, cap - 1)
        n_head = n_keep // 3
        n_tail = n_keep - n_head
        n_omit = len(lines) - n_head - n_tail
        lines = (lines[:n_head]
                 + ['... (%d lines omitted) ...' % n_omit]
                 + lines[-n_tail:])
    return '\n'.join(lines), fs


def _coronal_slab(vol3d, ap_index):
    """vol3d: (rows, cols, z). One coronal sheet at first-axis index."""
    sl = vol3d[ap_index, :, :]
    return np.rot90(sl, k=1)


def _kidney_ap_range(mask3d, pad=3):
    """AP indices with kidney present, plus pad; ordered back → front."""
    if mask3d is None or not np.any(mask3d):
        n = mask3d.shape[0] if mask3d is not None else 1
        mid = n // 2
        return list(range(max(0, mid - 2), min(n, mid + 3)))
    present = np.any(mask3d, axis=(1, 2))
    idxs = np.where(present)[0]
    if idxs.size == 0:
        return [mask3d.shape[0] // 2]
    a0, a1 = int(idxs.min()), int(idxs.max())
    a0 = max(0, a0 - pad)
    a1 = min(mask3d.shape[0] - 1, a1 + pad)
    # high → low AP as back → front (swap to range(a0, a1+1) if reversed)
    return list(range(a1, a0 - 1, -1))


def _grid_shape(n, max_cols=5):
    cols = min(max_cols, max(1, n))
    rows = int(np.ceil(float(n) / cols))
    return rows, cols


def _jet_label_color(val):
    """Color for tissue label val with vmin=2, vmax=7 on jet."""
    return plt.cm.jet((float(val) - 2.0) / 5.0)


def _draw_ap_label(ax, ap):
    """
    White vertical AP label, centered on the left side of the image.
    """
    ax.text(
        0.04, 0.5,
        'AP=%d' % ap,
        transform=ax.transAxes,
        color='white',
        fontsize=6,
        fontweight='bold',
        ha='center',
        va='center',
        rotation=90,
        clip_on=True,
        zorder=20,
    )


def _page_coronal_grid(fig, recon, ap_list, time_index, overlay_dict,
                       title, legend_items=None, max_cols=5):
    """
    Coronal thumbnails left→right, then down.
    Slice labels: white vertical text, left side, vertically centered.
    overlay_dict: name -> (mask3d, style)
      ('bool', cmap, alpha) or ('labels', vmin, vmax, cmap, alpha)
    """
    n = len(ap_list)
    nrows, ncols = _grid_shape(n, max_cols=max_cols)
    fig.set_size_inches(11.69, 8.27)

    has_leg = bool(legend_items)
    if has_leg:
        fig.subplots_adjust(
            left=0.02, right=0.98, top=0.92, bottom=0.14,
            wspace=0.04, hspace=0.06,
        )
    else:
        fig.subplots_adjust(
            left=0.02, right=0.98, top=0.92, bottom=0.03,
            wspace=0.04, hspace=0.06,
        )

    bg = recon[:, :, :, time_index]
    for i, ap in enumerate(ap_list):
        ax = fig.add_subplot(nrows, ncols, i + 1)
        img = _coronal_slab(bg, ap)
        ax.imshow(img, cmap='gray', interpolation='none', aspect='equal')
        if overlay_dict:
            for name, (mask, style) in overlay_dict.items():
                if mask is None:
                    continue
                if style[0] == 'bool':
                    m = _coronal_slab(mask.astype(np.float32), ap)
                    m[m == 0] = np.nan
                    ax.imshow(
                        m, cmap=style[1], alpha=style[2],
                        vmin=0.5, vmax=1.5, interpolation='none',
                        aspect='equal')
                elif style[0] == 'labels':
                    lab = _coronal_slab(mask.astype(np.float32), ap)
                    lab[lab == 0] = np.nan
                    ax.imshow(
                        lab, cmap=style[3], alpha=style[4],
                        vmin=style[1], vmax=style[2],
                        interpolation='none', aspect='equal')
        _draw_ap_label(ax, ap)
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(False)

    for j in range(n, nrows * ncols):
        ax = fig.add_subplot(nrows, ncols, j + 1)
        ax.axis('off')

    fig.suptitle(title, fontsize=12, y=0.97)

    if has_leg:
        ax_leg = fig.add_axes([0.05, 0.02, 0.90, 0.10])
        ax_leg.axis('off')
        ax_leg.legend(
            handles=list(legend_items),
            labels=[h.get_label() for h in legend_items],
            loc='center',
            ncol=min(6, len(legend_items)),
            fontsize=9,
            frameon=True,
            fancybox=True,
            framealpha=0.95,
        )


def write_qa_pdf(
        path,
        log_lines,
        recon,
        temp_res,
        final_labels,
        whole_kidney,
        pca_map,
        curves_by_tissue,
        diag,
        time_index=None,
        pad_ap=3,
):
    """
    6-page QA PDF:
      1 metrics/log
      2 tissue time curves
      3 whole kidney coronal grid
      4 tissue labels + legend
      5 diagnostics + legend
      6 PCA coronal grid
    """
    _ensure_dir(path)
    nx, ny, nz, nt = recon.shape
    if time_index is None:
        time_index = min(max(nt // 2, 0), nt - 1)

    ap_list = _kidney_ap_range(whole_kidney, pad=pad_ap)

    with PdfPages(path) as pdf:
        # ----- 1) metrics -----
        fig = plt.figure(figsize=(11.69, 8.27))
        fig.suptitle('Processing metrics / log', fontsize=14, y=0.97)
        fig_w, fig_h = fig.get_size_inches()
        text, log_fs = _fit_log_text(log_lines, fig_w, fig_h)
        fig.text(
            0.04, 0.93, text,
            family='monospace', fontsize=log_fs,
            va='top', ha='left',
        )
        pdf.savefig(fig)
        plt.close(fig)

        # ----- 2) time curves -----
        fig = plt.figure(figsize=(11.69, 8.27))
        ax = fig.add_subplot(1, 1, 1)
        t = np.arange(nt) * float(temp_res)
        colors = {'cortex': 'C0', 'medulla': 'C1', 'pelvis': 'C2'}
        n_plotted = 0
        if curves_by_tissue:
            for name, y in curves_by_tissue.items():
                if y is None:
                    continue
                ax.plot(t, y, label=name, color=colors.get(name), lw=2)
                n_plotted += 1
        ax.set_xlabel('Time (s)')
        ax.set_ylabel('Mean signal')
        ax.set_title('Mean signal intensity per tissue')
        if n_plotted > 0:
            ax.legend(loc='upper right', fontsize=10, frameon=True)
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        pdf.savefig(fig)
        plt.close(fig)

        # ----- 3) whole kidney -----
        fig = plt.figure()
        _page_coronal_grid(
            fig, recon, ap_list, time_index,
            {'wk': (whole_kidney > 0, ('bool', 'Reds', 0.35))},
            'Whole kidney (coronal, back → front)',
            legend_items=None,
            max_cols=5,
        )
        pdf.savefig(fig)
        plt.close(fig)

        # ----- 4) tissue labels -----
        handles_labels = [
            mpatches.Patch(color=_jet_label_color(2), label='2 L Cortex'),
            mpatches.Patch(color=_jet_label_color(3), label='3 R Cortex'),
            mpatches.Patch(color=_jet_label_color(4), label='4 L Medulla'),
            mpatches.Patch(color=_jet_label_color(5), label='5 R Medulla'),
            mpatches.Patch(color=_jet_label_color(6), label='6 L Pelvis'),
            mpatches.Patch(color=_jet_label_color(7), label='7 R Pelvis'),
        ]
        fig = plt.figure()
        _page_coronal_grid(
            fig, recon, ap_list, time_index,
            {'lab': (final_labels, ('labels', 2, 7, 'jet', 0.45))},
            'Tissue labels (coronal, back → front)',
            legend_items=handles_labels,
            max_cols=5,
        )
        pdf.savefig(fig)
        plt.close(fig)

        # ----- 5) diagnostics -----
        d = diag or {}
        handles5 = []
        overlays = {}
        if d.get('hole_fill_added') is not None and np.any(d['hole_fill_added']):
            overlays['fill'] = (d['hole_fill_added'], ('bool', 'Blues', 0.45))
            handles5.append(
                mpatches.Patch(color=plt.cm.Blues(0.75), label='Hole-fill added'))
        if d.get('hilum_removed') is not None and np.any(d['hilum_removed']):
            overlays['hilum'] = (d['hilum_removed'], ('bool', 'Greens', 0.45))
            handles5.append(
                mpatches.Patch(color=plt.cm.Greens(0.75), label='Hilum removed'))
        if d.get('brim') is not None and np.any(d['brim']):
            overlays['brim'] = (d['brim'], ('bool', 'Reds', 0.45))
            handles5.append(
                mpatches.Patch(color=plt.cm.Reds(0.75), label='Brim'))
        if d.get('uncertain') is not None and np.any(d['uncertain']):
            overlays['unc'] = (d['uncertain'], ('bool', 'YlOrBr', 0.5))
            handles5.append(
                mpatches.Patch(color=plt.cm.YlOrBr(0.75),
                               label='Uncertain / excluded'))

        fig = plt.figure()
        _page_coronal_grid(
            fig, recon, ap_list, time_index, overlays,
            'Diagnostics: fill / hilum / brim / uncertain (coronal)',
            legend_items=handles5 if handles5 else None,
            max_cols=5,
        )
        pdf.savefig(fig)
        plt.close(fig)

        # ----- 6) PCA -----
        fig = plt.figure(figsize=(11.69, 8.27))
        n = len(ap_list)
        nrows, ncols = _grid_shape(n, max_cols=5)
        fig.subplots_adjust(
            left=0.02, right=0.98, top=0.92, bottom=0.03,
            wspace=0.04, hspace=0.06,
        )
        for i, ap in enumerate(ap_list):
            ax = fig.add_subplot(nrows, ncols, i + 1)
            rgb = np.stack([
                _coronal_slab(pca_map[..., ch], ap) for ch in range(3)
            ], axis=-1)
            rgb = np.clip(rgb, 0, 1)
            ax.imshow(rgb, interpolation='none', aspect='equal')
            _draw_ap_label(ax, ap)
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)
        for j in range(n, nrows * ncols):
            ax = fig.add_subplot(nrows, ncols, j + 1)
            ax.axis('off')
        fig.suptitle('PCA map (coronal, back → front)', fontsize=12, y=0.97)
        pdf.savefig(fig)
        plt.close(fig)

    print('QA PDF written:', path)