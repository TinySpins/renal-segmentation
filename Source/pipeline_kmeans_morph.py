# Source/pipeline_kmeans_morph.py
"""
K-means + morphology renal tissue segmentation.

Hilum cleanup OFF unless hilum_open_fraction > 0.
Opening only identifies removal; subtracted from hole-filled GrabCut.

Outputs:
  python/, nifti/, dicom/{images,whole_kidney,labels}/, qa_report.pdf
"""
from __future__ import print_function

import os
import numpy as np
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from skimage.morphology import convex_hull_image, disk, binary_opening
from scipy.ndimage import (
    binary_fill_holes,
    binary_erosion,
    distance_transform_edt,
    label as cc_label,
    uniform_filter,
)

import dicom
from Source.segmentation import renal_segment_v4
from Source.dicom_load_tolerant import load_dicom_dataset
from Source.report_pdf import write_qa_pdf


# =============================================================================
# Logging
# =============================================================================

class RunLog(object):
    def __init__(self):
        self.lines = []

    def __call__(self, msg):
        print(msg)
        self.lines.append(str(msg))


# =============================================================================
# I/O helpers
# =============================================================================

def _ensure_dir(path):
    try:
        os.makedirs(path)
    except OSError:
        pass


def _read_dicom_force(path):
    try:
        return dicom.read_file(path)
    except Exception:
        return dicom.read_file(path, force=True)


def _dicom_clock_s(value):
    """DICOM TM string (HHMMSS.ffffff) -> seconds since midnight, or None."""
    try:
        at = str(value).strip()
        hh, mm = float(at[0:2]), float(at[2:4])
        ss = float(at[4:]) if len(at) > 4 else 0.0
        return hh * 3600.0 + mm * 60.0 + ss
    except (TypeError, ValueError):
        return None


def sort_untimed_frames(recon, dicom_list, log=None):
    """
    Put frames that have no TriggerTime tag where they belong.

    The loaders sort time points by TriggerTime (ms). A frame without that tag
    falls back to its AcquisitionTime in ms since midnight (~5e7), which sorts
    it LAST however early it was acquired (e.g. an initial / mask frame), so a
    near-zero frame ends up at the end of the curves. Here such a frame is
    placed by the acquisition clock if that clock agrees with the TriggerTime
    of the other frames (clock - trigger is constant); otherwise it is treated
    as an initial frame and placed first.

    Returns (recon, dicom_list, triggers_ms, temp_res_s): frames and their
    DICOM blocks re-ordered, the corrected trigger time (ms) of every frame
    and the median spacing of the timed frames (s). If every frame has a
    TriggerTime, returns (recon, dicom_list, None, None) unchanged.
    """
    log = log or (lambda m: print(m))
    nz, nt = recon.shape[2], recon.shape[3]
    dicom_list = list(dicom_list)
    nt_eff = min(nt, len(dicom_list) // nz)
    trig, acq = [], []
    for t in range(nt_eff):
        ds = _read_dicom_force(dicom_list[t * nz])
        try:
            trig.append(float(ds.TriggerTime))
        except (AttributeError, TypeError, ValueError):
            trig.append(None)
        acq.append(_dicom_clock_s(getattr(ds, 'AcquisitionTime', None)))
    timed = [i for i in range(nt_eff) if trig[i] is not None]
    untimed = [i for i in range(nt_eff) if trig[i] is None]
    if not untimed or len(timed) < 3:
        return recon, dicom_list, None, None

    tt = np.array([trig[i] for i in timed], dtype=np.float64)
    d = np.diff(np.sort(tt))
    d = d[d > 1e-6]
    if d.size == 0:
        return recon, dicom_list, None, None
    delta = float(np.median(d))                       # ms between timed frames

    # Is the acquisition clock consistent with TriggerTime on the timed frames?
    off = [acq[i] - trig[i] / 1000.0 for i in timed if acq[i] is not None]
    clock_ok = (len(off) == len(timed)
                and (max(off) - min(off)) <= max(1.0, 0.5 * delta / 1000.0))
    off_med = float(np.median(off)) if clock_ok else None

    key = np.zeros(nt_eff, dtype=np.float64)
    for i in timed:
        key[i] = trig[i]
    t_first = float(tt.min())
    untimed.sort(key=lambda i: (acq[i] is None, acq[i] if acq[i] is not None else 0.0, i))
    for k, i in enumerate(untimed):
        if clock_ok and acq[i] is not None:
            key[i] = (acq[i] - off_med) * 1000.0
            how = 'placed by acquisition clock'
        else:
            key[i] = t_first - (len(untimed) - k) * delta
            how = 'no usable clock, treated as initial frame'
        log('Frame sort: frame %d has no TriggerTime (loader sort key %s ms) -> %s, '
            'trigger %.0f ms' % (
                i, ('%.0f' % (acq[i] * 1000.0)) if acq[i] is not None else 'n/a',
                how, key[i]))

    order = np.argsort(key, kind='mergesort')
    new_pos = dict((int(f), pos) for pos, f in enumerate(order))
    log('Frame sort: frame(s) %s moved to position(s) %s; temporal resolution %.3f s' % (
        untimed, [new_pos[i] for i in untimed], delta / 1000.0))
    recon = recon[..., :nt_eff]
    if not np.array_equal(order, np.arange(nt_eff)):
        recon = recon[..., order]
    blocks = [dicom_list[t * nz:(t + 1) * nz] for t in range(nt_eff)]
    new_list = [f for t in order for f in blocks[int(t)]] + dicom_list[nt_eff * nz:]
    return recon, new_list, key[order], delta / 1000.0


def drop_trailing_high_trigger_frames(recon, dicom_list, gap_factor=2.5, log=None,
                                      triggers=None):
    """
    Drop trailing frames whose trigger gap exceeds gap_factor * median gap.
    triggers = per-frame trigger times in ms (e.g. from sort_untimed_frames);
    if None they are read from the DICOM headers.
    """
    log = log or (lambda m: print(m))
    nx, ny, nz, nt = recon.shape
    n_files = len(dicom_list)
    if triggers is None:
        triggers = []
        for t in range(nt):
            idx = t * nz
            if idx >= n_files:
                break
            ds = _read_dicom_force(dicom_list[idx])
            if hasattr(ds, 'TriggerTime') and ds.TriggerTime is not None:
                tr = float(ds.TriggerTime)
            elif hasattr(ds, 'AcquisitionTime') and ds.AcquisitionTime is not None:
                tr = (_dicom_clock_s(ds.AcquisitionTime) or 0.0) * 1000.0   # ms, like TriggerTime
            else:
                tr = float(t)
            triggers.append(tr)

    triggers = np.asarray(triggers, dtype=np.float64)
    nt_eff = len(triggers)
    if nt_eff < nt:
        recon = recon[..., :nt_eff]
        nt = nt_eff

    log('Trigger times (per phase): %s' % (np.round(triggers, 2),))
    if nt < 3:
        return recon

    dt = np.diff(triggers)
    dt_pos = dt[dt > 1e-6]
    med_dt = float(np.median(dt_pos)) if dt_pos.size else 0.0
    log('Median Δtrigger = %.3f' % med_dt)

    keep = np.ones(nt, dtype=bool)
    if med_dt > 0:
        for t in range(nt - 1, 0, -1):
            gap = triggers[t] - triggers[t - 1]
            if gap > gap_factor * med_dt:
                keep[t] = False
                log('Drop trailing t=%d (trigger=%.2f, gap=%.2f)' % (
                    t, triggers[t], gap))
            else:
                break

    n_drop = int((~keep).sum())
    if n_drop:
        recon = recon[..., keep]
        log('Dropped %d trailing frame(s); shape %s' % (n_drop, recon.shape))
    else:
        log('No trailing high-trigger frames dropped')
    return recon


def build_affine_from_dicom(dicom_list, nz, spacing):
    templates = dicom_list[:nz]
    ds0 = _read_dicom_force(templates[0])
    dy = float(ds0.PixelSpacing[0])
    dx = float(ds0.PixelSpacing[1])
    dz = float(spacing[2]) if spacing[2] else float(getattr(ds0, 'SliceThickness', 1.0) or 1.0)
    F = np.diag([dy, dx, abs(float(dz))]).astype(np.float64)
    origin = np.zeros(3, dtype=np.float64)
    try:
        iop = [float(x) for x in ds0.ImageOrientationPatient]
        d_row = np.array(iop[0:3], dtype=np.float64)
        d_col = np.array(iop[3:6], dtype=np.float64)
        d_sl = np.cross(d_row, d_col)
        n = np.linalg.norm(d_sl)
        if n > 1e-8:
            d_sl = d_sl / n
        origin = np.array([float(x) for x in ds0.ImagePositionPatient], dtype=np.float64)
        if nz >= 2:
            dsN = _read_dicom_force(templates[nz - 1])
            ippN = np.array([float(x) for x in dsN.ImagePositionPatient], dtype=np.float64)
            delta = ippN - origin
            dz_signed = float(np.dot(delta, d_sl) / float(nz - 1))
            if abs(dz_signed) > 1e-6:
                dz = dz_signed
        F[:, 0] = d_col * dy
        F[:, 1] = d_row * dx
        F[:, 2] = d_sl * float(dz)
        F[:, 0] *= -1.0
        F[:, 1] *= -1.0
    except Exception as e:
        print('Warning: incomplete DICOM orientation (%s); diagonal spacing' % e)
    affine = np.eye(4, dtype=np.float64)
    affine[:3, :3] = F
    affine[:3, 3] = origin
    return affine


def write_nifti(array, affine, out_path):
    data = np.ascontiguousarray(array)
    shape = data.shape
    ndim = data.ndim
    header = bytearray(348)
    header[0:4] = np.int32(348).tobytes()
    dim = np.zeros(8, dtype=np.int16)
    dim[0] = ndim
    for i in range(ndim):
        dim[i + 1] = shape[i]
    header[40:56] = dim.tobytes()
    if data.dtype == np.uint8:
        datatype, bitpix = 2, 8
    elif data.dtype == np.int16:
        datatype, bitpix = 4, 16
    elif data.dtype == np.uint16:
        datatype, bitpix = 512, 16
    elif data.dtype == np.float32:
        datatype, bitpix = 16, 32
    else:
        data = data.astype(np.float32)
        datatype, bitpix = 16, 32
    header[70:72] = np.int16(datatype).tobytes()
    header[72:74] = np.int16(bitpix).tobytes()
    pixdim = np.zeros(8, dtype=np.float32)
    pixdim[0] = 1.0
    for i in range(min(3, ndim)):
        pixdim[i + 1] = float(np.linalg.norm(affine[:3, i]))
    if ndim >= 4:
        pixdim[4] = 1.0
    header[76:108] = pixdim.tobytes()
    header[108:112] = np.float32(352.0).tobytes()
    header[254:256] = np.int16(2).tobytes()
    for r in range(3):
        for c in range(4):
            off = 280 + (r * 4 + c) * 4
            header[off:off + 4] = np.float32(affine[r, c]).tobytes()
    header[344:348] = b'n+1\0'
    with open(out_path, 'wb') as f:
        f.write(header)
        f.write(b'\0' * 4)
        f.write(np.asfortranarray(data).tobytes(order='F'))
    print('Wrote', out_path, 'shape', shape)


def export_volume_dicom(vol3d, dicom_list, output_dir, series_description,
                        scale_mode='labels'):
    _ensure_dir(output_dir)
    nz = vol3d.shape[2]
    templates = dicom_list[:nz]
    if len(templates) < nz:
        raise ValueError('dicom_list shorter than nz')
    series_uid = dicom.UID.generate_uid()
    for zz in range(nz):
        sl = vol3d[:, :, zz]
        if scale_mode == 'labels':
            pix = sl.astype(np.uint16) * 50 + 250
            pix[sl == 0] = 0
        elif scale_mode == 'mask':
            pix = (sl > 0).astype(np.uint16) * 1000
        else:
            v = sl.astype(np.float64)
            v = v - v.min()
            if v.max() > 0:
                v = v / v.max() * 4095.0
            pix = np.round(v).astype(np.uint16)
        ds = _read_dicom_force(templates[zz])
        ds.SeriesInstanceUID = series_uid
        ds.SeriesDescription = series_description
        ds.InstanceNumber = zz + 1
        ds.SOPInstanceUID = dicom.UID.generate_uid()
        ds.HighBit = 15
        ds.BitsStored = 16
        ds.BitsAllocated = 16
        ds.SamplesPerPixel = 1
        ds.PhotometricInterpretation = 'MONOCHROME2'
        ds.PixelData = pix.astype(np.uint16).tostring()
        ds.SmallestImagePixelValue = 0
        ds.LargestImagePixelValue = int(pix.max()) if pix.size else 0
        ds[0x0028, 0x0106].VR = 'US'
        ds[0x0028, 0x0107].VR = 'US'
        ds.save_as(os.path.join(output_dir, '%04d.dcm' % zz))
    print('DICOM series ->', output_dir, '(%d slices)' % nz)


def export_all_outputs(recon, final_labels, whole_kidney, dicom_list, spacing,
                       output_dir, temp_res=None, time_index=None):
    nx, ny, nz, nt = recon.shape
    whole_kidney = (whole_kidney > 0).astype(np.uint8)
    final_labels = final_labels.astype(np.uint8)
    py_dir = os.path.join(output_dir, 'python')
    nii_dir = os.path.join(output_dir, 'nifti')
    dcm_img = os.path.join(output_dir, 'dicom', 'images')
    dcm_kid = os.path.join(output_dir, 'dicom', 'whole_kidney')
    dcm_lab = os.path.join(output_dir, 'dicom', 'labels')
    for d in (py_dir, nii_dir, dcm_img, dcm_kid, dcm_lab):
        _ensure_dir(d)
    np.save(os.path.join(py_dir, 'final_labels.npy'), final_labels)
    np.save(os.path.join(py_dir, 'whole_kidney.npy'), whole_kidney)
    np.save(os.path.join(py_dir, 'recon_shape.npy'), np.array(recon.shape))
    print('NumPy ->', py_dir)
    if time_index is None:
        if temp_res is not None and temp_res > 0:
            time_index = int(min(max(round(90.0 / float(temp_res)), 0), nt - 1))
        else:
            time_index = min(nt // 2, nt - 1)
    affine = build_affine_from_dicom(dicom_list, nz, spacing)
    vol = recon[:, :, :, time_index].astype(np.float64)
    vol = vol - vol.min()
    if vol.max() > 0:
        vol = vol / vol.max() * 4095.0
    img_u16 = np.round(vol).astype(np.uint16)
    write_nifti(img_u16, affine, os.path.join(nii_dir, 'image.nii'))
    write_nifti(final_labels, affine, os.path.join(nii_dir, 'labels.nii'))
    write_nifti(whole_kidney, affine, os.path.join(nii_dir, 'whole_kidney.nii'))
    print('NIfTI ->', nii_dir, '(t=%d)' % time_index)
    export_volume_dicom(img_u16, dicom_list, dcm_img, 'MR_image', 'image')
    export_volume_dicom(whole_kidney, dicom_list, dcm_kid, 'Whole_Kidney', 'mask')
    export_volume_dicom(final_labels, dicom_list, dcm_lab, 'Tissue_Labels', 'labels')
    print('DICOM ->', os.path.join(output_dir, 'dicom'))


# =============================================================================
# Kidney side (L/R)
# =============================================================================

def _patient_left_model(dicom_list, nz, spacing):
    """
    Patient-left coordinate (DICOM LPS +x, mm) of a voxel index:
        x_left = x0 + dot(fx, [row, col, slice])
    Uses ImageOrientationPatient / ImagePositionPatient of the first and last
    slice of the first time point (dicom_list is time-major, slice-minor).
    Returns (x0, fx) or None if the header has no usable geometry.
    """
    try:
        ds0 = _read_dicom_force(dicom_list[0])
        iop = [float(v) for v in ds0.ImageOrientationPatient]
        ipp0 = np.array([float(v) for v in ds0.ImagePositionPatient],
                        dtype=np.float64)
        d_row = np.array(iop[0:3], dtype=np.float64)   # direction of +col index
        d_col = np.array(iop[3:6], dtype=np.float64)   # direction of +row index
        d_sl = np.cross(d_row, d_col)
        n = np.linalg.norm(d_sl)
        if n < 1e-8:
            return None
        d_sl = d_sl / n
        dy = float(ds0.PixelSpacing[0])                # row spacing
        dx = float(ds0.PixelSpacing[1])                # column spacing
        dz = float(spacing[2]) if spacing[2] else float(
            getattr(ds0, 'SliceThickness', 1.0) or 1.0)
        if nz >= 2:
            dsN = _read_dicom_force(dicom_list[nz - 1])
            ippN = np.array([float(v) for v in dsN.ImagePositionPatient],
                            dtype=np.float64)
            dz_signed = float(np.dot(ippN - ipp0, d_sl)) / float(nz - 1)
            if abs(dz_signed) > 1e-6:
                dz = dz_signed
        fx = np.array([d_col[0] * dy, d_row[0] * dx, d_sl[0] * dz],
                      dtype=np.float64)
        return float(ipp0[0]), fx
    except Exception:
        return None


def assign_kidney_sides(gc_labels, dicom_list, spacing, log=None,
                        min_sep_mm=10.0, min_offset_mm=20.0):
    """
    Renumber kidney IDs by patient side: ID 1 = patient LEFT (labels 2/4/6),
    ID 2 = patient RIGHT (labels 3/5/7), matching the QA legend.

    GrabCut IDs come from scipy.ndimage.label, which numbers components in
    raster order (the one reaching furthest toward row 0 gets ID 1). That has
    nothing to do with laterality, so IDs cannot be used as sides directly.

    Side comes from DICOM geometry (LPS: +x = patient left):
      - 2 kidneys: the one with the larger x is left.
      - 1 kidney : left/right of the FOV centre (assumes a roughly centred
                   patient); left unchanged if within min_offset_mm of it.
      - otherwise (or no geometry / ambiguous): IDs are returned unchanged.
    """
    log = log or (lambda m: print(m))
    ids = [int(k) for k in np.unique(gc_labels) if k > 0]
    if not ids:
        return gc_labels
    if len(ids) > 2:
        log('Kidney sides: %d components %s; expected 1 or 2 -> IDs unchanged '
            '(L/R NOT verified)' % (len(ids), ids))
        return gc_labels

    model = _patient_left_model(dicom_list, gc_labels.shape[2], spacing)
    if model is None:
        log('Kidney sides: no usable DICOM orientation -> IDs unchanged '
            '(L/R NOT verified)')
        return gc_labels
    x0, fx = model

    def x_left(ijk):
        return x0 + float(np.dot(fx, ijk))

    xs = {}
    for k in ids:
        cen = np.array([a.mean() for a in np.nonzero(gc_labels == k)],
                       dtype=np.float64)
        xs[k] = x_left(cen)

    if len(ids) == 2:
        a, b = ids
        if abs(xs[a] - xs[b]) < min_sep_mm:
            log('Kidney sides: centroids only %.1f mm apart in L-R -> IDs '
                'unchanged (L/R NOT verified)' % abs(xs[a] - xs[b]))
            return gc_labels
        left_id, right_id = (a, b) if xs[a] > xs[b] else (b, a)
        new_id = {left_id: 1, right_id: 2}
        log('Kidney sides: GrabCut ID %d (x=%+.1f mm) = LEFT, ID %d (x=%+.1f mm) '
            '= RIGHT -> %s' % (
                left_id, xs[left_id], right_id, xs[right_id],
                'IDs unchanged' if left_id == 1 else 'IDs swapped'))
    else:
        k = ids[0]
        centre = x_left((np.array(gc_labels.shape[:3], dtype=np.float64) - 1.0) / 2.0)
        off = xs[k] - centre
        if abs(off) < min_offset_mm:
            log('Kidney sides: single kidney only %.1f mm from FOV centre -> '
                'IDs unchanged (L/R NOT verified)' % abs(off))
            return gc_labels
        side = 'LEFT' if off > 0 else 'RIGHT'
        new_id = {k: 1 if off > 0 else 2}
        log('Kidney sides: single kidney %+.1f mm from FOV centre -> %s '
            '(assumes patient is centred in the FOV)' % (off, side))

    out = np.zeros_like(gc_labels)
    for old, new in new_id.items():
        out[gc_labels == old] = new
    return out


# =============================================================================
# Hole-fill / hilum
# =============================================================================

def fill_open_hilum(mask, spacing, fraction=1.0):
    """
    Fill the renal sinus / pelvis of ONE kidney whose hilum is open.

    A kidney open at the hilum is C-shaped in coronal, axial and sagittal
    views alike, so a per-slice fill (which needs a closed ring) cannot fill
    it. In 3D:

      1. Closing with a ball of radius r = fraction * minor axis (mm). A ball
         that large cannot enter the sinus through the hilar mouth, so the
         closing bridges the mouth with a smooth arc and fills the pocket
         (or turns it into an enclosed cavity).
      2. 3D hole fill closes whatever cavity is left.

    A closing never leaves the convex hull, and concavities wider than the
    ball are kept, so the result is bean shaped: the hilar dent stays, only
    its sharp, narrow part (the sinus) is filled. If the hilum is wider than
    the ball (2 * r) the pocket stays open: increase `fraction`.

    Returns (added, info): added = bool mask of the voxels to add.
    """
    info = dict(minor=None, r_mm=None, added_vox=0)
    added = np.zeros(mask.shape, dtype=bool)
    if fraction is None or float(fraction) <= 0 or not mask.any():
        return added, info
    sp = np.asarray(spacing[:3], dtype=np.float64)
    if not np.all(sp > 0):                      # e.g. missing slice spacing
        return added, info
    minor = kidney_minor_axis_mm(mask, sp)
    if minor is None:
        return added, info
    r = float(fraction) * minor
    info['minor'], info['r_mm'] = minor, r

    # Crop to the bounding box and zero-pad so the dilation never hits the
    # array border (a closing cannot leave the bounding box).
    nzi = np.nonzero(mask)
    lo = [int(a.min()) for a in nzi]
    hi = [int(a.max()) + 1 for a in nzi]
    marg = [int(np.ceil(r / sp[i])) + 2 for i in range(3)]
    core = mask[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]
    M = np.pad(core, [(m, m) for m in marg], mode='constant')

    dil = distance_transform_edt(~M, sampling=sp) <= r      # dilation by a ball
    C = distance_transform_edt(dil, sampling=sp) > r        # ... then erosion
    F = binary_fill_holes(C | M)                            # closing + 3D fill
    piece = F & ~M
    added[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]] = piece[
        marg[0]:-marg[0], marg[1]:-marg[1], marg[2]:-marg[2]]
    info['added_vox'] = int(added.sum())
    return added, info


def hole_fill_grabcut(gc_labels, spacing=None, close_fraction=None, log=None):
    """
    Fill holes in the GrabCut kidney mask.

    Data layout from dicom2hdf5: (rows, cols, z) with axis 0 used as AP
    in the QA coronal display (recon[ap, :, :]).

    1. Closed holes on *coronal* views (per AP index, axis 0):
       - Binary solid mask = binary_fill_holes on each coronal sheet
       - Hole voxels get nearest kidney ID via 3D EDT seeded from the kidney
    2. Open hilum (C shape, not fillable per slice): fill_open_hilum() per
       kidney, when spacing is given and close_fraction > 0.
    Exterior stays 0.

    Returns
    -------
    gc_filled : labeled volume
    hole_fill_added : bool mask of voxels added by fill
    """
    log = log or (lambda m: print(m))
    kidney_raw = gc_labels > 0
    nx = kidney_raw.shape[0]
    kidney_filled = np.zeros_like(kidney_raw)

    # Coronal: fix AP (axis 0); plane is (cols, z)
    for x in range(nx):
        sl = kidney_raw[x, :, :]
        if sl.any():
            kidney_filled[x, :, :] = binary_fill_holes(sl)

    holes = kidney_filled & ~kidney_raw

    gc_filled = np.zeros_like(gc_labels)
    gc_filled[kidney_raw] = gc_labels[kidney_raw]
    if np.any(holes):
        # distance_transform_edt gives, for every NON-ZERO voxel, the index of
        # the nearest ZERO voxel. The kidney voxels must therefore be the
        # zeros (input = ~kidney_raw); with kidney_raw as input every hole
        # voxel (zero) points at itself and receives label 0.
        idx = distance_transform_edt(
            ~kidney_raw, return_distances=False, return_indices=True)
        gc_filled[holes] = gc_labels[idx[0][holes], idx[1][holes], idx[2][holes]]

    gc_filled[~kidney_filled] = 0

    if spacing is not None and close_fraction and float(close_fraction) > 0:
        if not np.all(np.asarray(spacing[:3], dtype=np.float64) > 0):
            log('Open-hilum fill: skipped (invalid voxel spacing %s)' % (spacing,))
            return gc_filled, holes
        vox_ml = float(np.prod(np.asarray(spacing[:3], dtype=np.float64))) / 1000.0
        for kid_id in [int(k) for k in np.unique(gc_filled) if k > 0]:
            kid = gc_filled == kid_id
            added, info = fill_open_hilum(kid, spacing, close_fraction)
            added &= (gc_filled == 0)          # never overwrite another kidney
            if info['minor'] is None:
                continue
            gc_filled[added] = kid_id
            holes |= added
            log('Open-hilum fill: kidney %d  closing r=%.1f mm (fraction %.2f x minor %.1f mm)'
                '  -> added %.1f mL (%.1f%% of kidney)' % (
                    kid_id, info['r_mm'], float(close_fraction), info['minor'],
                    int(added.sum()) * vox_ml,
                    100.0 * int(added.sum()) / max(1, int(kid.sum()))))
    return gc_filled, holes


def kidney_minor_axis_mm(mask3d, spacing):
    sx, sy = float(spacing[0]), float(spacing[1])
    widths = []
    for z in range(mask3d.shape[2]):
        sl = mask3d[:, :, z]
        if sl.sum() < 50:
            continue
        ys, xs = np.where(sl)
        pts = np.column_stack([xs * sx, ys * sy]).astype(np.float64)
        pts -= pts.mean(axis=0)
        if pts.shape[0] < 10:
            continue
        cov = np.cov(pts, rowvar=False)
        eig = np.linalg.eigvalsh(cov)
        eig = np.maximum(eig, 0.0)
        widths.append(2.0 * np.sqrt(eig[0]))
    if not widths:
        return None
    return float(np.median(widths))


def opening_radius_vox(minor_mm, spacing, fraction):
    sx, sy = float(spacing[0]), float(spacing[1])
    pix = 0.5 * (sx + sy)
    r_mm = float(fraction * minor_mm)
    r_vox = max(1, int(round(r_mm / max(pix, 1e-6))))
    return r_vox, r_mm


def subtract_hilum_protrusions(gc_filled, spacing, fraction=None, si_band=0.40, log=None):
    """
    Reference = hole-filled GrabCut.
    Opening only identifies candidates; removal = CCs touching mid SI band.
    Result = G0 & ~removal.
    """
    log = log or (lambda m: print(m))
    if fraction is None or float(fraction) <= 0:
        log('Hilum cleanup: disabled (pass --hilum-open-fraction to enable)')
        return gc_filled, np.zeros(gc_filled.shape, dtype=bool)

    fraction = float(fraction)
    si_band = min(max(float(si_band), 0.05), 1.0)
    log('Hilum cleanup: ON  fraction=%.3f  si_band=%.2f' % (fraction, si_band))
    log('  (opening identifies removal; subtracted from hole-filled GrabCut)')

    out = np.zeros_like(gc_filled)
    removal_all = np.zeros(gc_filled.shape, dtype=bool)

    for kid_id in [k for k in np.unique(gc_filled) if k > 0]:
        G0 = gc_filled == kid_id
        if not G0.any():
            continue

        minor = kidney_minor_axis_mm(G0, spacing)
        if minor is None:
            sx, sy = float(spacing[0]), float(spacing[1])
            pix = 0.5 * (sx + sy)
            r_mm, r_vox = 3.0, max(1, int(round(3.0 / max(pix, 1e-6))))
            log('Kidney %d: minor axis unknown → fallback r=%.2f mm (%d vox)' % (
                kid_id, r_mm, r_vox))
        else:
            r_vox, r_mm = opening_radius_vox(minor, spacing, fraction)
            log('Kidney %d: minor≈%.2f mm, fraction=%.3f → open r=%.2f mm (%d vox)' % (
                kid_id, minor, fraction, r_mm, r_vox))

        selem = disk(r_vox)
        opened = np.zeros_like(G0)
        for z in range(G0.shape[2]):
            sl = G0[:, :, z]
            if sl.any():
                opened[:, :, z] = binary_opening(sl, selem)

        candidates = G0 & ~opened
        zs = np.where(np.any(G0, axis=(0, 1)))[0]
        if zs.size == 0:
            out[G0] = kid_id
            continue
        z0, z1 = int(zs.min()), int(zs.max())
        zlen = z1 - z0 + 1
        margin = 0.5 * (1.0 - si_band) * zlen
        z_lo = int(np.floor(z0 + margin))
        z_hi = int(np.ceil(z1 - margin))
        if z_hi < z_lo:
            z_lo, z_hi = z0, z1
        band = np.zeros_like(G0)
        band[:, :, z_lo:z_hi + 1] = True
        log('Kidney %d: SI z=[%d,%d] band z=[%d,%d] (si_band=%.2f)' % (
            kid_id, z0, z1, z_lo, z_hi, si_band))

        removal = np.zeros_like(G0)
        if candidates.any():
            labeled, nlab = cc_label(candidates)
            n_drop, n_skip = 0, 0
            for i in range(1, nlab + 1):
                comp = labeled == i
                if np.any(comp & band):
                    removal[comp] = True
                    n_drop += 1
                else:
                    n_skip += 1
            log('Kidney %d: candidate CCs remove=%d keep=%d (vox removed=%d)' % (
                kid_id, n_drop, n_skip, int(removal.sum())))

        removal_all |= removal
        out[G0 & ~removal] = kid_id

    return out, removal_all


# =============================================================================
# Main
# =============================================================================

def run_kmeans_morph_pipeline(
        input_dir,
        output_dir=None,
        threshold_multiplier=1,
        root_path=None,
        gap_factor=2.5,
        hilum_open_fraction=None,
        hilum_si_band=0.40,
        hilum_close_fraction=1.0,
):
    log = RunLog()
    if root_path is None:
        source_path = os.path.dirname(os.path.realpath(__file__))
        root_path = os.path.abspath(os.path.join(source_path, '..'))

    dataset = load_dicom_dataset(input_dir, quarantine=True, always_scan=True)
    recon = dataset['recon']
    temp_res = dataset['temp_res'] / 1000.0
    spacing = np.array(dataset['spacing'], dtype=float)
    dicom_list = dataset['dicom_list']
    log('Input: %s' % input_dir)
    log('Loaded shape: %s  temp_res(s): %s  spacing: %s' % (
        recon.shape, temp_res, spacing))

    # Frames without TriggerTime would be sorted last by the loader: re-order them first
    recon, dicom_list, trig_ms, tr_s = sort_untimed_frames(recon, dicom_list, log=log)
    if tr_s is not None and abs(tr_s - temp_res) > 0.01 * temp_res:
        log('temp_res corrected: %.3f s -> %.3f s' % (temp_res, tr_s))
        temp_res = tr_s
    recon = drop_trailing_high_trigger_frames(
        recon, dicom_list, gap_factor=gap_factor, log=log, triggers=trig_ms)

    log('Running GrabCut...')
    gc_labels = renal_segment_v4(
        recon, temp_res=temp_res, spacing=spacing,
        root_path=root_path, threshold_multiplier=threshold_multiplier,
    )
    log('GrabCut labels: %s' % (np.unique(gc_labels),))

    # ID 1 = patient left, ID 2 = patient right (GrabCut order is arbitrary)
    gc_labels = assign_kidney_sides(gc_labels, dicom_list, spacing, log=log)

    grabcut_raw = gc_labels > 0
    gc_filled, hole_fill_added = hole_fill_grabcut(
        gc_labels, spacing=spacing, close_fraction=hilum_close_fraction, log=log)
    log('After hole-fill: %s  (filled hole vox=%d)' % (
        np.unique(gc_filled), int(hole_fill_added.sum())))

    gc_pre_hilum = gc_filled.copy()
    gc_filled, hilum_removed = subtract_hilum_protrusions(
        gc_filled, spacing,
        fraction=hilum_open_fraction,
        si_band=hilum_si_band,
        log=log,
    )
    log('After hilum step: %s  (removed vox=%d)' % (
        np.unique(gc_filled), int(hilum_removed.sum())))

    kid_ids = [k for k in np.unique(gc_filled) if k > 0]
    kidney = gc_filled > 0
    gc_original = kidney.copy()

    log('PCA + K-means...')
    recon_diff = recon - np.amin(recon, axis=3, keepdims=True)
    sig = recon_diff.reshape(-1, recon.shape[-1]).astype(np.float32)
    pca = PCA(n_components=3)
    coeffs = pca.fit_transform(sig)
    pca_map = coeffs.reshape(recon.shape[:3] + (3,))
    for ch in range(3):
        c = pca_map[..., ch]
        c -= c.min()
        c /= (c.max() + 1e-8)
        pca_map[..., ch] = c

    pts = pca_map[kidney]
    kmeans = KMeans(n_clusters=3, random_state=0, n_init=10)
    cluster_id = kmeans.fit_predict(pts)
    cluster_vol = np.zeros(recon.shape[:3], dtype=np.int8)
    cluster_vol[kidney] = cluster_id + 1

    time = np.arange(recon.shape[3]) * temp_res
    nt = recon.shape[3]
    sizes, curves, peaks = {}, {}, {}
    for cid in (1, 2, 3):
        m = cluster_vol == cid
        sizes[cid] = int(m.sum())
        if sizes[cid] == 0:
            curves[cid] = None
            peaks[cid] = np.inf
            continue
        curve = recon[m].mean(axis=0)
        curves[cid] = curve
        peaks[cid] = time[int(np.argmax(curve))]
        log('Cluster %d: n=%d peak=%.1fs' % (cid, sizes[cid], peaks[cid]))

    cortex_id = max(sizes, key=sizes.get)
    t_ctx = peaks[cortex_id]
    i_ctx = int(np.argmin(np.abs(time - t_ctx)))
    win = max(1, int(round(10.0 / temp_res)))
    log('Cortex (largest)=%d' % cortex_id)

    remaining = [c for c in (1, 2, 3) if c != cortex_id]
    rise = {}
    for cid in remaining:
        c = curves[cid]
        late = c[int(0.67 * len(c)):].mean()
        at_ctx = c[i_ctx:i_ctx + win].mean()
        rise[cid] = float(late - at_ctx)
        log('Cluster %d post-cortical rise=%.1f' % (cid, rise[cid]))
    medulla_id = max(rise, key=rise.get)
    pelvis_id = [c for c in remaining if c != medulla_id][0]
    log('Assignment cortex=%d medulla=%d pelvis=%d' % (
        cortex_id, medulla_id, pelvis_id))

    i_early_end = max(i_ctx + win, int(round(40.0 / temp_res)))
    late_vol = recon[..., int(0.67 * nt):].mean(axis=3)
    at_ctx_vol = recon[..., i_ctx:i_ctx + win].mean(axis=3)
    rise_map = late_vol - at_ctx_vol
    early_peak = recon[..., :i_early_end].max(axis=3)
    baseline = recon[..., :max(1, int(round(5.0 / temp_res)))].mean(axis=3)
    early_enh = early_peak - baseline

    med_cluster = cluster_vol == medulla_id
    if med_cluster.any():
        rise_thr = np.percentile(rise_map[med_cluster], 40)
        ctx_cluster = cluster_vol == cortex_id
        early_thr = (np.median(early_enh[ctx_cluster]) if ctx_cluster.any()
                     else np.median(early_enh[kidney]))
        med_tight = med_cluster & (rise_map >= rise_thr) & (early_enh < early_thr)
        med_dropped = med_cluster & ~med_tight
    else:
        med_tight = med_cluster
        med_dropped = np.zeros_like(med_cluster)

    cluster_vol_refined = cluster_vol.copy()
    cluster_vol_refined[med_dropped] = 0

    final_labels = np.zeros(recon.shape[:3], dtype=np.uint8)
    voxel_vol_mm3 = float(np.prod(spacing))

    for kid_id in kid_ids:
        mask = gc_filled == kid_id
        if kid_id == 1:
            final_labels[mask & (cluster_vol_refined == cortex_id)] = 2
            final_labels[mask & med_tight] = 4
            final_labels[mask & (cluster_vol_refined == pelvis_id)] = 6
        else:
            final_labels[mask & (cluster_vol_refined == cortex_id)] = 3
            final_labels[mask & med_tight] = 5
            final_labels[mask & (cluster_vol_refined == pelvis_id)] = 7

    final_labels[med_dropped & gc_original & (final_labels == 0)] = 1

    gc_temp_id = np.zeros_like(gc_filled)
    for kid_id in kid_ids:
        m = gc_filled == kid_id
        hull = np.zeros_like(m)
        for z in range(m.shape[2]):
            sl = m[:, :, z]
            if sl.sum() >= 20:
                hull[:, :, z] = convex_hull_image(sl)
        all_indents = hull & ~m
        labeled, n = cc_label(all_indents)
        if n == 0:
            temp_k = m.copy()
        else:
            sz = np.bincount(labeled.ravel())
            sz[0] = 0
            temp_k = m | (labeled == sz.argmax())
        gc_temp_id[temp_k & (gc_temp_id == 0)] = kid_id

    gc_temp = gc_temp_id > 0
    indent = gc_temp & ~gc_original

    mean_spacing = float(np.mean(spacing))
    gc_temp_cropped = np.zeros_like(gc_temp)
    for kid_id in kid_ids:
        m_temp = gc_temp_id == kid_id
        n_vox = int(m_temp.sum())
        if n_vox == 0:
            continue
        vol_mm3 = n_vox * voxel_vol_mm3
        radius_mm = (3.0 * vol_mm3 / (4.0 * np.pi)) ** (1.0 / 3.0)
        crop_mm = float(np.clip(0.15 * radius_mm, 3.0, 8.0))
        crop_vox = max(1, int(round(crop_mm / mean_spacing)))
        m = m_temp.copy()
        for _ in range(crop_vox):
            m = binary_erosion(m)
        gc_temp_cropped |= m

    brim = gc_original & ~gc_temp_cropped
    for kid_id in kid_ids:
        final_labels[brim & (gc_filled == kid_id)] = 2 if kid_id == 1 else 3
    final_labels[brim & ((final_labels == 6) | (final_labels == 7))] = 0
    for kid_id in kid_ids:
        m = brim & (gc_filled == kid_id) & ((final_labels == 0) | (final_labels == 1))
        final_labels[m] = 2 if kid_id == 1 else 3

    final_labels[gc_original & (final_labels == 0)] = 1

    final_labels[indent] = 0
    for kid_id in kid_ids:
        final_labels[indent & (gc_temp_id == kid_id)] = 6 if kid_id == 1 else 7
    still = indent & ((final_labels == 0) | (final_labels == 1))
    if still.any():
        idx = distance_transform_edt(
            ~gc_original, return_distances=False, return_indices=True)
        nearest = gc_filled[idx[0], idx[1], idx[2]]
        for kid_id in kid_ids:
            final_labels[still & (nearest == kid_id)] = 6 if kid_id == 1 else 7

    for kid_id in kid_ids:
        ctx_val = 2 if kid_id == 1 else 3
        med_val = 4 if kid_id == 1 else 5
        pel_val = 6 if kid_id == 1 else 7
        m = final_labels == ctx_val
        if m.any():
            labeled, n = cc_label(m)
            if n > 1:
                sz = np.bincount(labeled.ravel())
                sz[0] = 0
                keep = labeled == sz.argmax()
                final_labels[m & ~keep] = med_val
        m = final_labels == pel_val
        if m.any():
            labeled, n = cc_label(m)
            if n > 1:
                sz = np.bincount(labeled.ravel())
                sz[0] = 0
                keep = labeled == sz.argmax()
                final_labels[m & ~keep] = ctx_val

    pelvis_mask = (final_labels == 6) | (final_labels == 7)
    cortex_mask = (final_labels == 2) | (final_labels == 3)
    pelvis_frac = uniform_filter(pelvis_mask.astype(np.float32), size=3)
    final_labels[cortex_mask & (pelvis_frac >= 0.45)] = 1

    uncertain_mask = final_labels == 1
    log('Uncertain (before drop): %d' % int(uncertain_mask.sum()))
    final_labels[uncertain_mask] = 0

    log('Final counts cortex/medulla/pelvis: %d %d %d' % (
        int(((final_labels == 2) | (final_labels == 3)).sum()),
        int(((final_labels == 4) | (final_labels == 5)).sum()),
        int(((final_labels == 6) | (final_labels == 7)).sum())))

    whole_kidney = (gc_filled > 0).astype(np.uint8)

    tissue_curves = {}
    for name, vals in [('cortex', (2, 3)), ('medulla', (4, 5)), ('pelvis', (6, 7))]:
        m = np.isin(final_labels, vals)
        tissue_curves[name] = recon[m].mean(axis=0) if m.any() else None

    if output_dir is not None:
        export_all_outputs(
            recon, final_labels, whole_kidney,
            dicom_list, spacing, output_dir,
            temp_res=temp_res, time_index=None,
        )
        pdf_path = os.path.join(output_dir, 'qa_report.pdf')
        write_qa_pdf(
            pdf_path,
            log_lines=log.lines,
            recon=recon,
            temp_res=temp_res,
            final_labels=final_labels,
            whole_kidney=whole_kidney,
            pca_map=pca_map,
            curves_by_tissue=tissue_curves,
            diag={
                'hole_fill_added': hole_fill_added,
                'hilum_removed': hilum_removed,
                'brim': brim,
                'uncertain': uncertain_mask,
            },
            time_index=None,
            pad_ap=3,
        )

    return recon, final_labels