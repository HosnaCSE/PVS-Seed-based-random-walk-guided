"""Minimal dependency-free NIfTI-1 reader/writer (.nii / .nii.gz).
Output files reuse the input header, so geometry (sform/qform, voxel size) is preserved exactly."""
import gzip, struct
import numpy as np

DT = {2: np.uint8, 4: np.int16, 8: np.int32, 16: np.float32, 64: np.float64,
      256: np.int8, 512: np.uint16, 768: np.uint32}


def _open(p):
    return gzip.open(p, 'rb') if str(p).endswith('.gz') else open(p, 'rb')


def load(p):
    """Return dict(data=ndarray, hdr=header bytes, e=endianness, pix=voxel size, dt=datatype code)."""
    raw = _open(p).read()
    e = '<' if struct.unpack('<i', raw[:4])[0] == 348 else '>'
    if struct.unpack(e + 'i', raw[:4])[0] != 348:
        raise ValueError(f'{p}: not a NIfTI-1 file')
    dim = struct.unpack(e + '8h', raw[40:56])
    dt = struct.unpack(e + 'h', raw[70:72])[0]
    if dt not in DT:
        raise ValueError(f'{p}: unsupported NIfTI datatype {dt}')
    pix = struct.unpack(e + '8f', raw[76:108])
    off = int(struct.unpack(e + 'f', raw[108:112])[0])
    slope, inter = struct.unpack(e + '2f', raw[112:120])
    shape = dim[1:1 + dim[0]]
    a = np.frombuffer(raw, dtype=np.dtype(DT[dt]).newbyteorder(e), count=int(np.prod(shape)), offset=off)
    a = a.reshape(shape, order='F')
    if slope not in (0, 1) or inter != 0:
        a = a * slope + inter
    return dict(data=np.array(a), hdr=raw[:off], e=e, pix=pix[1:4], dt=dt)


def save_mask(p, data, ref):
    """Save a binary mask as uint8 using the reference header (geometry preserved)."""
    h = bytearray(ref['hdr']); e = ref['e']
    h[70:72] = struct.pack(e + 'h', 2); h[72:74] = struct.pack(e + 'h', 8)
    h[112:120] = struct.pack(e + '2f', 1.0, 0.0)
    h[108:112] = struct.pack(e + 'f', float(len(h)))
    body = np.asarray(data, np.uint8).tobytes(order='F')
    with (gzip.open(p, 'wb') if str(p).endswith('.gz') else open(p, 'wb')) as f:
        f.write(bytes(h) + body)


def save_like(p, data, ref):
    """Save `data` with the reference image's header and ORIGINAL data type (e.g. int16 PVS labels)."""
    h = bytearray(ref['hdr']); e = ref['e']
    dt = struct.unpack(e + 'h', bytes(h[70:72]))[0]
    arr = np.asarray(data).astype(np.dtype(DT[dt]).newbyteorder(e))
    h[112:120] = struct.pack(e + '2f', 1.0, 0.0)
    with (gzip.open(p, 'wb') if str(p).endswith('.gz') else open(p, 'wb')) as f:
        f.write(bytes(h) + arr.tobytes(order='F'))


def same_grid(a, b):
    """True if two loaded images share shape and sform rows."""
    sa = struct.unpack(a['e'] + '12f', a['hdr'][280:328]); sb = struct.unpack(b['e'] + '12f', b['hdr'][280:328])
    return a['data'].shape == b['data'].shape and np.allclose(sa, sb, atol=1e-3)
