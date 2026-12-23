"""CPU face-photo projection onto an unchanged static textured glTF mesh.

MediaPipe observes fresh RGB pixels. Its learned Z coordinates are never used:
visibility comes only from the source triangles and an orthographic z buffer.
The original GLB binary is an exact prefix; a private material prevents UV
sharing with protected body triangles from changing their appearance.
"""
from __future__ import annotations

import copy
import hashlib
import io
import json
import math
import os
from pathlib import Path
import struct
import tempfile

import numpy as np
from PIL import Image, ImageDraw, ImageOps
from scipy.ndimage import distance_transform_edt, map_coordinates, gaussian_filter, zoom

VERSION = '1.10.0'
MAX_TEXTURE_SIDE = 8192
MAX_TEXTURE_PIXELS = 8192 * 8192
# Fold cover, in eye spans of the render: the band around the source's own eye
# and brow hulls, and how far behind the visible surface a texel may lie and
# still take the photo (a brow fold's underside, the lid band under it).
COVER_BAND, COVER_DEPTH = .15, .05
# The same for the underside of the nose, whose nostril rims lie deeper.
NOSE_BAND, NOSE_DEPTH = .06, .15
# A non-skin blob of the source render that touches the eyes or brows and stays
# within this many eye spans of them is mesh paint (a painted brow block, a lash
# flap), not hair: it does not veto the projection. A fringe reaches farther.
VETO_REACH = .25
# Outward feather, in eye spans: clearance kept from non-skin (photo border,
# background, hair); eyes, brows and lips within FEATURE_REACH do not count as
# non-skin.
SILHOUETTE_MARGIN = .1
FEATURE_REACH = .25
# The outward feather needs skin that continues beyond the oval. That holds only
# across the forehead; from the temples down the oval is the root of the ears and
# the jaw edge, with ear and neck behind it. There the ramp lies this many eye
# spans inside the oval (brow tails and outer eye corners stay clear of it).
CONTOUR_INSET = .12
# Below this share of skin in the face oval of the source render, the segmenter
# did not recognise a painted face at all; then only hair vetoes the projection.
MIN_SOURCE_SKIN = .5
# Light balance: relative dimming at which a highlight takes the full skin colour.
HIGHLIGHT_DIMMING = .2
# Light balance: eyes, brows, lips and nostrils plus this margin (eye spans) are
# no shading; counted as such they brighten the skin around them into pale halos.
BALANCE_FEATURE_MARGIN = .06
# Light balance reaches full strength at this projection weight.
BALANCE_MASK_FLOOR = .05
# Coverage mask bytes: written by the projection, face area not written, elsewhere.
COVER_WRITTEN, COVER_MISSED, COVER_OUTSIDE = 255, 0, 128

FACE_OVAL = (10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288,
             397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136,
             172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109)
FOREHEAD_ARC = (21, 54, 103, 67, 109, 10, 338, 297, 332, 284, 251)
CONTOUR_ARC = (251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377, 152,
               148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21)
STABLE = (33, 133, 362, 263, 168, 1, 61, 291, 152)
# Eyes with brows and the outer lip contour: the seam blend never touches them.
FEATURES = {
    'left_eye_brow': (33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246,
                      70, 63, 105, 66, 107, 55, 65, 52, 53, 46),
    'right_eye_brow': (263, 249, 390, 373, 374, 380, 381, 382, 362, 398, 384, 385, 386, 387, 388, 466,
                       300, 293, 334, 296, 336, 285, 295, 282, 283, 276),
    'lips': (61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 409, 270, 269, 267, 0, 37, 39, 40, 185),
}
# Nostril rims and the base of the nose.
NOSE_BASE = (98, 97, 2, 326, 327, 19, 64, 294, 48, 278)
_DTYPES = {5120: 'i1', 5121: 'u1', 5122: '<i2', 5123: '<u2', 5125: '<u4', 5126: '<f4'}
_WIDTHS = {'SCALAR': 1, 'VEC2': 2, 'VEC3': 3, 'VEC4': 4}


class FaceTextureError(ValueError):
    """Unsupported input or an observation gate failed; no passthrough success."""


def _ref(doc, key, index):
    """Resolve a glTF index strictly; negative or non-integer indices are malformed."""
    items = doc.get(key)
    if isinstance(index, bool) or not isinstance(index, int) or not isinstance(items, list) or not 0 <= index < len(items):
        raise FaceTextureError(f'Invalid glTF {key} reference: {index!r}')
    return items[index]


def _texture_image(doc, texture) -> int:
    """Prefer declared WebP; core sources remain PNG/JPEG fallbacks."""
    if 'source' in texture:
        image = _ref(doc, 'images', texture['source'])
        if image.get('mimeType') not in ('image/png', 'image/jpeg'):
            raise FaceTextureError('Core texture source must be PNG/JPEG')
    if 'extensions' in texture:
        extensions = texture['extensions']
        if not isinstance(extensions, dict) or set(extensions) != {'EXT_texture_webp'}:
            raise FaceTextureError('Only EXT_texture_webp texture extensions are supported')
        if 'EXT_texture_webp' not in doc.get('extensionsUsed', []):
            raise FaceTextureError('EXT_texture_webp must be listed in extensionsUsed')
        webp = extensions['EXT_texture_webp']
        if not isinstance(webp, dict):
            raise FaceTextureError('Invalid EXT_texture_webp texture source')
        index = webp.get('source')
        if _ref(doc, 'images', index).get('mimeType') != 'image/webp':
            raise FaceTextureError('EXT_texture_webp source must be image/webp')
        return index
    index = texture.get('source')
    if _ref(doc, 'images', index).get('mimeType') not in ('image/png', 'image/jpeg'):
        raise FaceTextureError('Core texture source must be PNG/JPEG')
    return index


def _srgb_to_linear(values):
    c = np.asarray(values, dtype=np.float64) / 255
    return np.where(c <= .04045, c / 12.92, ((c + .055) / 1.055) ** 2.4)


def _linear_to_srgb(values):
    linear = np.clip(values, 0, None)
    return 255 * np.where(linear <= .0031308, linear * 12.92, 1.055 * linear ** (1 / 2.4) - .055)


def parse_glb(raw):
    if len(raw) < 28:
        raise FaceTextureError('Truncated GLB')
    magic, version, length = struct.unpack_from('<4sII', raw)
    if magic != b'glTF' or version != 2 or length != len(raw):
        raise FaceTextureError('Expected a complete glTF 2.0 binary container')
    chunks = []
    offset = 12
    while offset < length:
        if offset + 8 > length:
            raise FaceTextureError('Truncated GLB chunk header')
        size, kind = struct.unpack_from('<II', raw, offset)
        offset += 8
        if size % 4 or offset + size > length:
            raise FaceTextureError('Invalid GLB chunk length')
        chunks.append((kind, raw[offset:offset + size]))
        offset += size
    if len(chunks) != 2 or [x[0] for x in chunks] != [0x4E4F534A, 0x004E4942]:
        raise FaceTextureError('Expected exactly embedded JSON and BIN GLB chunks')
    try:
        doc = json.loads(chunks[0][1])
    except (ValueError, UnicodeError) as exc:
        raise FaceTextureError('Invalid GLB JSON') from exc
    return doc, chunks[1][1]


def accessor_array(doc, binary, index):
    accessor = _ref(doc, 'accessors', index)
    if accessor.get('sparse') or 'bufferView' not in accessor:
        raise FaceTextureError('Sparse or missing-buffer accessors are unsupported')
    view = _ref(doc, 'bufferViews', accessor['bufferView'])
    if view.get('buffer', 0) != 0 or view.get('extensions'):
        raise FaceTextureError('External or compressed accessor buffers are unsupported')
    try:
        dtype = np.dtype(_DTYPES[accessor['componentType']])
        width = _WIDTHS[accessor['type']]
    except KeyError as exc:
        raise FaceTextureError('Unsupported accessor type') from exc
    count = int(accessor['count'])
    stride = int(view.get('byteStride', dtype.itemsize * width))
    local = int(accessor.get('byteOffset', 0))
    start = int(view.get('byteOffset', 0)) + local
    extent = (count - 1) * stride + width * dtype.itemsize if count else 0
    if count < 0 or local < 0 or stride < width * dtype.itemsize or start < 0 or local + extent > view['byteLength'] or start + extent > len(binary):
        raise FaceTextureError('Accessor falls outside its buffer view')
    values = np.ndarray((count, width), dtype=dtype, buffer=binary,
                        offset=start, strides=(stride, dtype.itemsize))
    if accessor.get('normalized') and dtype.kind in 'iu':
        values = values.astype(np.float64) / np.iinfo(dtype).max
        if dtype.kind == 'i':
            values = np.maximum(values, -1)
    return values[:, 0] if width == 1 else values


def _node_matrix(node):
    if 'matrix' in node:
        matrix = np.asarray(node['matrix'], dtype=float).reshape(4, 4, order='F')
    else:
        x, y, z, w = node.get('rotation', [0, 0, 0, 1])
        if not np.isclose(x*x + y*y + z*z + w*w, 1, atol=1e-5):
            raise FaceTextureError('Invalid node rotation quaternion')
        rotation = np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
                             [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
                             [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])
        matrix = np.eye(4)
        matrix[:3, :3] = rotation @ np.diag(node.get('scale', [1, 1, 1]))
        matrix[:3, 3] = node.get('translation', [0, 0, 0])
    if not np.isfinite(matrix).all() or np.linalg.det(matrix[:3, :3]) <= 0 or not np.allclose(matrix[3], [0, 0, 0, 1]):
        raise FaceTextureError('Nonfinite, reflected or non-affine source transform')
    return matrix


def read_source(path):
    """Load a supported source; malformed glTF never escapes as a bare KeyError."""
    try:
        return _read_source(path)
    except (KeyError, IndexError, TypeError, AttributeError) as exc:
        raise FaceTextureError(f'Malformed glTF document: {exc!r}') from exc


def _read_source(path):
    raw = Path(path).read_bytes()
    doc, binary = parse_glb(raw)
    if doc.get('asset', {}).get('version') != '2.0':
        raise FaceTextureError('Expected glTF version 2.0')
    if doc.get('skins') or doc.get('animations'):
        raise FaceTextureError('Source must be static and unskinned; animations/skins are unsupported')
    if doc.get('extensions'):
        raise FaceTextureError('Global glTF extensions are unsupported')
    for name in doc.get('extensionsRequired', []):
        if name != 'EXT_texture_webp':
            raise FaceTextureError(f'Unsupported required glTF extension: {name}')
        if name not in doc.get('extensionsUsed', []):
            raise FaceTextureError(f'Required glTF extension missing from extensionsUsed: {name}')
    buffers = doc.get('buffers', [])
    if len(buffers) != 1 or 'uri' in buffers[0] or buffers[0]['byteLength'] > len(binary):
        raise FaceTextureError('Expected one embedded geometry buffer')
    for view in doc.get('bufferViews', []):
        if view.get('extensions') or view.get('buffer', 0) != 0:
            raise FaceTextureError('Compressed/external buffer views are unsupported')
    images = []
    for image in doc.get('images', []):
        if 'uri' in image or 'bufferView' not in image or image.get('extensions') or image.get('mimeType') not in ('image/png', 'image/jpeg', 'image/webp'):
            raise FaceTextureError('Only embedded PNG/JPEG/WebP images without extensions are supported')
        view = _ref(doc, 'bufferViews', image['bufferView'])
        start = int(view.get('byteOffset', 0))
        stop = start + int(view['byteLength'])
        if start < 0 or stop > len(binary):
            raise FaceTextureError('Image outside embedded buffer')
        data = binary[start:stop]
        mime = image['mimeType']
        magic = {'image/png': data.startswith(b'\x89PNG\r\n\x1a\n'),
                 'image/jpeg': data.startswith(b'\xff\xd8\xff'),
                 'image/webp': data.startswith(b'RIFF') and data[8:12] == b'WEBP'}
        if not magic[mime]:
            raise FaceTextureError('Embedded image magic does not match mimeType')
        try:
            with Image.open(io.BytesIO(data)) as decoded:
                width, height = decoded.size
                if width <= 0 or height <= 0 or max(width, height) > MAX_TEXTURE_SIDE or width * height > MAX_TEXTURE_PIXELS:
                    raise FaceTextureError('Embedded image exceeds texture size limits')
                if decoded.format != {'image/png': 'PNG', 'image/jpeg': 'JPEG', 'image/webp': 'WEBP'}[mime]:
                    raise FaceTextureError('Embedded image format does not match mimeType')
                if getattr(decoded, 'n_frames', 1) != 1:
                    raise FaceTextureError('Animated embedded images are unsupported')
                decoded.load()
        except FaceTextureError:
            raise
        except (OSError, ValueError, SyntaxError, Image.DecompressionBombError) as exc:
            raise FaceTextureError(f'Embedded image cannot be decoded: {exc}') from exc
        images.append(data)
    for texture in doc.get('textures', []):
        _texture_image(doc, texture)
    meshes = doc.get('meshes', [])
    if len(meshes) != 1 or len(meshes[0].get('primitives', [])) != 1:
        raise FaceTextureError('This node requires one original static textured mesh with one primitive')
    primitive = meshes[0]['primitives'][0]
    if primitive.get('mode', 4) != 4 or primitive.get('targets') or primitive.get('extensions') or meshes[0].get('weights'):
        raise FaceTextureError('Only uncompressed, undeformed TRIANGLES are supported')
    if any(name.startswith(('JOINTS_', 'WEIGHTS_', 'COLOR_')) for name in primitive['attributes']):
        raise FaceTextureError('Skinning and vertex-color assets are unsupported')
    attributes = {name: accessor_array(doc, binary, index) for name, index in primitive['attributes'].items()}
    if 'POSITION' not in attributes or 'TEXCOORD_0' not in attributes:
        raise FaceTextureError('Source requires positions and original TEXCOORD_0')
    positions, uv = attributes['POSITION'], attributes['TEXCOORD_0']
    if positions.ndim != 2 or positions.shape[1] != 3 or uv.shape != (len(positions), 2) or any(len(a) != len(positions) or not np.isfinite(a).all() for a in attributes.values()):
        raise FaceTextureError('Invalid/nonfinite or inconsistent vertex attributes')
    if len(positions) < 3 or np.any(uv < -1e-6) or np.any(uv > 1 + 1e-6):
        raise FaceTextureError('Empty mesh or tiled/out-of-range UVs are unsupported for atlas painting')
    if 'indices' in primitive:
        index_doc = _ref(doc, 'accessors', primitive['indices'])
        if index_doc['componentType'] not in (5121, 5123, 5125) or index_doc['type'] != 'SCALAR' or index_doc.get('normalized'):
            raise FaceTextureError('Indices must be unsigned integer scalars')
        indices = accessor_array(doc, binary, primitive['indices']).astype(np.int64)
    else:
        indices = np.arange(len(positions))
    if len(indices) == 0 or len(indices) % 3 or indices.min() < 0 or indices.max() >= len(positions):
        raise FaceTextureError('Invalid triangle index table')
    triangles = indices.reshape(-1, 3)
    scenes, nodes = doc.get('scenes', []), doc.get('nodes', [])
    if len(scenes) != 1 or not nodes:
        raise FaceTextureError('Expected one explicit static scene')
    instances = []
    def visit(index, parent, ancestry):
        if index in ancestry:
            raise FaceTextureError('Cyclic node graph')
        node = _ref(doc, 'nodes', index)
        if node.get('skin') is not None or node.get('weights') or node.get('extensions'):
            raise FaceTextureError('Skinned, weighted or extended nodes are unsupported')
        matrix = parent @ _node_matrix(node)
        if 'mesh' in node:
            if node['mesh'] != 0:
                raise FaceTextureError('Unexpected mesh index')
            instances.append(matrix)
        for child in node.get('children', []):
            visit(child, matrix, (*ancestry, index))
    if doc.get('scene', 0) != 0:
        raise FaceTextureError('Invalid default scene')
    for root in scenes[0].get('nodes', []):
        visit(root, np.eye(4), ())
    if len(instances) != 1:
        raise FaceTextureError('Expected exactly one mesh instance')
    world = positions @ instances[0][:3, :3].T + instances[0][:3, 3]
    try:
        material = _ref(doc, 'materials', primitive['material'])
        color = material['pbrMetallicRoughness']['baseColorTexture']
        texture = _ref(doc, 'textures', color['index'])
        image_index = _texture_image(doc, texture)
    except (KeyError, FaceTextureError) as exc:
        raise FaceTextureError('Source requires an embedded base-color texture and material') from exc
    if material.get('extensions') or color.get('extensions') or color.get('texCoord', 0) != 0 or material.get('alphaMode', 'OPAQUE') != 'OPAQUE':
        raise FaceTextureError('Extended/transformed textures, alternate UVs and non-opaque materials are unsupported')
    factor = np.asarray(material['pbrMetallicRoughness'].get('baseColorFactor', [1, 1, 1, 1]), dtype=float)
    if factor.shape != (4,) or not np.isfinite(factor).all() or np.any(factor[:3] <= 0):
        raise FaceTextureError('Base-color factor cannot encode the portrait')
    sampler = _ref(doc, 'samplers', texture['sampler']) if 'sampler' in texture else {}
    try:
        with Image.open(io.BytesIO(images[image_index])) as image:
            atlas = np.array(image.convert('RGBA'))
    except (OSError, Image.DecompressionBombError) as exc:
        raise FaceTextureError('Embedded base-color image cannot be decoded') from exc
    return {'raw': raw, 'gltf': doc, 'binary': binary, 'images': images,
            'attributes': attributes, 'positions': world, 'uv': uv, 'triangles': triangles,
            'primitive': primitive, 'material': material, 'texture': texture,
            'atlas': atlas, 'factor': factor, 'sampler': sampler}


def read_photo(path):
    """Decode the reference photo as RGB; unreadable or oversized files are input errors."""
    try:
        with Image.open(path) as image:
            if image.width * image.height > MAX_TEXTURE_PIXELS:
                raise FaceTextureError('Reference photo exceeds ' + str(MAX_TEXTURE_PIXELS) + ' pixels')
            return np.array(ImageOps.exif_transpose(image).convert('RGB'))
    except FaceTextureError:
        raise
    except (OSError, ValueError, Image.DecompressionBombError) as error:
        raise FaceTextureError('Reference photo cannot be decoded: ' + str(error)) from None


def make_view(positions, resolution, yaw, bounds=None):
    angle = math.radians(yaw)
    rotation = np.array([[math.cos(angle), 0, -math.sin(angle)],
                         [0, 1, 0], [math.sin(angle), 0, math.cos(angle)]])
    camera = positions @ rotation.T
    if bounds is None:
        low, high = camera[:, :2].min(axis=0), camera[:, :2].max(axis=0)
        center = (low + high) / 2
        span = float(max(high - low) * 1.06)
        bounds = (center[0] - span/2, center[1] - span/2, center[0] + span/2, center[1] + span/2)
    x0, y0, x1, y1 = bounds
    if x1 <= x0 or y1 <= y0:
        raise FaceTextureError('Degenerate orthographic mesh bounds')
    xy = np.c_[(camera[:, 0] - x0) / (x1-x0) * resolution,
               (y1 - camera[:, 1]) / (y1-y0) * resolution]
    return {'xy': xy, 'depth': camera[:, 2], 'camera': camera,
            'bounds': list(bounds), 'rotation': rotation, 'resolution': resolution,
            'yaw_degrees': float(yaw)}


def _raster_batch(triangles, width, height, centers, budget=1 << 20):
    """Yield (triangle, pixel, barycentric) rows for pixel centers inside each triangle.

    Vectorized over triangles in chunks of about `budget` bounding-box samples.
    """
    triangles = np.asarray(triangles, dtype=np.float64).reshape(-1, 3, 2)
    low = np.maximum(np.floor(triangles.min(axis=1) - centers).astype(np.int64), 0)
    high = np.minimum(np.ceil(triangles.max(axis=1) - centers).astype(np.int64), [width-1, height-1])
    e1, e2 = triangles[:, 1]-triangles[:, 0], triangles[:, 2]-triangles[:, 0]
    determinant = e1[:, 0]*e2[:, 1] - e1[:, 1]*e2[:, 0]
    size = high - low + 1
    ids = np.flatnonzero((size > 0).all(axis=1) & (np.abs(determinant) >= 1e-10))
    counts = size[ids, 0] * size[ids, 1]
    ends = np.cumsum(counts)
    def rows(tri, offset):
        columns = size[tri, 0]
        points = low[tri] + np.c_[offset % columns, offset // columns]
        delta = points + centers - triangles[tri, 0]
        u = (delta[:, 0]*e2[tri, 1] - delta[:, 1]*e2[tri, 0]) / determinant[tri]
        v = (e1[tri, 0]*delta[:, 1] - e1[tri, 1]*delta[:, 0]) / determinant[tri]
        bary = np.c_[1-u-v, u, v]
        inside = (bary >= -1e-7).all(axis=1)
        return tri[inside], points[inside], bary[inside]
    first = 0
    while first < len(ids):
        done = ends[first-1] if first else 0
        last = max(int(np.searchsorted(ends, done + budget, side='right')), first + 1)
        chunk, chunk_counts = ids[first:last], counts[first:last]
        if len(chunk) == 1 and chunk_counts[0] > budget:
            # A triangle larger than the budget goes in bands of whole rows,
            # in the same row-major order as an unsplit chunk.
            columns, height_rows = size[chunk[0]]
            step = max(1, budget // columns)
            for row in range(0, height_rows, step):
                offset = np.arange(row*columns, min(row+step, height_rows)*columns)
                yield rows(np.full(len(offset), chunk[0]), offset)
        else:
            tri = np.repeat(chunk, chunk_counts)
            offset = np.arange(int(chunk_counts.sum())) - np.repeat(np.cumsum(chunk_counts) - chunk_counts, chunk_counts)
            yield rows(tri, offset)
        first = last


def _winners(keys, score, order):
    """Rows holding the highest score per key; ties keep the lowest order.

    This equals sequential first-wins updates with a strict `score > best` test.
    """
    if not len(keys):
        return np.zeros(0, dtype=np.int64)
    sort = np.lexsort((order, -score, keys))
    sorted_keys = keys[sort]
    return sort[np.r_[True, sorted_keys[1:] != sorted_keys[:-1]]]


def _interpolate(bary, values):
    return np.einsum('ij,ij...->i...', bary, values)


def _texture_rgb(source, uv, atlas):
    height, width = atlas.shape[:2]
    coords = uv * [width, height] - .5
    # glTF's default wrapping is REPEAT. Clamp/mirror are handled per axis,
    # then bilinear neighbors use exactly the same wrapping at texture edges.
    indices = np.floor(coords).astype(int)
    fraction = coords - indices
    def wrapped(values, size, mode):
        if mode == 10497:
            return values % size
        if mode == 33071:
            return values.clip(0, size-1)
        if mode == 33648:
            values = values % (2*size)
            return np.where(values < size, values, 2*size-1-values)
        raise FaceTextureError('Unsupported texture wrap mode')
    x0 = wrapped(indices[:, 0], width, source['sampler'].get('wrapS', 10497))
    x1 = wrapped(indices[:, 0]+1, width, source['sampler'].get('wrapS', 10497))
    y0 = wrapped(indices[:, 1], height, source['sampler'].get('wrapT', 10497))
    y1 = wrapped(indices[:, 1]+1, height, source['sampler'].get('wrapT', 10497))
    fx, fy = fraction[:, 0:1], fraction[:, 1:2]
    rgb = (atlas[y0, x0, :3]*(1-fx)*(1-fy) + atlas[y0, x1, :3]*fx*(1-fy)
           + atlas[y1, x0, :3]*(1-fx)*fy + atlas[y1, x1, :3]*fx*fy)
    factor = source['factor'][:3]
    if np.all(factor == 1):
        return rgb
    # glTF multiplies baseColorFactor with the linear (decoded sRGB) texel.
    return _linear_to_srgb(_srgb_to_linear(rgb) * factor)


def render_albedo(source, view, face_atlas=None, selected=None, atlases=None, assignment=None):
    """Z-buffered orthographic albedo render.

    Each triangle samples `atlases[assignment[t]]`; `face_atlas`/`selected` is the
    two-atlas shorthand (original atlas for unselected triangles).
    """
    if atlases is None:
        atlases = [source['atlas']] if face_atlas is None else [source['atlas'], face_atlas]
        assignment = None if face_atlas is None else np.asarray(selected, dtype=np.int64)
    resolution = view['resolution']
    rgb = np.full((resolution, resolution, 3), 245, dtype=np.uint8)
    depth = np.full((resolution, resolution), -np.inf)
    owners = np.full((resolution, resolution), -1, dtype=np.int32)
    triangles = source['triangles']
    projected = view['xy'][triangles]
    candidates = np.flatnonzero((projected.max(axis=1) >= 0).all(axis=1)
                                & (projected.min(axis=1) <= resolution).all(axis=1))
    parts = []
    for local, points, bary in _raster_batch(projected[candidates], resolution, resolution, .5):
        tri = candidates[local]
        z = _interpolate(bary, view['depth'][triangles[tri]])
        keys = points[:, 1]*resolution + points[:, 0]
        keep = _winners(keys, z, tri)
        parts.append((keys[keep], z[keep], tri[keep], bary[keep]))
    if parts:
        keys, z, tri, bary = (np.concatenate(column) for column in zip(*parts))
        keep = _winners(keys, z, tri)
        keys, z, tri, bary = keys[keep], z[keep], tri[keep], bary[keep]
        py, px = np.divmod(keys, resolution)
        uv = _interpolate(bary, source['uv'][triangles[tri]])
        which = np.zeros(len(tri), dtype=np.int64) if assignment is None else assignment[tri]
        values = np.empty((len(tri), 3))
        for index, atlas in enumerate(atlases):
            rows = which == index
            if rows.any():
                values[rows] = _texture_rgb(source, uv[rows], atlas)
        rgb[py, px] = np.rint(values.clip(0, 255)).astype(np.uint8)
        depth[py, px] = z
        owners[py, px] = tri
    return {'rgb': rgb, 'depth': depth, 'owners': owners, 'view': view}


def _resize(rgb, width, height, mask=False):
    return np.array(Image.fromarray(rgb).resize((max(1, int(width)), max(1, int(height))),
                    Image.Resampling.BILINEAR if mask else Image.Resampling.LANCZOS))


def _face_box(landmarks, width, height):
    xy = landmarks[:468, :2] * [width, height]
    low, high = xy.min(axis=0), xy.max(axis=0)
    center, size = (low+high)/2, max(high-low)*1.65
    box = (max(0, int(center[0]-size/2)), max(0, int(center[1]-size/2)),
           min(width, int(math.ceil(center[0]+size/2))), min(height, int(math.ceil(center[1]+size/2))))
    if min(box[2]-box[0], box[3]-box[1]) < 16:
        raise FaceTextureError('Detected face crop is too small')
    return box


def detect_face(detector, mp, rgb, label, locate_only=False, mesh_render=False):
    """Search/refine RGB crops; every result is remapped to the actual image.

    `locate_only` marks a detection that merely places a re-render camera: an
    implausible refinement then keeps the initial face instead of failing.
    `mesh_render` marks a render of the single source mesh: a second face there
    must be confirmed in its own crop. A photo refuses every second face.
    """
    height, width = rgb.shape[:2]
    if min(height, width) < 32:
        raise FaceTextureError(label + ': image is too small for face detection (minimum 32 pixels per side)')
    attempts = []
    eye_span = lambda lm: float(np.linalg.norm((lm[263, :2]-lm[33, :2])*[width, height]))
    def confirmed(image, lm, kind):
        # A large view can report a second "face" on body texture (e.g. a chest
        # under a small full-body head). A real face is found again in its own crop.
        try:
            box = _face_box(lm, width, height)
        except FaceTextureError:
            return False
        again = detect(image, box, kind+'_confirmation', confirm=False)
        return any(np.linalg.norm((other[1, :2]-lm[1, :2])*[width, height]) < .35*eye_span(lm) for other in again)
    def detect(image, box, kind, target=1024, confirm=True):
        x0, y0, x1, y1 = box
        patch = image[y0:y1, x0:x1]
        scale = target/max(patch.shape[:2])
        pixels = _resize(patch, round(patch.shape[1]*scale), round(patch.shape[0]*scale))
        result = detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(pixels)))
        attempts.append({'kind': kind, 'box_pixels': list(box), 'input_size': [pixels.shape[1], pixels.shape[0]], 'face_count': len(result.face_landmarks)})
        found = []
        for raw in result.face_landmarks:
            lm = np.asarray([[p.x, p.y, p.z] for p in raw], dtype=float)
            if len(lm) < 468 or not np.isfinite(lm).all():
                raise FaceTextureError(label + ': invalid face landmarks')
            lm[:, 0] = (x0 + lm[:, 0]*(x1-x0))/width
            lm[:, 1] = (y0 + lm[:, 1]*(y1-y0))/height
            lm[:, 2] *= (x1-x0)/width
            # MediaPipe can report the same face twice in one view (noses a
            # pixel apart). That is one face, not a second person.
            if not any(np.linalg.norm((lm[1, :2]-old[1, :2])*[width, height]) < .35*eye_span(old) for old in found):
                found.append(lm)
        if len(found) > 1 and confirm and mesh_render:
            found = [lm for lm in found if confirmed(image, lm, kind)]
        if len(found) > 1 and confirm:
            raise FaceTextureError(label + ': multiple faces are unsupported')
        return found
    def search(image, prefix):
        whole = (0, 0, width, height)
        found = detect(image, whole, prefix+'full_image', max(width, height))
        if not found:
            found = detect(image, whole, prefix+'rescaled_full_image', 1600)
        if not found:
            # Y-up source upper crops are tried before generic overlapping searches.
            unique = []
            boxes = [(width//4, 0, 3*width//4, height//2), (0, 0, width, height//2)]
            boxes += [(x, y, min(width, x+width//2), min(height, y+height//2))
                      for y in (0, height//4, height//2) for x in (0, width//4, width//2)]
            for box in boxes:
                for lm in detect(image, box, prefix+'overlapping_search_crop'):
                    span = np.linalg.norm((lm[263, :2]-lm[33, :2])*[width, height])
                    duplicate = any(np.linalg.norm((lm[1, :2]-old[1, :2])*[width, height]) < .35*span for old in unique)
                    if not duplicate:
                        unique.append(lm)
            found = unique
        return found
    image, prefix = rgb, ''
    found = search(image, prefix)
    if not found:
        # Saturated non-skin tones (e.g. cyan) hide small faces from the colour
        # detector. Landmarks are geometry, so luma observes the same face.
        image, prefix = np.repeat(np.rint(rgb @ [.299, .587, .114]).astype(np.uint8)[..., None], 3, axis=2), 'luminance_'
        found = search(image, prefix)
    if len(found) != 1:
        what = 'no usable face detected' if not found else str(len(found)) + ' separate faces detected, expected one'
        raise FaceTextureError(label + ': ' + what + '; use a matching frontal photo or correct source yaw')
    initial = found[0]
    box = _face_box(initial, width, height)
    refined = detect(image, box, prefix+'detected_bbox_refinement')
    chosen = refined[0] if refined else initial
    movement = np.linalg.norm((chosen[list(STABLE), :2]-initial[list(STABLE), :2])*[width, height], axis=1)
    rejected = bool(movement.max() > .4*eye_span(chosen))
    if rejected and not locate_only:
        raise FaceTextureError(label + ': crop refinement changed the face implausibly')
    if rejected:
        # A beard hides the chin of a small full-body face, so landmark 152 can
        # jump between crops. Locating the head tolerates that; registration
        # uses the strict detection on the native head re-render.
        chosen = initial
    span = eye_span(chosen)
    # A locating detection only places the native head re-render, which
    # extends past the image border and repeats both checks strictly.
    if span < 12 and not locate_only:
        raise FaceTextureError(label + ': native outer-eye span is below 12 pixels')
    if (np.any(chosen[[33, 263, 152], :2] <= 0) or np.any(chosen[[33, 263, 152], :2] >= 1)) and not locate_only:
        raise FaceTextureError(label + ': registration anchors outside the image')
    eye = chosen[263, :2]-chosen[33, :2]
    lateral = abs(np.dot(chosen[1, :2]-(chosen[263, :2]+chosen[33, :2])/2, eye/np.linalg.norm(eye)))/np.linalg.norm(eye)
    if lateral > .4:
        raise FaceTextureError(label + ': face is too oblique for planar photo registration')
    return chosen, _face_box(chosen, width, height), {'face_count': 1, 'attempts': attempts,
            'eye_span_pixels': span, 'refinement_used': bool(refined) and not rejected,
            'refinement_rejected': rejected,
            'refinement_max_pixels': float(movement.max()), 'nose_lateral_eye_fraction': float(lateral)}


def semantic_skin(segmenter, mp, pixels):
    """Infer body/face skin and hair confidence without a face-oval restriction."""
    result = segmenter.segment(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(pixels)))
    masks = result.confidence_masks
    if masks is None or len(masks) != 6:
        raise FaceTextureError('Expected six selfie segmentation classes')
    skin = np.asarray(masks[2].numpy_view()).copy() + np.asarray(masks[3].numpy_view())
    hair = np.asarray(masks[1].numpy_view()).copy()
    if not np.isfinite(skin).all() or not np.isfinite(hair).all():
        raise FaceTextureError('Nonfinite semantic masks')
    return skin.astype(np.float32).clip(0, 1), hair.astype(np.float32).clip(0, 1)


def feature_band_distance(landmarks, shape, groups=(FEATURES['left_eye_brow'], FEATURES['right_eye_brow'])):
    """Distance (eye spans) of every pixel to the hulls of these landmark groups (default: eyes+brows)."""
    height, width = shape[:2]
    points = landmarks[:, :2]*[width, height]
    span = float(np.linalg.norm(points[263]-points[33]))
    features = Image.new('L', (width, height))
    draw = ImageDraw.Draw(features)
    for ids in groups:
        draw.polygon(_hull(points[list(ids)]), fill=255)
    return distance_transform_edt(np.asarray(features) == 0)/max(span, 1e-9), span


def release_feature_veto(semantic, landmarks):
    """Pixels whose semantic veto is mesh paint on the eyes or brows, not hair.

    The segmenter reads a mesh's dark painted brow block or lash flap as hair,
    so the projection would skip it and leave it next to the photo's brow. A
    veto blob (semantic < .5) that touches the eye+brow hulls (within .05 eye
    spans) and stays within VETO_REACH eye spans of them is released (dilated
    by two pixels); hair over the brows reaches the hairline and keeps its veto.
    """
    from scipy.ndimage import binary_dilation, label
    distance, _ = feature_band_distance(landmarks, semantic.shape)
    veto = semantic < .5
    labels, count = label(veto)
    reach = np.zeros(count+1)
    np.maximum.at(reach, labels.ravel(), distance.ravel())
    touching = np.zeros(count+1, dtype=bool)
    touching[np.unique(labels[veto & (distance < .05)])] = True
    touching[0] = False
    isolated = touching & (reach < VETO_REACH)
    if not isolated.any():
        return np.zeros(semantic.shape, dtype=np.float32), 0
    return binary_dilation(isolated[labels], iterations=2).astype(np.float32), int(isolated.sum())


def face_oval_weight(inside, semantic, landmarks, span, feather, outward):
    """Oval part of the projection weight (0..1) for every pixel.

    With `outward` false, weight is 0 on the face-oval boundary and rises to 1
    at `feather` eye spans inside it. With `outward` true, weight fades to 0
    over `feather` eye spans beyond the forehead edge of the oval. Along the
    temples, ears and jaw it is 0 from the oval outward (ears and neck are skin
    to the segmenter, but not face) and 1 from `CONTOUR_INSET` eye spans inside.
    It keeps `SILHOUETTE_MARGIN` eye spans clear of non-skin pixels outside the
    eye, brow and lip zone (`FEATURE_REACH`).
    """
    border = max(1, feather*span)
    if not outward:
        return np.clip(distance_transform_edt(inside)/border, 0, 1)
    inside = np.asarray(inside, dtype=bool)
    if not inside.any():
        return np.zeros(inside.shape, dtype=np.float64)
    height, width = inside.shape
    ramp = np.clip(1-distance_transform_edt(~inside)/border, 0, 1)
    def arc_distance(ids):
        line = Image.new('L', (width, height), 255)
        ImageDraw.Draw(line).line([tuple(p) for p in landmarks[list(ids), :2]*[width, height]], fill=0)
        # A photo cropped at the forehead has no pixel of that arc.
        return distance_transform_edt(np.asarray(line)) if not np.asarray(line).all() else np.full(inside.shape, np.inf)
    behind = ~inside & (arc_distance(CONTOUR_ARC) <= arc_distance(FOREHEAD_ARC))
    if behind.any():
        ramp = ramp*np.clip(distance_transform_edt(~behind)/max(1., CONTOUR_INSET*span), 0, 1)
    features = Image.new('L', (width, height))
    draw = ImageDraw.Draw(features)
    for ids in FEATURES.values():
        draw.polygon(_hull(landmarks[list(ids), :2]*[width, height]), fill=255)
    feature_bg = np.asarray(features) == 0
    near_features = (distance_transform_edt(feature_bg) < FEATURE_REACH*span
                     if not feature_bg.all() else np.zeros(inside.shape, dtype=bool))
    blocked = (semantic < .5) & ~near_features
    if not np.any(blocked):
        return ramp
    guard = np.clip(distance_transform_edt(~blocked)/max(1., SILHOUETTE_MARGIN*span), 0, 1)
    return ramp*guard


def semantic_face_mask(segmenter, mp, rgb, landmarks, box, feather, release_features=False, outward=False, surface=None):
    """Projection weight of every pixel: face oval x skin, not hair.

    `release_features` (the source render only) lifts the veto of mesh paint on
    the eyes and brows (`release_feature_veto`); the returned semantics stay the
    segmenter's, since that paint is not skin. `surface` (the source render
    only: pixels with mesh) replaces the skin score inside the oval when the
    segmenter recognises less than `MIN_SOURCE_SKIN` of it; hair still vetoes.
    """
    height, width = rgb.shape[:2]
    skin, hair = semantic_skin(segmenter, mp, rgb)
    skin, hair = _resize(skin, width, height, True), _resize(hair, width, height, True)
    x0, y0, x1, y1 = box
    patch = rgb[y0:y1, x0:x1]
    scale = 1024/max(patch.shape[:2])
    local_skin, local_hair = semantic_skin(segmenter, mp, _resize(patch, round(patch.shape[1]*scale), round(patch.shape[0]*scale)))
    skin[y0:y1, x0:x1] = _resize(local_skin, x1-x0, y1-y0, True)
    hair[y0:y1, x0:x1] = _resize(local_hair, x1-x0, y1-y0, True)
    oval = Image.new('L', (width, height))
    polygon = landmarks[list(FACE_OVAL), :2]*[width, height]
    ImageDraw.Draw(oval).polygon([tuple(p) for p in polygon], fill=255)
    inside = np.asarray(oval) > 0
    span = np.linalg.norm((landmarks[263, :2]-landmarks[33, :2])*[width, height])
    not_hair = np.clip((.35-hair)/.25, 0, 1)
    semantic = np.clip((skin-.35)/.4, 0, 1) * not_hair
    skin_share = float((semantic[inside] > .5).mean()) if inside.any() else 0.
    unrecognised = surface is not None and skin_share < MIN_SOURCE_SKIN
    if unrecognised:
        # Flat painted skin is no "skin" to the segmenter and would leave the
        # projection in patches. The landmarks found the face; the oval is it.
        semantic = np.where(inside & surface, not_hair, semantic)
    oval_weight = face_oval_weight(inside, semantic, landmarks, span, feather, outward)
    released = None
    if release_features:
        released, blobs = release_feature_veto(semantic, landmarks)
        mask = (oval_weight*np.maximum(semantic, released)).astype(np.float32)
    else:
        mask = (oval_weight*semantic).astype(np.float32)
    if (mask > .25).sum() < 16:
        raise FaceTextureError('Face semantics contain no usable skin region')
    report = {'skin_classes': [2, 3], 'hair_class': 1, 'face_oval_landmarks': list(FACE_OVAL),
              'usable_face_pixels': int((mask > .25).sum()), 'feather_eye_fraction': float(feather),
              'feather_outward': bool(outward)}
    report['skin_share_of_oval'] = skin_share
    if surface is not None:
        report['skin_not_recognised'] = unrecognised
    if outward:
        report['contour_inset_eye_fraction'] = CONTOUR_INSET
        report['silhouette_margin_eye_fraction'] = SILHOUETTE_MARGIN
        report['feature_reach_eye_fraction'] = FEATURE_REACH
    if released is not None:
        report['released_feature_veto'] = {'blobs': blobs, 'pixels': int(((released > 0) & (semantic < .5)).sum()),
                                           'reach_eye_fraction': VETO_REACH}
    return mask, semantic.astype(np.float32), report


def recolor_skin(source, full_render, skin, hair, source_rgb, source_mask,
                 photo, photo_mask, strength):
    """Recolour original texels in linear light using a robust rendered skin model.

    Distance is the maximum coordinate deviation in log(R/G), log(B/G),
    log(luminance), divided by 1.4826*MAD (floors .06, .06, .12 for uniform
    samples). Chroma separates skin from olive cloth even with broad shading.
    Redder-than-model deviations count a quarter (the generator's shift is the
    error), brighter ones a third. Only the colour moves; every texel keeps its
    luminance. Weight is one through 1.5 spreads, then a smoothstep to zero at
    3.5; where it is nonzero it is lifted to a 1.5-texel blur against speckles.
    The linear-RGB median is also recorded. Model and texels both include
    baseColorFactor; encode back after dividing it out, as in paint_atlas.
    """
    if not np.isfinite(strength) or not 0 <= strength <= 1:
        raise FaceTextureError('skin_recolor must be finite and in [0,1]')
    original = source['atlas']
    if not strength:
        return original, {}
    region = (skin > .6) & (hair < .1) & (full_render['owners'] >= 0)
    if not region.any():
        raise FaceTextureError('Skin recolour requires confident owned mesh skin pixels')
    if not (source_mask > .5).any() or not (photo_mask > .5).any():
        raise FaceTextureError('Skin recolour requires usable source and photo skin pixels')
    samples = _srgb_to_linear(full_render['rgb'])[region]
    median = np.median(samples, axis=0)
    def features(linear):
        safe = np.maximum(linear, 1e-6)
        return np.stack((np.log(safe[..., 0]/safe[..., 1]),
                         np.log(safe[..., 2]/safe[..., 1]),
                         np.log(safe @ np.array([.2126, .7152, .0722]))), axis=-1)
    sample_features = features(samples)
    center = np.median(sample_features, axis=0)
    mad = np.median(np.abs(sample_features-center), axis=0)
    spread = np.maximum(1.4826*mad, [.06, .06, .12])
    observed = np.median(_srgb_to_linear(source_rgb)[source_mask > .5], axis=0)
    target = np.median(_srgb_to_linear(photo)[photo_mask > .5], axis=0)
    gain = ((target/np.maximum(observed, 1e-6))**strength).clip(.5, 2)
    factor = source['factor'][:3]
    linear = _srgb_to_linear(original[..., :3])*factor
    deviation = (features(linear)-center)/spread
    # Generators shift skin toward red, so texels REDDER than the model are the
    # error itself: they get a four times wider tolerance on that side, while
    # less red texels (olive cloth, blond hair) keep the tight one.
    deviation[..., 0] = np.where(deviation[..., 0] > 0, deviation[..., 0]/4, deviation[..., 0])
    # Brighter skin (baked highlights on a scalp or forehead) is still skin;
    # darker texels keep the tight tolerance (dark leather, shadows in cloth).
    deviation[..., 2] = np.where(deviation[..., 2] > 0, deviation[..., 2]/3, deviation[..., 2])
    distance = np.max(np.abs(deviation), axis=2)
    t = ((distance-1.5)/2).clip(0, 1)
    weight = 1-t*t*(3-2*t)
    # Texels near the threshold would stay half recoloured and show as
    # speckles; a light blur lifts them to their neighbourhood. It never
    # spreads into texels the model rejected outright (cloth, hair stay exact).
    weight = np.where(weight > 0, np.maximum(weight, gaussian_filter(weight, 1.5)), 0)
    if original.shape[2] == 4:
        weight[original[..., 3] < 255] = 0
    atlas = original.copy()
    # Colour only: each texel keeps its own luminance. A plain per-channel gain
    # (up to x1.8 on green for a strongly red mesh) pushed bright orange texels
    # into clipping and left white blotches.
    luminance = np.array([.2126, .7152, .0722])
    shifted = linear*(1+(gain-1)*weight[..., None])
    shifted *= ((linear @ luminance)/np.maximum(shifted @ luminance, 1e-6))[..., None]
    changed = shifted/factor
    encoded = np.rint(_linear_to_srgb(changed).clip(0, 255)).astype(np.uint8)
    active = weight > 0
    atlas[active, :3] = encoded[active]
    report = dict(strength=float(strength), gain_rgb=gain.tolist(),
        mesh_skin_median_srgb=_linear_to_srgb(observed).tolist(),
        photo_skin_median_srgb=_linear_to_srgb(target).tolist(),
        model=dict(space='log(R/G), log(B/G), log(linear luminance); including baseColorFactor',
                   median_rgb_linear=median.tolist(), center=center.tolist(), mad=mad.tolist(),
                   spread=spread.tolist(), spread_scale=1.4826, spread_floor=[.06, .06, .12],
                   distance='maximum absolute coordinate deviation / spread',
                   weight='1 through 1.5 spreads, smoothstep to 0 at 3.5; redder side x1/4, brighter x1/3; lifted to a 1.5-texel blur where nonzero; colour only, luminance kept',
                   skin_threshold=.6, hair_threshold=.1, pixels=int(region.sum())),
        texels_weighted=int((weight > .5).sum()),
        texels_changed=int(np.any(atlas != original, axis=2).sum()), mean_weight=float(weight.mean()))
    return atlas, report


def _validate_photo_controls(light_balance, tone_match, brightness):
    for name, value, low, high in (('light_balance', light_balance, 0, 1),
                                  ('tone_match', tone_match, 0, 1), ('brightness', brightness, .5, 1.5)):
        if not np.isfinite(value) or not low <= value <= high:
            raise FaceTextureError(f'{name} must be finite and in [{low:g},{high:g}]')


def adjust_photo(photo, photo_mask, photo_lm, light_balance=0., tone_match=0., brightness=1.,
                 source_rgb=None, source_mask=None, source_skin_gain=None):
    """Balance broad illumination, match rendered skin, then scale in linear light.

    The default path deliberately does not decode/re-encode any photo pixels.
    Float sRGB output avoids quantization before the atlas's existing final rounding.
    """
    _validate_photo_controls(light_balance, tone_match, brightness)
    if light_balance == tone_match == 0 and brightness == 1:
        return photo, {}
    linear = _srgb_to_linear(photo).astype(np.float32)
    report = dict(light_balance=float(light_balance), tone_match=float(tone_match), brightness=float(brightness))
    height, width = photo.shape[:2]
    if light_balance:
        # Delighting: the projected photo must carry albedo, not its own light —
        # the 3D renderer shades the face again. Broad shading (side light, and
        # the darker cheek sides where the face turns away from the camera, which
        # reads as a shadow along the projection edge) is divided out of a
        # skin-only low pass and replaced by the median skin luminance. Features
        # are far smaller than the low pass and survive; nothing is mirrored, so
        # an asymmetric face stays asymmetric.
        region = photo_mask > .5
        if not region.any():
            raise FaceTextureError('Light balance requires usable photo skin pixels')
        features, span = feature_band_distance(photo_lm, photo.shape, (*FEATURES.values(), NOSE_BASE))
        if (region & (features > BALANCE_FEATURE_MARGIN)).any():
            region = region & (features > BALANCE_FEATURE_MARGIN)
        # Work at <=256 px; normalised convolution excludes background, hair,
        # eyes, brows, lips and nostrils from the estimate.
        scale = min(1., 256/max(height, width))
        weights = zoom(region.astype(np.float32), scale, order=1)
        sigma = max(.5, .25*span*scale)
        yy, xx = np.mgrid[:height, :width].astype(np.float32)
        def lowpass(rgb):
            luminance = rgb @ np.array([.2126, .7152, .0722], dtype=np.float32)
            small = zoom(luminance*region, scale, order=1)
            low = gaussian_filter(small, sigma)/np.maximum(gaussian_filter(weights, sigma), 1e-6)
            return map_coordinates(low, [yy*(low.shape[0]-1)/max(height-1, 1),
                                         xx*(low.shape[1]-1)/max(width-1, 1)], order=1, mode='nearest')
        low = lowpass(linear)
        reference = float(np.median(low[region]))
        # A low pass of the corrected photo is not the corrected low pass (the
        # gain varies within the kernel), so the estimate is refined in three
        # passes (a generated face view: p10/p90 of the broad shading .57 ->
        # .77 after one pass, .89 after three; left/right .73 -> .96).
        gain = np.ones((height, width), dtype=np.float32)
        for _ in range(3):
            current = low if _ == 0 else lowpass(linear*gain[..., None])
            gain = (gain*reference/np.maximum(current, 1e-6)).clip(.5, 2).astype(np.float32)
        gain = gaussian_filter(gain, 1).clip(.5, 2)
        # A broad highlight is pale: it adds the lamp's white to the skin. Dimmed
        # by luminance alone it turns grey, so where the gain darkens, the broad
        # colour also returns to the median skin colour (at equal luminance).
        luminance = np.array([.2126, .7152, .0722], dtype=np.float32)
        small_mass = np.maximum(gaussian_filter(weights, sigma), 1e-6)
        coordinates = [yy*(weights.shape[0]-1)/max(height-1, 1), xx*(weights.shape[1]-1)/max(width-1, 1)]
        broad = np.stack([map_coordinates(gaussian_filter(zoom(linear[..., c]*region, scale, order=1), sigma)/small_mass,
                                          coordinates, order=1, mode='nearest') for c in range(3)], axis=-1)
        chroma = np.maximum(broad, 1e-6)/np.maximum(broad @ luminance, 1e-6)[..., None]
        skin_chroma = np.median(linear[region], axis=0)
        skin_chroma = np.maximum(skin_chroma, 1e-6)/max(float(skin_chroma @ luminance), 1e-6)
        dimmed = _smoothstep((1-gain)/HIGHLIGHT_DIMMING)[..., None]
        # Full strength across the soft mask edge, not faded with it: a photo that
        # returns to its own light there shows a step, and the seam blend measures
        # the colour step on exactly those pixels.
        valid = np.clip(photo_mask/BALANCE_MASK_FLOOR, 0, 1).astype(np.float32)
        tint = (skin_chroma/chroma).clip(.5, 2)**(dimmed*light_balance*valid[..., None])
        gain = (1 + (gain**light_balance-1)*valid).astype(np.float32)
        # Report only: left/right of the landmark midline and the broad spread.
        points = photo_lm[[10, 168, 6, 1, 0, 13, 14, 152], :2]*[width, height]
        a, b = np.linalg.lstsq(np.c_[points[:, 1], np.ones(len(points))], points[:, 0], rcond=None)[0]
        residual = np.sqrt(np.mean((points[:, 0]-a*points[:, 1]-b)**2))
        left, right = region & (xx < a*yy+b), region & (xx > a*yy+b)
        def ratio(values):
            return float(values[left].mean()/max(float(values[right].mean()), 1e-6)) if left.any() and right.any() else 1.
        def spread(values):
            return float(np.percentile(values[region], 10)/max(float(np.percentile(values[region], 90)), 1e-6))
        report.update(midline=dict(a=float(a), b=float(b), residual_px=float(residual)),
                      balance_gain_range=[float(gain.min()), float(gain.max())],
                      cheek_ratio_before=ratio(low), shading_p10_p90_before=spread(low))
        tinted = linear*tint
        linear = (tinted*((linear @ luminance)/np.maximum(tinted @ luminance, 1e-6)*gain)[..., None]).astype(np.float32)
        after = lowpass(linear)
        report.update(cheek_ratio_after=ratio(after), shading_p10_p90_after=spread(after))
    if tone_match:
        # Target = the mesh's own face skin, i.e. exactly the skin the projected
        # face blends into. A ring around the face measured the wrong thing: on
        # generated meshes it is mostly the neck under the chin (baked shadow)
        # and the hairline (hair roots), both far darker than the face skin.
        region = source_mask > .5
        if not region.any() or not (photo_mask > .5).any():
            raise FaceTextureError('Tone match requires usable source and photo skin pixels')
        target = np.median(_srgb_to_linear(source_rgb).astype(np.float32)[region], axis=0)
        if source_skin_gain is not None:
            target *= source_skin_gain
        observed = np.median(linear[photo_mask > .5], axis=0)
        gain = (target/np.maximum(observed, 1e-6))**tone_match
        gain = gain.clip(.5, 2).astype(np.float32)
        linear *= gain
        report['tone'] = dict(target_rgb_linear=target.tolist(), photo_rgb_linear_before=observed.tolist(),
                              gain_rgb=gain.tolist(), target_region='source_face', target_pixels=int(region.sum()))
    linear = np.clip(linear*brightness, 0, 1)
    adjusted = _linear_to_srgb(linear).astype(np.float32)
    # Balance alone must leave every pixel outside its valid region byte-exact.
    if not tone_match and brightness == 1:
        untouched = photo_mask <= 0
        adjusted[untouched] = photo[untouched]
    return adjusted, report


def register_faces(source_lm, photo_lm, source_shape, photo_shape):
    source_points = source_lm[:468, :2]*[source_shape[1], source_shape[0]]
    photo_points = photo_lm[:468, :2]*[photo_shape[1], photo_shape[0]]
    ids = [33, 263, 152]
    eye_span = float(np.linalg.norm(source_points[263]-source_points[33]))
    first, second = source_points[263]-source_points[33], source_points[152]-source_points[33]
    area = abs(float(first[0]*second[1]-first[1]*second[0]))
    if area/eye_span**2 < .25:
        raise FaceTextureError('Outer-eye/chin registration anchors are nearly collinear')
    # The three fit anchors map exactly; only the remaining landmarks are evidence.
    diagnostic = [index for index in STABLE if index not in ids]
    affine = np.linalg.solve(np.c_[source_points[ids], np.ones(3)], photo_points[ids])
    singular = np.linalg.svd(affine[:2], compute_uv=False)
    if np.linalg.det(affine[:2]) <= 0 or singular[-1] <= 0 or singular[0]/singular[-1] > 2.5:
        raise FaceTextureError('Registration reverses orientation or stretches the face excessively')
    mapped = np.c_[source_points[diagnostic], np.ones(len(diagnostic))] @ affine
    residual = np.linalg.norm(mapped-photo_points[diagnostic], axis=1)
    photo_span = float(np.linalg.norm(photo_points[263]-photo_points[33]))
    rms = float(np.sqrt(np.mean(residual**2)))
    if rms/photo_span > .3:
        raise FaceTextureError('Independent stable landmark residual exceeds 30% of photo eye span')
    return affine, {'kind': 'outer-eye/chin affine; source render pixels to original photo pixels',
                    'fit_landmark_indices': ids, 'diagnostic_landmark_indices': diagnostic,
                    'affine_3x2': affine.tolist(), 'linear_singular_values': singular.tolist(),
                    'stable_residual_pixels': residual.tolist(), 'stable_rms_pixels': rms,
                    'stable_rms_photo_eye_fraction': rms/photo_span}


def _sample(mask, xy, order=1):
    return map_coordinates(mask, [xy[:, 1]-.5, xy[:, 0]-.5], order=order, mode='constant', cval=0)


def select_triangles(source, rendered, source_mask, photo_mask, affine):
    yy, xx = np.nonzero((source_mask > .05) & (rendered['owners'] >= 0))
    screen = np.c_[xx+.5, yy+.5]
    photo_xy = np.c_[screen, np.ones(len(screen))] @ affine
    valid = _sample(photo_mask, photo_xy) > .05
    owners = rendered['owners'][yy[valid], xx[valid]]
    selected = np.zeros(len(source['triangles']), dtype=bool)
    selected[np.unique(owners)] = True
    # The mesh winding is retained. Visible back-facing hair sheets or rear
    # triangles never become portrait triangles, even for double-sided sources.
    camera = rendered['view']['camera'][source['triangles']]
    normal = np.cross(camera[:, 1]-camera[:, 0], camera[:, 2]-camera[:, 0])
    length = np.linalg.norm(normal, axis=1)
    selected &= normal[:, 2] > .05*length
    if not selected.any() or selected.all():
        raise FaceTextureError('No isolated front-facing face triangles could be selected')
    return selected


def cover_triangles(source, rendered, source_mask, band, window):
    """Triangles of the eye/brow band whose centroid lies at most `window` behind the visible surface.

    Their facing does not matter: a brow fold's underside, a back-wound flap and
    the lid band under the fold are seen from slightly below, not from the front.
    """
    view, owners = rendered['view'], rendered['owners']
    triangles = source['triangles']
    centre = np.floor(view['xy'][triangles].mean(axis=1)).astype(np.int64)
    depth = view['depth'][triangles].mean(axis=1)
    height, width = owners.shape
    rows = np.flatnonzero((centre >= 0).all(axis=1) & (centre[:, 0] < width) & (centre[:, 1] < height))
    px, py = centre[rows, 0], centre[rows, 1]
    result = np.zeros(len(triangles), dtype=bool)
    result[rows] = (band[py, px] & (source_mask[py, px] > .05) & (owners[py, px] >= 0)
                    & (rendered['depth'][py, px]-depth[rows] <= np.broadcast_to(window, owners.shape)[py, px]))
    return result


def coverage_mask(source, rendered, landmarks, painted, window):
    """Per-texel coverage byte of the face atlas (see COVER_*).

    The face area holds every texel, of any triangle, whose surface point lies
    inside the source's face-oval landmarks and at most `window` behind the
    visible surface; `painted` > 0 marks the texels the projection wrote.
    """
    view, owners, depth = rendered['view'], rendered['owners'], rendered['depth']
    height, width = owners.shape
    oval = Image.new('L', (width, height))
    ImageDraw.Draw(oval).polygon([tuple(p) for p in landmarks[list(FACE_OVAL), :2]*[width, height]], fill=255)
    oval = np.asarray(oval) > 0
    rows, cols = np.nonzero(oval)
    triangles = source['triangles']
    xy = view['xy'][triangles]
    near = np.flatnonzero((xy[..., 0].max(axis=1) >= cols.min()) & (xy[..., 0].min(axis=1) <= cols.max()+1)
                          & (xy[..., 1].max(axis=1) >= rows.min()) & (xy[..., 1].min(axis=1) <= rows.max()+1))
    tex_height, tex_width = painted.shape
    result = np.full((tex_height, tex_width), COVER_OUTSIDE, dtype=np.uint8)
    tex = source['uv'][triangles[near]]*[tex_width, tex_height]-.5
    for local, points, bary in _raster_batch(tex, tex_width, tex_height, 0):
        face = near[local]
        screen = _interpolate(bary, view['xy'][triangles[face]])
        z = _interpolate(bary, view['depth'][triangles[face]])
        px, py = np.floor(screen[:, 0]).astype(int), np.floor(screen[:, 1]).astype(int)
        frame = (px >= 0) & (py >= 0) & (px < width) & (py < height)
        points, z, px, py = points[frame], z[frame], px[frame], py[frame]
        area = oval[py, px] & (owners[py, px] >= 0) & (depth[py, px]-z <= window)
        result[points[area, 1], points[area, 0]] = COVER_MISSED
    result[painted > 0] = COVER_WRITTEN
    return result


def _hull(points):
    """Convex hull (monotone chain), counter-clockwise, without repeated end point."""
    points = sorted(map(tuple, np.asarray(points, dtype=float)))
    def half(sequence):
        chain = []
        for point in sequence:
            while len(chain) >= 2 and ((chain[-1][0]-chain[-2][0])*(point[1]-chain[-2][1])
                                       - (chain[-1][1]-chain[-2][1])*(point[0]-chain[-2][0])) <= 0:
                chain.pop()
            chain.append(point)
        return chain
    lower, upper = half(points), half(reversed(points))
    return lower[:-1] + upper[:-1]


def _smoothstep(t):
    t = np.clip(t, 0, 1)
    return t*t*(3-2*t)


def feature_distance(photo_lm, photo_shape, affine, render_shape):
    """Render-space distance to the photo's eyes+brows and lips, in eye spans.

    The photo landmarks are mapped through the inverse registration, i.e. to
    where the projected features land on the source render.
    """
    height, width = render_shape[:2]
    linear_map, offset = np.asarray(affine[:2], dtype=float), np.asarray(affine[2], dtype=float)
    photo_points = photo_lm[:, :2]*[photo_shape[1], photo_shape[0]]
    landmarks = (photo_points-offset) @ np.linalg.inv(linear_map)
    span = float(np.linalg.norm(landmarks[263]-landmarks[33]))
    features = Image.new('L', (width, height))
    draw = ImageDraw.Draw(features)
    for ids in FEATURES.values():
        draw.polygon(_hull(landmarks[list(ids)]), fill=255)
    return distance_transform_edt(np.asarray(features) == 0)/span, span


def _render_mask(source_mask, photo_mask, affine, owners):
    """Projection amount (without strength) for every render pixel."""
    height, width = owners.shape
    yy, xx = np.mgrid[:height, :width]
    screen = np.c_[xx.ravel()+.5, yy.ravel()+.5]
    photo_xy = np.c_[screen, np.ones(len(screen))] @ affine
    return (source_mask*_sample(photo_mask, photo_xy).reshape(height, width)*(owners >= 0)).clip(0, 1)


def render_seam_delta_e(rgb, inside, source_skin, owners, distance, span, feather):
    """Colour step across the projection's skin edge as a viewer sees it in the render.

    Edge pixels are projected pixels (amount > .02) next to unprojected owned
    mesh skin, at least .15 eye spans from eyes, brows and lips. Per edge pixel
    the mean CIELAB colour of the fully projected pixels (amount > .9) within
    feather + .05 eye spans is compared with that of the unprojected skin within
    .05 eye spans (box windows), i.e. across the whole feather ramp.
    """
    from scipy.ndimage import uniform_filter
    surface = owners >= 0
    outside = surface & (inside <= .02) & (np.asarray(source_skin) > .5)
    full = surface & (inside > .9) & (distance > 0)
    edge = surface & (inside > .02) & (distance >= .15)
    near = np.zeros_like(outside)
    near[1:] |= outside[:-1]; near[:-1] |= outside[1:]; near[:, 1:] |= outside[:, :-1]; near[:, :-1] |= outside[:, 1:]
    edge &= near
    lab = _srgb_to_lab(rgb)
    def means(flags, radius):
        size = 2*int(round(radius))+1
        mass = uniform_filter(flags.astype(np.float64), size, mode='constant')
        total = np.stack([uniform_filter(lab[..., c]*flags, size, mode='constant') for c in range(3)], axis=-1)
        return total/np.maximum(mass, 1e-12)[..., None], mass > 0
    inner, has_inner = means(full, (feather+.05)*span)
    outer, has_outer = means(outside, .05*span)
    valid = edge & has_inner & has_outer
    if not valid.any():
        return {'samples': 0}
    delta = np.linalg.norm(inner[valid]-outer[valid], axis=1)
    return {'metric': 'CIE76 delta E, render: fully projected pixels within feather+.05 eye spans vs unprojected mesh skin within .05 eye spans',
            'samples': int(valid.sum()), 'p50': float(np.percentile(delta, 50)),
            'p95': float(np.percentile(delta, 95)), 'max': float(delta.max())}


# Seam blend geometry in eye spans of the render: low-pass sigma, band end beyond
# the feather, and the feature margin (gain one, then full band weight).
SEAM_SIGMA, SEAM_BAND = .1, .6
# Largest per-channel gain, and the smoothing of the carried step along the edge.
SEAM_MAX_GAIN, SEAM_CARRY_SIGMA = 2., .25


def seam_field(surface_rgb, owners, source_mask, source_skin, photo, photo_mask, photo_lm, affine, feather):
    """Per-pixel log gain (render space, linear light) that removes the colour step at the mask edge.

    Two-band blend: the photo keeps its own detail, but within a band along the
    projection edge its low frequencies are pulled to those of the mesh skin just
    outside the edge. The step is measured on the outer feather ramp from two
    normalised low passes: the outside one sees only owned mesh skin outside the
    mask (no hair, background or another surface), the inside one only valid
    photo skin outside eyes, brows and lips. Each band pixel takes the step of
    its nearest edge pixel (lightly smoothed). The gain is full across the
    feather and fades to one at feather + SEAM_BAND eye spans. It is as smooth as
    broad light, so it runs through eyes, brows and lips as well: sparing them
    left the skin around them in the photo's own colour, a bright halo. Where the outside is not skin (e.g. a hairline) the
    step is zero. The gain is applied only to projected texels, so it cannot
    bleed into other UV islands or empty texture.
    """
    height, width = surface_rgb.shape[:2]
    yy, xx = np.mgrid[:height, :width]
    screen = np.c_[xx.ravel()+.5, yy.ravel()+.5]
    photo_xy = np.c_[screen, np.ones(len(screen))] @ affine
    coords = [photo_xy[:, 1]-.5, photo_xy[:, 0]-.5]
    photo = np.asarray(photo, dtype=np.float64)
    warped = np.stack([map_coordinates(photo[:, :, channel], coords, order=1, mode='nearest')
                       for channel in range(3)], axis=1).reshape(height, width, 3)
    surface = owners >= 0
    inside = _render_mask(source_mask, photo_mask, affine, owners)
    distance, span = feature_distance(photo_lm, photo_mask.shape, affine, surface_rgb.shape)
    features = distance == 0
    sigma = max(1., SEAM_SIGMA*span)
    outside_weight = surface*np.asarray(source_skin, dtype=np.float64)*(1-inside)
    inside_weight = inside*~features
    def lowpass(values, weight):
        mass = gaussian_filter(weight, sigma, mode='constant')
        mean = np.stack([gaussian_filter(values[..., channel]*weight, sigma, mode='constant')
                         for channel in range(3)], axis=-1)/np.maximum(mass, 1e-12)[..., None]
        return mean, np.clip(mass/.1, 0, 1)
    outside_low, outside_support = lowpass(_srgb_to_linear(surface_rgb), outside_weight)
    inside_low, inside_support = lowpass(_srgb_to_linear(warped), inside_weight)
    limit = math.log(SEAM_MAX_GAIN)
    step = np.log(np.maximum(outside_low, 1e-4)/np.maximum(inside_low, 1e-4)).clip(-limit, limit)
    step *= (outside_support*inside_support)[..., None]
    edge_distance = distance_transform_edt(inside > .02)
    feather_px = max(1., feather*span)
    projected = inside > 0
    edge = projected & (edge_distance <= max(1., .5*feather_px))
    if not edge.any():
        return np.zeros((height, width, 3), dtype=np.float32), {'edge_pixels': 0}
    _, (ny, nx) = distance_transform_edt(~edge, return_indices=True)
    carried = step[ny, nx]*projected[..., None]
    carry = max(1., SEAM_CARRY_SIGMA*span)
    mass = gaussian_filter(projected.astype(np.float64), carry, mode='constant')
    carried = np.stack([gaussian_filter(carried[..., c], carry, mode='constant') for c in range(3)], axis=-1)
    carried /= np.maximum(mass, 1e-12)[..., None]
    band = 1-_smoothstep((edge_distance-feather_px)/(SEAM_BAND*span))
    weight = band*projected
    field = (carried*weight[..., None]).astype(np.float32)
    report = {'method': 'two-band seam blend in render space; low frequencies matched to outside mesh skin',
              'sigma_eye_fraction': SEAM_SIGMA, 'carry_sigma_eye_fraction': SEAM_CARRY_SIGMA,
              'max_gain': SEAM_MAX_GAIN, 'band_eye_fraction_beyond_feather': SEAM_BAND,
              'render_eye_span_pixels': span,
              'edge_pixels': int(edge.sum()),
              'edge_mean_abs_log_gain': float(np.abs(field[edge]).mean()),
              'max_abs_log_gain': float(np.abs(field).max())}
    return field, report


def paint_atlas(source, selected, rendered, source_mask, photo, photo_mask, affine, strength, seam=None, with_mask=False,
                cover=None):
    """Blend the registered photo into a copy of the atlas.

    `seam` is an optional render-space log gain from `seam_field`; `with_mask`
    also returns the per-texel blend amount (0 = original texel). `cover`
    ({'band': render-space bool, 'window': model units}) also paints texels the
    front view does not see, inside the band and at most `window` behind the
    visible surface, with the photo at their own screen position; a texel the
    front view sees always wins over a hidden one.
    """
    atlas = source['atlas'].copy()
    original = source['atlas']
    height, width = atlas.shape[:2]
    view = rendered['view']
    owner_shape = rendered['owners'].shape
    depth_tolerance = max(float(np.ptp(view['depth']))*1e-5, 1e-8)
    faces = np.flatnonzero(selected)
    ids = source['triangles'][faces]
    # glTF normalized UVs address centers (i+.5)/N, not corners i/(N-1).
    tex = source['uv'][ids]*[width, height]-.5
    xy_tri, z_tri = view['xy'][ids], view['depth'][ids]
    # Screen-space depth slope per triangle for the subpixel edge depth gate.
    e1, e2 = xy_tri[:, 1]-xy_tri[:, 0], xy_tri[:, 2]-xy_tri[:, 0]
    dz1, dz2 = z_tri[:, 1]-z_tri[:, 0], z_tri[:, 2]-z_tri[:, 0]
    determinant = e1[:, 0]*e2[:, 1] - e1[:, 1]*e2[:, 0]
    valid = np.abs(determinant) > 1e-12
    safe = np.where(valid, determinant, 1)
    slope = np.where(valid, np.abs((dz1*e2[:, 1]-dz2*e1[:, 1])/safe) + np.abs((e1[:, 0]*dz2-e2[:, 0]*dz1)/safe), 0)
    footprint = np.zeros((height, width), dtype=bool)
    parts = []
    for local, points, bary in _raster_batch(tex, width, height, 0):
        footprint[points[:, 1], points[:, 0]] = True
        face = faces[local]
        screen = _interpolate(bary, xy_tri[local])
        z = _interpolate(bary, z_tri[local])
        px = np.floor(screen[:, 0]).astype(int)
        py = np.floor(screen[:, 1]).astype(int)
        in_frame = (px >= 0) & (py >= 0) & (px < source_mask.shape[1]) & (py < source_mask.shape[0])
        local, points, screen, z, px, py, face = (a[in_frame] for a in (local, points, screen, z, px, py, face))
        if not len(points):
            continue
        # Exact triangle ownership is strongest. Subpixel edge samples on an
        # adjacent triangle get a depth gate with the local triangle's slope.
        owner = rendered['owners'][py, px]
        sample_depth = rendered['depth'][py, px]
        local_tolerance = depth_tolerance + .75*slope[local]
        visible = (owner == face) | ((owner >= 0) & (np.abs(z-sample_depth) <= local_tolerance))
        photo_xy = np.c_[screen, np.ones(len(screen))] @ affine
        amount = _sample(source_mask, screen) * _sample(photo_mask, photo_xy) * strength
        if cover is None:
            score = amount
            keep = visible & (amount > 1e-5)
        else:
            hidden = ~visible & (owner >= 0) & cover['band'][py, px] & (sample_depth-z <= np.broadcast_to(cover['window'], owner_shape)[py, px])
            score = amount + 2*visible
            keep = (visible | hidden) & (amount > 1e-5)
        keys = points[keep, 1]*width + points[keep, 0]
        best = _winners(keys, score[keep], face[keep])
        parts.append((keys[best], amount[keep][best], face[keep][best], photo_xy[keep][best], screen[keep][best],
                      score[keep][best]))
    if not parts:
        raise FaceTextureError('Face projection covers no visible source atlas texels')
    keys, amount, face, photo_xy, screen, score = (np.concatenate(column) for column in zip(*parts))
    best = _winners(keys, score, face)
    keys, amount, photo_xy, screen, score = keys[best], amount[best], photo_xy[best], screen[best], score[best]
    if not len(keys):
        raise FaceTextureError('Face projection covers no visible source atlas texels')
    py, px = np.divmod(keys, width)
    coords = [photo_xy[:, 1]-.5, photo_xy[:, 0]-.5]
    photo = photo.astype(np.float64)
    rgb = np.stack([map_coordinates(photo[:, :, channel], coords, order=1, mode='nearest') for channel in range(3)], axis=1)
    if seam is not None:
        gain = np.exp(np.stack([_sample(seam[:, :, channel], screen) for channel in range(3)], axis=1))
        rgb = _linear_to_srgb(np.minimum(_srgb_to_linear(rgb)*gain, 1))
    factor = source['factor'][:3]
    clipped = np.zeros(len(keys), dtype=bool)
    if not np.all(factor == 1):
        # The viewer shows linear(texel) * factor; invert that in linear light.
        linear = _srgb_to_linear(rgb) / factor
        clipped = (linear > 1 + 1e-9).any(axis=1)
        rgb = _linear_to_srgb(np.minimum(linear, 1))
    old = original[py, px, :3].astype(float)
    atlas[py, px, :3] = np.rint((old*(1-amount[:, None])+rgb*amount[:, None]).clip(0, 255)).astype(np.uint8)
    covered = np.zeros((height, width), dtype=bool)
    covered[py, px] = True
    # Pad only outside the face triangles' UV footprint, near painted texels.
    # Inside it, unpainted texels (masked out or occluded) keep their original
    # values; outside it, padding continues the nearest footprint texel so
    # bilinear filtering at island edges sees the island's own colors.
    distance = distance_transform_edt(~covered)
    gutter = (distance > 0) & (distance <= 4) & ~footprint
    _, nearest = distance_transform_edt(~footprint, return_indices=True)
    atlas[gutter] = atlas[nearest[0][gutter], nearest[1][gutter]]
    changed = np.any(atlas != original, axis=2)
    if not changed.any():
        raise FaceTextureError('Projection changed no texture pixels; no corrected output was produced')
    output = io.BytesIO()
    Image.fromarray(atlas).save(output, format='PNG')
    report = {'edited_texture_pixels': int(changed.sum()),
                               'painted_texture_pixels': int(covered.sum()),
                               'gutter_pixels': int(gutter.sum()), 'gutter_width_pixels': 4,
                               'factor_clipped_texture_pixels': int(clipped.sum()),
                               'atlas_size': [width, height],
                               'scalar_base_color_factor': source['factor'].tolist()}
    if cover is not None:
        report['hidden_texture_pixels_painted'] = int((score < 2).sum())
    if not with_mask:
        return output.getvalue(), report
    mask = np.zeros((height, width), dtype=np.float32)
    mask[py, px] = amount
    return output.getvalue(), report, {'mask': mask, 'texels': (py, px), 'screen': screen}


def _srgb_to_lab(rgb):
    """CIE L*a*b* (D65) of 8-bit sRGB values."""
    xyz = _srgb_to_linear(rgb) @ np.array([[.4124564, .3575761, .1804375],
                                           [.2126729, .7151522, .0721750],
                                           [.0193339, .1191920, .9503041]]).T
    xyz = xyz/[.95047, 1., 1.08883]
    f = np.where(xyz > (6/29)**3, np.cbrt(xyz), xyz/(3*(6/29)**2)+4/29)
    return np.stack((116*f[..., 1]-16, 500*(f[..., 0]-f[..., 1]), 200*(f[..., 1]-f[..., 2])), axis=-1)


def seam_delta_e(source, selected, body_atlas, face_atlas, mask, radius=3, exclude=None):
    """Colour step across the projection edge in texture space, as Anima measures it.

    The mask is quantised like the PNG (inside = level > 0). Every inside texel
    with a 4-neighbour outside texel of the same UV island is a boundary sample;
    its inside and outside means are taken over a (2*radius+1)^2 window, each
    only from texels of that island, outside ones only where a triangle covers
    the texel. Colours are what a viewer samples: the face atlas under selected
    triangles, the body atlas elsewhere. Islands are vertex-connected triangles.
    `exclude` (texture-sized bool) additionally reports the samples whose inside
    texel is not excluded.
    """
    height, width = mask.shape
    painted = np.rint(np.asarray(mask, dtype=np.float64)*255) > 0
    if not painted.any():
        return {'samples': 0}
    ys, xs = np.nonzero(painted)
    margin = radius+2
    y0, y1 = max(0, ys.min()-margin), min(height, ys.max()+margin+1)
    x0, x1 = max(0, xs.min()-margin), min(width, xs.max()+margin+1)
    rh, rw = y1-y0, x1-x0
    triangles = source['triangles']
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    count = int(triangles.max())+1
    edges = np.r_[triangles[:, [0, 1]], triangles[:, [1, 2]]]
    graph = coo_matrix((np.ones(len(edges), dtype=np.int8), (edges[:, 0], edges[:, 1])), shape=(count, count))
    labels = connected_components(graph, directed=False)[1][triangles[:, 0]]
    tex = source['uv'][triangles]*[width, height]-.5
    near = np.flatnonzero((tex[..., 0].max(axis=1) >= x0-1) & (tex[..., 0].min(axis=1) <= x1)
                          & (tex[..., 1].max(axis=1) >= y0-1) & (tex[..., 1].min(axis=1) <= y1))
    island = np.full((rh, rw), -1, dtype=np.int64)
    chosen = np.zeros((rh, rw), dtype=bool)
    parts = []
    for local, points, _ in _raster_batch(tex[near]-[x0, y0], rw, rh, 0):
        keys = points[:, 1]*rw + points[:, 0]
        keep = _winners(keys, np.zeros(len(keys)), near[local])
        parts.append((keys[keep], near[local][keep]))
    if parts:
        keys, tri = (np.concatenate(column) for column in zip(*parts))
        keep = _winners(keys, np.zeros(len(keys)), tri)
        py, px = np.divmod(keys[keep], rw)
        island[py, px] = labels[tri[keep]]
        chosen[py, px] = np.asarray(selected)[tri[keep]]
    shown = np.where(chosen[..., None], face_atlas[y0:y1, x0:x1, :3], body_atlas[y0:y1, x0:x1, :3])
    lab = _srgb_to_lab(shown)
    inside = painted[y0:y1, x0:x1] & (island >= 0)
    outside = ~painted[y0:y1, x0:x1] & (island >= 0)
    padded = lambda a, value: np.pad(a, radius, constant_values=value)
    island_p, inside_p, outside_p = padded(island, -1), padded(inside, False), padded(outside, False)
    lab_p = np.pad(lab, ((radius, radius), (radius, radius), (0, 0)))
    def window(dy, dx, array):
        return array[radius+dy:radius+dy+rh, radius+dx:radius+dx+rw]
    boundary = np.zeros((rh, rw), dtype=bool)
    for dy, dx in ((0, 1), (0, -1), (1, 0), (-1, 0)):
        boundary |= inside & window(dy, dx, outside_p) & (window(dy, dx, island_p) == island)
    sums = {True: np.zeros((rh, rw, 3)), False: np.zeros((rh, rw, 3))}
    counts = {True: np.zeros((rh, rw)), False: np.zeros((rh, rw))}
    for dy in range(-radius, radius+1):
        for dx in range(-radius, radius+1):
            same = window(dy, dx, island_p) == island
            for side, flags in ((True, inside_p), (False, outside_p)):
                use = same & window(dy, dx, flags) & boundary
                sums[side][use] += window(dy, dx, lab_p)[use]
                counts[side][use] += 1
    valid = boundary & (counts[True] > 0) & (counts[False] > 0)
    delta = np.zeros((rh, rw))
    delta[valid] = np.linalg.norm(sums[True][valid]/counts[True][valid, None]
                                  - sums[False][valid]/counts[False][valid, None], axis=1)
    def stats(use):
        if not use.any():
            return {'samples': 0}
        values = delta[use]
        return {'samples': int(use.sum()), 'p50': float(np.percentile(values, 50)),
                'p95': float(np.percentile(values, 95)), 'max': float(values.max())}
    report = {'metric': 'CIE76 delta E of inside/outside window means per boundary texel; same UV island',
              'window_radius_texels': radius, **stats(valid)}
    if exclude is not None:
        report['outside_features'] = stats(valid & ~np.asarray(exclude)[y0:y1, x0:x1])
    return report


def partition_glb(source, selected, atlas_png, body_atlas_png=None, coverage_png=None, meta=None):
    """Append the face material (and an optional recoloured body atlas) without touching original bytes.

    `coverage_png` is appended as an image no texture uses; `meta` goes to the
    root `extras.glb_face_retexture`, with `coverage_mask.image` set to it.
    """
    selected = np.asarray(selected, dtype=bool)
    if selected.shape != (len(source['triangles']),) or not selected.any() or selected.all():
        raise FaceTextureError('Expected a nonempty proper face triangle partition')
    original_doc = source['gltf']
    doc = copy.deepcopy(original_doc)
    binary = bytearray(source['binary'])
    def blob(data, target=None):
        binary.extend(b'\0'*(-len(binary) % 4))
        entry = {'buffer': 0, 'byteOffset': len(binary), 'byteLength': len(data)}
        binary.extend(data)
        if target:
            entry['target'] = target
        doc['bufferViews'].append(entry)
        return len(doc['bufferViews'])-1
    def index_accessor(triangles):
        values = np.asarray(triangles, dtype='<u4').reshape(-1)
        doc['accessors'].append({'bufferView': blob(values.tobytes(), 34963),
                                'componentType': 5125, 'count': len(values), 'type': 'SCALAR'})
        return len(doc['accessors'])-1
    image_index = len(doc['images'])
    doc['images'].append({'name': 'Face-only photo atlas', 'mimeType': 'image/png', 'bufferView': blob(atlas_png)})
    material = copy.deepcopy(source['material'])
    texture = copy.deepcopy(source['texture'])
    texture['source'] = image_index
    # A copied EXT_texture_webp.source would show the original atlas instead of the new PNG.
    texture.pop('extensions', None)
    texture_index = len(doc['textures'])
    doc['textures'].append(texture)
    material['name'] = 'Face texture only; unchanged original geometry'
    material['pbrMetallicRoughness']['baseColorTexture']['index'] = texture_index
    material_index = len(doc['materials'])
    doc['materials'].append(material)
    body, face = copy.deepcopy(source['primitive']), copy.deepcopy(source['primitive'])
    body['indices'] = index_accessor(source['triangles'][~selected])
    face['indices'] = index_accessor(source['triangles'][selected])
    face['material'] = material_index
    if body_atlas_png is not None:
        image_index = len(doc['images'])
        doc['images'].append({'name': 'Recoloured original skin atlas', 'mimeType': 'image/png',
                              'bufferView': blob(body_atlas_png)})
        texture = copy.deepcopy(source['texture'])
        texture['source'] = image_index
        # A copied EXT_texture_webp.source would show the original atlas instead of the new PNG.
        texture.pop('extensions', None)
        texture_index = len(doc['textures'])
        doc['textures'].append(texture)
        material = copy.deepcopy(source['material'])
        material['name'] = 'Recoloured skin; unchanged original geometry'
        material['pbrMetallicRoughness']['baseColorTexture']['index'] = texture_index
        body['material'] = len(doc['materials'])
        doc['materials'].append(material)
    if meta is not None:
        meta = copy.deepcopy(meta)
        if coverage_png is not None:
            meta.setdefault('coverage_mask', {})['image'] = len(doc['images'])
            doc['images'].append({'name': 'Face projection coverage', 'mimeType': 'image/png',
                                  'bufferView': blob(coverage_png)})
        extras = doc.get('extras', {})
        if not isinstance(extras, dict):
            raise FaceTextureError('Root glTF extras must be an object to carry the face retexture record')
        doc['extras'] = {**extras, 'glb_face_retexture': meta}
    doc['meshes'][0]['primitives'] = [body, face]
    doc['buffers'][0]['byteLength'] = len(binary)
    encoded = json.dumps(doc, separators=(',', ':'), allow_nan=False).encode()
    encoded += b' '*(-len(encoded) % 4)
    payload = bytes(binary)
    payload += b'\0'*(-len(payload) % 4)
    return (struct.pack('<4sII', b'glTF', 2, 28+len(encoded)+len(payload))
            + struct.pack('<II', len(encoded), 0x4E4F534A)+encoded
            + struct.pack('<II', len(payload), 0x004E4942)+payload)


def _comparison(photo, before, after, adjusted=False, recoloured=False):
    size = before.shape[0]
    reference = ImageOps.contain(Image.fromarray(np.rint(photo).clip(0, 255).astype(np.uint8)), (size, size-32))
    canvas = Image.new('RGB', (size*3, size+32), (245, 245, 245))
    canvas.paste(reference, ((size-reference.width)//2, 32+(size-reference.height)//2))
    canvas.paste(Image.fromarray(before), (size, 32))
    canvas.paste(Image.fromarray(after), (size*2, 32))
    draw = ImageDraw.Draw(canvas)
    for index, title in enumerate(('Matching reference photo' + (' (adjusted)' if adjusted else ''), 'Original mesh albedo', 'Face texture only / same geometry' + (' (recoloured)' if recoloured else ''))):
        draw.text((index*size+10, 10), title, fill=(25, 25, 25))
    output = io.BytesIO()
    canvas.save(output, format='PNG')
    return output.getvalue()


def _material_atlas(doc, binary, material_index):
    """Decode the base-color atlas and factor a material actually references."""
    material = _ref(doc, 'materials', material_index)
    pbr = material['pbrMetallicRoughness']
    texture = _ref(doc, 'textures', pbr['baseColorTexture']['index'])
    view = _ref(doc, 'bufferViews', _ref(doc, 'images', _texture_image(doc, texture))['bufferView'])
    start = int(view.get('byteOffset', 0))
    with Image.open(io.BytesIO(binary[start:start + int(view['byteLength'])])) as image:
        atlas = np.array(image.convert('RGBA'))
    return atlas, pbr.get('baseColorFactor', [1, 1, 1, 1])


def _write_outputs(files):
    """Stage every output beside its target; publish only after all writes succeed."""
    staged, published = [], []
    umask = os.umask(0)
    os.umask(umask)
    try:
        for path, data in files:
            path.parent.mkdir(parents=True, exist_ok=True)
            descriptor, name = tempfile.mkstemp(prefix='.' + path.name + '.', dir=path.parent)
            staged.append((Path(name), path))
            # mkstemp creates 0600; a published file gets the mode open() would give.
            os.chmod(name, 0o666 & ~umask)
            with os.fdopen(descriptor, 'wb') as handle:
                handle.write(data)
        for temporary, path in staged:
            os.replace(temporary, path)
            published.append(path)
    except BaseException:
        for path in published:
            path.unlink(missing_ok=True)
        raise
    finally:
        for temporary, _ in staged:
            temporary.unlink(missing_ok=True)


def head_window(owners):
    """Find the head from the silhouette of an upright front render.

    Going down from the top, the head is followed by a narrower neck and then
    by shoulders at least 1.6 head widths wide. Returns the shoulder row and a
    square pixel window over head and neck, or None for a silhouette without
    that shape (head-only mesh, bust without neck, side view, wide hair).
    """
    width = (owners >= 0).sum(axis=1)
    filled = np.flatnonzero(width)
    if len(filled) == 0:
        return None
    head, neck = 0, False
    for row in range(filled[0], filled[-1]+1):
        if neck and width[row] >= 1.6*head:
            columns = np.flatnonzero((owners[filled[0]:row] >= 0).any(axis=0))
            side = 1.3*max(row-filled[0], columns[-1]+1-columns[0])
            x0, y0 = (columns[0]+columns[-1]+1)/2 - side/2, filled[0] - .05*side
            return {'shoulder_row': int(row),
                    'window_pixels': [float(x0), float(y0), float(x0+side), float(y0+side)]}
        if not neck:
            head = max(head, width[row])
            neck = width[row] < .8*head
    return None


def _crop_bounds(view, box):
    """Square model-space camera bounds around pixel box `box` of `view`."""
    x0, y0, x1, y1 = box
    resolution = view['resolution']
    left, bottom, right, top = view['bounds']
    bounds = (left+x0/resolution*(right-left), top-y1/resolution*(top-bottom),
              left+x1/resolution*(right-left), top-y0/resolution*(top-bottom))
    # Clipping the detected crop at a full-render border must not change
    # the head's aspect ratio. Extend camera bounds, not source geometry.
    center_x, center_y = (bounds[0]+bounds[2])/2, (bounds[1]+bounds[3])/2
    half_span = max(bounds[2]-bounds[0], bounds[3]-bounds[1])/2
    return (center_x-half_span, center_y-half_span, center_x+half_span, center_y+half_span)


def _model_xy(view, xy):
    """Model-space camera-plane coordinates of image-normalised points of `view`."""
    left, bottom, right, top = view['bounds']
    xy = np.asarray(xy, dtype=float)
    return np.c_[left + xy[..., 0]*(right-left), top - xy[..., 1]*(top-bottom)].reshape(xy.shape)


def _full_row(view, full_view, landmarks):
    """Full-render pixel row of the nose tip detected in `view`."""
    left, bottom, right, top = view['bounds']
    y = top - landmarks[1, 1]*(top-bottom)
    left, bottom, right, top = full_view['bounds']
    return float((top-y)/(top-bottom)*full_view['resolution'])


def observe_source(detector, mp, source, render_resolution, yaw):
    """Locate the head in a full render, re-render it natively and detect its landmarks.

    A mesh exported facing -Z or ±X shows no face at the requested yaw; then the
    other three quarter turns are tried and the one used is recorded.
    """
    try:
        return _observe_source(detector, mp, source, render_resolution, yaw)
    except FaceTextureError as error:
        failures = [{'yaw_degrees': float(yaw), 'error': str(error)}]
    for turn in (180, 90, -90):
        other = float((yaw + turn + 180) % 360 - 180)
        try:
            observed = list(_observe_source(detector, mp, source, render_resolution, other))
        except FaceTextureError as error:
            failures.append({'yaw_degrees': other, 'error': str(error)})
            continue
        observed[2] = dict(observed[2], yaw_fallback={'requested_degrees': float(yaw), 'used_degrees': other,
                                                      'failures': failures})
        return tuple(observed)
    extent = np.ptp(source['positions'], axis=0)
    hint = ''
    if extent.max() > 1.2*extent[1]:
        hint = ('; the mesh is longest along ' + 'XYZ'[int(np.argmax(extent))]
                + ' but the node expects an upright Y-up mesh')
    tried = ', '.join('%g' % failure['yaw_degrees'] for failure in failures[1:])
    raise FaceTextureError(failures[0]['error'] + ' (also tried yaw ' + tried + ' degrees)' + hint)


def _observe_source(detector, mp, source, render_resolution, yaw):
    full_view = make_view(source['positions'], render_resolution, yaw)
    full_render = render_albedo(source, full_view)
    head = head_window(full_render['owners'])
    try:
        initial_lm, initial_box, full_observation = detect_face(detector, mp, full_render['rgb'], 'Source mesh render',
                                                                locate_only=True, mesh_render=True)
        failure, reason = None, None
        if head is not None and _full_row(full_view, full_view, initial_lm) >= head['shoulder_row']:
            reason = 'face_below_shoulders'
    except FaceTextureError as error:
        failure, reason = error, 'no_face_in_full_render'
    locate_view = full_view
    if reason is not None:
        if head is None:
            raise failure
        # On a full-body render the head is small and can be missed while body
        # texture (a chest with nipples as eyes) is taken for a face. A face
        # sits above the shoulders: search a native render of head and neck.
        locate_view = make_view(source['positions'], render_resolution, yaw,
                                _crop_bounds(full_view, head['window_pixels']))
        try:
            initial_lm, initial_box, observation = detect_face(
                detector, mp, render_albedo(source, locate_view)['rgb'], 'Source mesh render',
                locate_only=True, mesh_render=True)
        except FaceTextureError:
            if failure is not None:
                raise failure
            raise FaceTextureError('Source mesh render: the only face found is below the shoulders and the head '
                                   'shows none; use a frontal upright mesh or correct source yaw') from None
        nose_row = _full_row(locate_view, full_view, initial_lm)
        if nose_row >= head['shoulder_row']:
            raise FaceTextureError('Source mesh render: no face found above the shoulders; '
                                   'use a frontal upright mesh or correct source yaw')
        rejected = None if failure is not None else full_observation
        full_observation = dict(observation, head_window=dict(head, reason=reason, nose_row=nose_row,
                                                              rejected_full_render=rejected))
    # Re-render the detected head at native resolution rather than merely
    # enlarging low-resolution body pixels. Camera derives from observation.
    view = make_view(source['positions'], render_resolution, yaw, _crop_bounds(locate_view, initial_box))
    before = render_albedo(source, view)
    source_lm, source_box, source_observation = detect_face(detector, mp, before['rgb'], 'Refined source head render',
                                                             mesh_render=True)
    # The re-render must show the face that placed its camera, not another one
    # (e.g. a crop clamped at the render border that slid onto other texture).
    first, second = _model_xy(locate_view, initial_lm[[1, 33, 263], :2]), _model_xy(view, source_lm[[1, 33, 263], :2])
    span_first, span_second = (float(np.linalg.norm(points[2]-points[1])) for points in (first, second))
    if (np.linalg.norm(first[0]-second[0]) > .5*span_second
            or not .6 <= span_first/max(span_second, 1e-12) <= 1/.6):
        raise FaceTextureError('Refined source head render: the head re-render shows a different face than the locating render')
    return full_view, full_render, full_observation, view, before, source_lm, source_box, source_observation


def run_retexture(source_glb: Path, reference_image: Path, output_glb: Path,
                  comparison_png: Path, proof_json: Path, model_dir: Path,
                  strength: float = 1.0, feather: float = .18,
                  render_resolution: int = 768, yaw: float = 0.0,
                  light_balance: float = 0.0, tone_match: float = 0.0, brightness: float = 1.0, skin_recolor: float = 0.0,
                  seam_blend: bool = True, projection_mask_png: Path | None = None,
                  cover_folds: bool = True, coverage_mask_png: Path | None = None,
                  feather_outward: bool = True) -> dict:
    """Observe, register, paint and append a private face texture; never deform.

    `projection_mask_png`, if given, receives the per-texel blend amount of the
    face atlas as 8-bit greyscale (255 = projected, 0 = original texel).
    `cover_folds` lifts the segmenter's veto from mesh paint on the eyes and
    brows and paints hidden texels near the surface there (fold undersides).
    `feather_outward` places the soft oval ramp outside the face oval, keeping
    `SILHOUETTE_MARGIN` eye spans clear of non-skin outside the feature zone;
    false uses the inward ramp of 1.8.0.
    The output GLB carries the coverage mask (COVER_*) as an unused image and
    the node version in `extras.glb_face_retexture`; `coverage_mask_png`, if
    given, receives the same mask.
    """
    if not isinstance(seam_blend, bool) or not isinstance(cover_folds, bool) or not isinstance(feather_outward, bool):
        raise FaceTextureError('seam_blend, cover_folds and feather_outward must be true or false')
    _validate_photo_controls(light_balance, tone_match, brightness)
    if not np.isfinite(skin_recolor) or not 0 <= skin_recolor <= 1:
        raise FaceTextureError('skin_recolor must be finite and in [0,1]')
    if not np.isfinite([strength, feather, yaw]).all() or not 0 < strength <= 1 or not 0 <= feather <= 1 or not -180 <= yaw <= 180:
        raise FaceTextureError('Strength must be (0,1], feather [0,1], yaw [-180,180] degrees')
    if not isinstance(render_resolution, int) or not 256 <= render_resolution <= 2048:
        raise FaceTextureError('Render resolution must be an integer from 256 to 2048')
    source_glb, reference_image = Path(source_glb), Path(reference_image)
    output_glb, comparison_png, proof_json = Path(output_glb), Path(comparison_png), Path(proof_json)
    outputs = [output_glb, comparison_png, proof_json]
    if projection_mask_png is not None:
        projection_mask_png = Path(projection_mask_png)
        outputs.append(projection_mask_png)
    if coverage_mask_png is not None:
        coverage_mask_png = Path(coverage_mask_png)
        outputs.append(coverage_mask_png)
    targets = [p.resolve() for p in outputs]
    if len(set(targets)) != len(targets) or any(p in (source_glb.resolve(), reference_image.resolve()) for p in targets):
        raise FaceTextureError('Output paths must be distinct and must not overwrite inputs')
    face_model = Path(model_dir)/'face_landmarker.task'
    segment_model = Path(model_dir)/'selfie_multiclass.tflite'
    for model in (face_model, segment_model):
        if not model.is_file():
            raise FaceTextureError('Missing local CPU model: '+str(model)+'; run python install.py')
    source = read_source(source_glb)
    if not isinstance(source['gltf'].get('extras', {}), dict):
        raise FaceTextureError('Root glTF extras must be an object to carry the face retexture record')
    photo = read_photo(reference_image)
    reference_rgb_hash = hashlib.sha256(np.asarray(photo.shape, dtype='<u4').tobytes() + photo.tobytes()).hexdigest()
    import mediapipe as mp
    from mediapipe.tasks import python
    from mediapipe.tasks.python import vision
    base = lambda path: python.BaseOptions(model_asset_path=str(path), delegate=python.BaseOptions.Delegate.CPU)
    options = vision.FaceLandmarkerOptions(base_options=base(face_model), running_mode=vision.RunningMode.IMAGE,
        num_faces=2, min_face_detection_confidence=.5, min_face_presence_confidence=.5, min_tracking_confidence=.5)
    with vision.FaceLandmarker.create_from_options(options) as detector:
        photo_lm, photo_box, photo_observation = detect_face(detector, mp, photo, 'Reference photo')
        (full_view, full_render, full_observation, view, before,
         source_lm, source_box, source_observation) = observe_source(detector, mp, source, render_resolution, yaw)
    segment_options = vision.ImageSegmenterOptions(base_options=base(segment_model), running_mode=vision.RunningMode.IMAGE,
                                                   output_confidence_masks=True, output_category_mask=False)
    with vision.ImageSegmenter.create_from_options(segment_options) as segmenter:
        source_mask, source_skin, source_semantics = semantic_face_mask(segmenter, mp, before['rgb'], source_lm, source_box, feather,
                                                                        release_features=cover_folds, outward=feather_outward,
                                                                        surface=before['owners'] >= 0)
        photo_mask, _, photo_semantics = semantic_face_mask(segmenter, mp, photo, photo_lm, photo_box, feather,
                                                            outward=feather_outward)
        if skin_recolor:
            full_skin, full_hair = semantic_skin(segmenter, mp, full_render['rgb'])
            full_skin = _resize(full_skin, render_resolution, render_resolution, True)
            full_hair = _resize(full_hair, render_resolution, render_resolution, True)
    body_atlas_png, skin_report = None, {}
    expected_body = before
    paint_source = source
    if skin_recolor:
        balanced_photo, _ = adjust_photo(photo, photo_mask, photo_lm, light_balance=light_balance)
        body_atlas, skin_report = recolor_skin(source, full_render, full_skin, full_hair,
            before['rgb'], source_mask, balanced_photo, photo_mask, skin_recolor)
        buffer = io.BytesIO()
        Image.fromarray(body_atlas).save(buffer, format='PNG')
        body_atlas_png = buffer.getvalue()
        paint_source = dict(source, atlas=body_atlas)
        expected_body = render_albedo(paint_source, view)
    photo, photo_adjust = adjust_photo(photo, photo_mask, photo_lm, light_balance, tone_match, brightness,
        before['rgb'], source_mask, source_skin_gain=skin_report.get('gain_rgb'))
    affine, registration = register_faces(source_lm, photo_lm, before['rgb'].shape, photo.shape)
    selected = select_triangles(source, before, source_mask, photo_mask, affine)
    band_distance, render_span = feature_band_distance(source_lm, before['rgb'].shape)
    window = COVER_DEPTH*render_span*(view['bounds'][2]-view['bounds'][0])/render_resolution
    cover, cover_report = None, {'enabled': False}
    if cover_folds:
        nose = feature_band_distance(source_lm, before['rgb'].shape, (NOSE_BASE,))[0] < NOSE_BAND
        cover = {'band': (band_distance < COVER_BAND) | nose, 'window': np.where(nose, window*NOSE_DEPTH/COVER_DEPTH, window)}
        folds = cover_triangles(source, before, source_mask, cover['band'], cover['window']) & ~selected
        selected = selected | folds
        cover_report = {'enabled': True, 'band_eye_fraction': COVER_BAND, 'depth_eye_fraction': COVER_DEPTH,
                        'nose_band_eye_fraction': NOSE_BAND, 'nose_depth_eye_fraction': NOSE_DEPTH,
                        'fold_triangles_added': int(folds.sum())}
    seam, seam_report = None, {'enabled': False}
    if seam_blend:
        seam, seam_report = seam_field(expected_body['rgb'], before['owners'], source_mask, source_skin,
                                       photo, photo_mask, photo_lm, affine, feather)
        seam_report = {'enabled': True, **seam_report}
    atlas_png, pixels, painted = paint_atlas(paint_source, selected, before, source_mask, photo, photo_mask,
                                             affine, strength, seam=seam, with_mask=True, cover=cover)
    texel_mask = painted['mask']
    if cover is not None:
        cover_report['hidden_texture_pixels_painted'] = pixels.pop('hidden_texture_pixels_painted')
    coverage = coverage_mask(source, before, source_lm, texel_mask, window)
    coverage_report = {'values': {'written': COVER_WRITTEN, 'face_area_not_written': COVER_MISSED, 'outside_face_area': COVER_OUTSIDE},
                       'face_area': 'texels inside the source face-oval landmarks, at most depth_eye_fraction behind the visible surface',
                       'depth_eye_fraction': COVER_DEPTH,
                       'written_texels': int((coverage == COVER_WRITTEN).sum()),
                       'face_area_not_written_texels': int((coverage == COVER_MISSED).sum())}
    encoded = io.BytesIO()
    Image.fromarray(coverage).save(encoded, format='PNG')
    coverage_png = encoded.getvalue()
    # Texels whose projection lands within .15 eye spans of the photo's eyes,
    # brows or lips: their mask edges are eye sockets and lids, not skin seams.
    distance, span = feature_distance(photo_lm, photo.shape, affine, before['rgb'].shape)
    feature_texels = np.zeros(texel_mask.shape, dtype=bool)
    feature_texels[painted['texels']] = _sample(distance, painted['screen'], order=0) < .15
    output = partition_glb(source, selected, atlas_png, body_atlas_png=body_atlas_png, coverage_png=coverage_png,
                           meta={'version': VERSION, 'cover_folds': cover_folds, 'feather_outward': feather_outward,
                                 'coverage_mask': {k: v for k, v in coverage_report.items() if k != 'face_area'}})
    doc, binary = parse_glb(output)
    original_doc = source['gltf']
    primitives = doc['meshes'][0]['primitives']
    attributes_exact = all(p['attributes'] == source['primitive']['attributes'] for p in primitives)
    binary_exact = binary[:len(source['binary'])] == source['binary']
    emitted = [accessor_array(doc, binary, p['indices']).reshape(-1, 3) for p in primitives]
    indices_exact = len(emitted) == 2 and all(np.array_equal(tris, source['triangles'][mask])
                                              for tris, mask in zip(emitted, (~selected, selected)))
    original_images_exact = doc['images'][:len(original_doc['images'])] == original_doc['images'] and binary_exact
    transforms_exact = all(doc.get(key) == original_doc.get(key) for key in ('nodes', 'scenes', 'scene'))
    geometry_unchanged = binary_exact and attributes_exact and indices_exact and transforms_exact
    if not geometry_unchanged or not original_images_exact:
        raise FaceTextureError('Internal append-only export preservation check failed')
    # Verify the emitted file, not the in-memory intent: decode the atlas each
    # output primitive's material references and render with those bytes.
    emitted_atlases = []
    for primitive in primitives:
        atlas, factor = _material_atlas(doc, binary, primitive['material'])
        if not np.array_equal(np.asarray(factor, dtype=float), source['factor']):
            raise FaceTextureError('Internal export changed the base-color factor')
        emitted_atlases.append(atlas)
    after = render_albedo(source, view, atlases=emitted_atlases, assignment=selected.astype(np.int64))
    changed_render = np.any(before['rgb'] != after['rgb'], axis=2)
    if not changed_render.any():
        raise FaceTextureError('The corrected texture has no visible effect in the actual source render')
    seam_report['delta_e'] = seam_delta_e(source, selected, emitted_atlases[0], emitted_atlases[1], texel_mask,
                                          exclude=feature_texels)
    seam_report['delta_e']['feature_margin_eye_fraction'] = .15
    seam_report['render_delta_e'] = render_seam_delta_e(after['rgb'], _render_mask(source_mask, photo_mask, affine, before['owners']),
                                                        source_skin, before['owners'], distance, span, feather)
    protected = (before['owners'] >= 0) & ~selected[np.maximum(before['owners'], 0)]
    protected_changes = int((np.any(expected_body['rgb'] != after['rgb'], axis=2) & protected).sum())
    if protected_changes:
        raise FaceTextureError('Internal protected-body render isolation check failed')
    report = {'schema_version': 2, 'node_version': VERSION, 'status': 'face_texture_only',
        'method': 'Fresh CPU MediaPipe RGB detection and semantics; orthographic visible-triangle photo projection; append-only private atlas',
        'source_sha256': hashlib.sha256(source['raw']).hexdigest(), 'output_sha256': hashlib.sha256(output).hexdigest(),
        'reference_file_sha256': hashlib.sha256(reference_image.read_bytes()).hexdigest(),
        'reference_rgb_sha256': reference_rgb_hash,
        'models': {'face_sha256': hashlib.sha256(face_model.read_bytes()).hexdigest(), 'segmenter_sha256': hashlib.sha256(segment_model.read_bytes()).hexdigest()},
        'original_vertex_rows': len(source['positions']), 'original_triangle_count': len(source['triangles']),
        'output_triangle_count': sum(len(tris) for tris in emitted), 'selected_triangles': int(selected.sum()),
        'face_material_triangles': int(selected.sum()), 'original_material_triangles': int((~selected).sum()),
        'geometry_unchanged': bool(geometry_unchanged), 'original_geometry_binary_prefix_exact': binary_exact,
        'all_vertex_attributes_exact': attributes_exact, 'scene_transforms_exact': transforms_exact,
        'all_original_triangles_and_winding_retained': indices_exact, 'original_embedded_images_exact': original_images_exact,
        'original_binary_prefix_bytes': len(source['binary']), 'protected_body_changed_render_pixels': protected_changes,
        'changed_head_render_pixels': int(changed_render.sum()), 'generation': 'none', 'new_geometry': 0,
        'registration': registration, 'photo_observation': photo_observation,
        'source_full_observation': full_observation, 'source_observation': source_observation,
        'source_semantics': source_semantics, 'reference_semantics': photo_semantics,
        'camera': {'kind': 'orthographic albedo; Y-up; yaw=0 views from +Z', 'yaw_degrees': view['yaw_degrees'],
                   'head_bounds_xy': view['bounds'], 'full_bounds_xy': full_view['bounds'], 'resolution': render_resolution},
        'strength': float(strength), **pixels, 'seam_blend': seam_report, 'cover_folds': cover_report,
        'coverage_mask': coverage_report,
        'limitations': ['Planar affine does not undo photographic perspective or expression differences.',
                        'Landmarks and semantic probabilities are observations, not anatomical reconstruction.',
                        'No vertex positions, UVs, normals, tangents or original image bytes are changed.']}
    if skin_report:
        report['skin_recolor'] = skin_report
    if photo_adjust:
        report['photo_adjust'] = photo_adjust
    files = [(output_glb, output),
             (comparison_png, _comparison(photo, before['rgb'], after['rgb'], adjusted=bool(photo_adjust), recoloured=bool(skin_recolor))),
             (proof_json, (json.dumps(report, indent=2, allow_nan=False)+'\n').encode())]
    if projection_mask_png is not None:
        encoded = io.BytesIO()
        Image.fromarray(np.rint(texel_mask*255).clip(0, 255).astype(np.uint8)).save(encoded, format='PNG')
        files.append((projection_mask_png, encoded.getvalue()))
    if coverage_mask_png is not None:
        files.append((coverage_mask_png, coverage_png))
    _write_outputs(files)
    return report


# Face regions for `run_locate`, named from the subject's side (MediaPipe's
# landmark 33 is the subject's right outer eye corner). Code, landmarks and the
# dilation around their convex hull in eye spans; on overlap the lower code wins.
REGIONS = (
    (1, 'right_eye', (33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246), .12),
    (2, 'left_eye', (263, 249, 390, 373, 374, 380, 381, 382, 362, 398, 384, 385, 386, 387, 388, 466), .12),
    (3, 'right_brow', (70, 63, 105, 66, 107, 55, 65, 52, 53, 46), .05),
    (4, 'left_brow', (300, 293, 334, 296, 336, 285, 295, 282, 283, 276), .05),
    (5, 'lips', FEATURES['lips'], .06),
    (6, 'nose', (168, 6, 197, 195, 5, 4, 1, 19, 94, 2, 98, 97, 326, 327, 64, 294, 48, 278,
                 115, 344, 220, 440, 45, 275, 129, 358), .04),
)
# Landmarks reported in model coordinates: outer/inner eye corners, nose tip,
# mouth corners, upper/lower lip centre, chin, brow peaks.
LOCATE_LANDMARKS = (33, 133, 362, 263, 1, 61, 291, 0, 17, 152, 105, 334)


def region_image(landmarks, shape):
    """Render-space region codes (0 = none) from the source landmarks."""
    height, width = shape[:2]
    points = landmarks[:, :2]*[width, height]
    span = float(np.linalg.norm(points[263]-points[33]))
    codes = np.zeros((height, width), dtype=np.uint8)
    for code, _, ids, margin in sorted(REGIONS, reverse=True):
        hull = Image.new('L', (width, height))
        ImageDraw.Draw(hull).polygon(_hull(points[list(ids)]), fill=255)
        inside = distance_transform_edt(np.asarray(hull) == 0) <= margin*span
        codes[inside] = code
    return codes, span


def _surface_depth(rendered):
    """Visible surface depth per pixel; an empty pixel takes the nearest within 2 pixels."""
    from scipy.ndimage import grey_dilation
    owned = rendered['owners'] >= 0
    surface = np.where(owned, rendered['depth'], -np.inf)
    return np.where(owned, surface, grey_dilation(surface, size=(5, 5)))


def _vertex_pixels(view, shape):
    height, width = shape[:2]
    px = np.floor(view['xy'][:, 0]).astype(np.int64)
    py = np.floor(view['xy'][:, 1]).astype(np.int64)
    return px, py, (px >= 0) & (py >= 0) & (px < width) & (py < height)


def label_vertices(view, rendered, codes, depth_window):
    """Region code per vertex row: its render pixel's region, if it lies at most
    `depth_window` model units behind the visible surface there.

    Hidden vertices just behind the surface (eye sockets, the inside of a
    mouth, lash flaps under the lid) are included; the back of the head is not.
    A pixel without surface takes the nearest surface depth within 2 pixels.
    """
    z = view['depth']
    px, py, inside = _vertex_pixels(view, codes.shape)
    surface = _surface_depth(rendered)
    labels = np.zeros(len(z), dtype=np.uint8)
    rows = np.flatnonzero(inside)
    near = z[rows] >= surface[py[rows], px[rows]] - depth_window
    rows = rows[near]
    labels[rows] = codes[py[rows], px[rows]]
    return labels


def _unproject(view, xy, depth):
    x0, y0, x1, y1 = view['bounds']
    resolution = view['resolution']
    camera = np.c_[x0 + xy[:, 0]/resolution*(x1-x0), y1 - xy[:, 1]/resolution*(y1-y0), depth]
    return camera @ view['rotation']


def regions_glb(source, attributes, extras):
    """The source GLB with extra float vertex attributes (one value per vertex
    row) and `extras.glb_face_regions`; the original binary stays an exact prefix."""
    doc = copy.deepcopy(source['gltf'])
    binary = bytearray(source['binary'])
    for name, column in attributes.items():
        binary.extend(b'\0'*(-len(binary) % 4))
        values = np.asarray(column, dtype='<f4')
        doc['bufferViews'].append({'buffer': 0, 'byteOffset': len(binary), 'byteLength': values.nbytes, 'target': 34962})
        binary.extend(values.tobytes())
        doc['accessors'].append({'bufferView': len(doc['bufferViews'])-1, 'componentType': 5126,
                                 'count': len(values), 'type': 'SCALAR',
                                 'min': [float(values.min())], 'max': [float(values.max())]})
        doc['meshes'][0]['primitives'][0]['attributes'][name] = len(doc['accessors'])-1
    doc.setdefault('extras', {})['glb_face_regions'] = extras
    doc['buffers'][0]['byteLength'] = len(binary)
    encoded = json.dumps(doc, separators=(',', ':'), allow_nan=False).encode()
    encoded += b' '*(-len(encoded) % 4)
    payload = bytes(binary) + b'\0'*(-len(binary) % 4)
    return (struct.pack('<4sII', b'glTF', 2, 28+len(encoded)+len(payload))
            + struct.pack('<II', len(encoded), 0x4E4F534A)+encoded
            + struct.pack('<II', len(payload), 0x004E4942)+payload)


def _region_preview(rgb, codes, view, labels, visible):
    colours = np.array([[0, 0, 0], [40, 120, 255], [0, 200, 255], [150, 80, 30], [220, 150, 60],
                        [230, 30, 90], [60, 200, 60]], dtype=float)
    image = rgb.astype(float)
    tinted = codes > 0
    image[tinted] = .55*image[tinted] + .45*colours[codes[tinted]]
    canvas = Image.fromarray(np.rint(image).clip(0, 255).astype(np.uint8))
    draw = ImageDraw.Draw(canvas)
    # Labelled vertices: filled when seen in the render, hollow when hidden behind the surface.
    for row in np.flatnonzero(labels):
        x, y = view['xy'][row]
        colour = tuple(int(c) for c in colours[labels[row]])
        if visible[row]:
            draw.point((x, y), fill=colour)
        else:
            draw.rectangle((x-1, y-1, x+1, y+1), outline=(255, 255, 255))
    output = io.BytesIO()
    canvas.save(output, format='PNG')
    return output.getvalue()


def run_locate(source_glb: Path, output_glb: Path, preview_png: Path, proof_json: Path, model_dir: Path,
               render_resolution: int = 768, yaw: float = 0.0, depth_window: float = .3) -> dict:
    """Label the face regions of every vertex; geometry, UVs and images stay byte-identical.

    `depth_window` is the depth (in eye spans) behind the visible surface up to
    which hidden vertices still belong to the region in front of them.
    """
    if not np.isfinite([yaw, depth_window]).all() or not -180 <= yaw <= 180 or not 0 <= depth_window <= 1:
        raise FaceTextureError('yaw must be in [-180,180] degrees and depth_window in [0,1] eye spans')
    if not isinstance(render_resolution, int) or not 256 <= render_resolution <= 2048:
        raise FaceTextureError('Render resolution must be an integer from 256 to 2048')
    source_glb = Path(source_glb)
    outputs = [Path(output_glb), Path(preview_png), Path(proof_json)]
    targets = [path.resolve() for path in outputs]
    if len(set(targets)) != 3 or source_glb.resolve() in targets:
        raise FaceTextureError('Output paths must be distinct and must not overwrite inputs')
    face_model = Path(model_dir)/'face_landmarker.task'
    if not face_model.is_file():
        raise FaceTextureError('Missing local CPU model: '+str(face_model)+'; run python install.py')
    source = read_source(source_glb)
    labelled = sorted({'_FACE_REGION', '_FACE_DEPTH'} & set(source['primitive']['attributes']))
    if labelled or 'glb_face_regions' in source['gltf'].get('extras', {}):
        raise FaceTextureError('Source GLB already carries face region labels (' + ', '.join(labelled or ['extras.glb_face_regions'])
                               + '); label the original unlabelled GLB')
    import mediapipe as mp
    from mediapipe.tasks import python
    from mediapipe.tasks.python import vision
    options = vision.FaceLandmarkerOptions(
        base_options=python.BaseOptions(model_asset_path=str(face_model), delegate=python.BaseOptions.Delegate.CPU),
        running_mode=vision.RunningMode.IMAGE, num_faces=2, min_face_detection_confidence=.5,
        min_face_presence_confidence=.5, min_tracking_confidence=.5)
    with vision.FaceLandmarker.create_from_options(options) as detector:
        (full_view, _, full_observation, view, before,
         landmarks, _, observation) = observe_source(detector, mp, source, render_resolution, yaw)
    codes, span = region_image(landmarks, before['rgb'].shape)
    x0, y0, x1, y1 = view['bounds']
    model_per_pixel = (x1-x0)/render_resolution
    span_model = span*model_per_pixel
    labels = label_vertices(view, before, codes, depth_window*span_model)
    # Hidden = behind the visible surface at its pixel by more than .02 eye
    # spans plus the surface's depth change over two pixels (steep flanks).
    px, py, inside = _vertex_pixels(view, codes.shape)
    surface = _surface_depth(before)
    finite = np.where(np.isfinite(surface), surface, np.nan)
    gy, gx = np.gradient(finite)
    slope = np.nan_to_num(np.hypot(gx, gy), nan=0.)
    hidden = np.zeros(len(labels), dtype=bool)
    rows = np.flatnonzero(inside)
    tolerance = .02*span_model + 2*slope[py[rows], px[rows]]
    hidden[rows] = view['depth'][rows] < surface[py[rows], px[rows]] - tolerance
    # Depth behind the visible surface in eye spans, for labelled vertices only.
    behind = np.zeros(len(labels), dtype=np.float64)
    marked = rows[labels[rows] > 0]
    behind[marked] = np.maximum(surface[py[marked], px[marked]] - view['depth'][marked], 0)/span_model
    seen = ~hidden
    pixels = landmarks[list(LOCATE_LANDMARKS), :2]*[render_resolution, render_resolution]
    px = np.clip(np.floor(pixels).astype(int), 0, render_resolution-1)
    depth = before['depth'][px[:, 1], px[:, 0]]
    points = _unproject(view, pixels, depth)
    regions = {name: {'code': code, 'vertices': int((labels == code).sum()),
                      'hidden_vertices': int(((labels == code) & hidden).sum())}
               for code, name, _, _ in REGIONS}
    extras = {'version': 1, 'attribute': '_FACE_REGION', 'depth_attribute': '_FACE_DEPTH',
              'depth_unit': 'eye spans behind the visible surface (0 outside the regions)', 'none': 0,
              'regions': {name: value['code'] for name, value in regions.items()},
              'eye_span_model_units': span_model, 'depth_window_eye_fraction': float(depth_window),
              'landmarks_model': {str(index): (point.tolist() if np.isfinite(point).all() else None)
                                  for index, point in zip(LOCATE_LANDMARKS, points)}}
    attributes = {'_FACE_REGION': labels, '_FACE_DEPTH': behind}
    output = regions_glb(source, attributes, extras)
    doc, binary = parse_glb(output)
    primitive = doc['meshes'][0]['primitives'][0]
    original = source['primitive']
    exact = (binary[:len(source['binary'])] == source['binary']
             and {k: v for k, v in primitive['attributes'].items() if k not in attributes} == original['attributes']
             and primitive.get('indices') == original.get('indices') and primitive.get('material') == original.get('material')
             and all(doc.get(key) == source['gltf'].get(key) for key in ('nodes', 'scenes', 'scene', 'images', 'materials', 'textures'))
             and all(np.array_equal(accessor_array(doc, binary, primitive['attributes'][name]), np.asarray(column, dtype='<f4'))
                     for name, column in attributes.items()))
    if not exact:
        raise FaceTextureError('Internal append-only region export check failed')
    report = {'schema_version': 1, 'status': 'face_regions_only',
              'method': 'CPU MediaPipe landmarks on the orthographic head render; convex landmark hulls dilated per region; '
                        'each vertex takes the region of its render pixel if it lies at most depth_window behind the visible surface',
              'source_sha256': hashlib.sha256(source['raw']).hexdigest(), 'output_sha256': hashlib.sha256(output).hexdigest(),
              'model_sha256': hashlib.sha256(face_model.read_bytes()).hexdigest(),
              'vertex_rows': len(labels), 'labelled_vertices': int((labels > 0).sum()),
              'geometry_unchanged': True, 'original_binary_prefix_exact': True,
              'hidden_vertices': 'behind the visible surface at the vertex pixel by more than 0.02 eye spans plus its depth change over two pixels',
              'regions': regions, 'region_margins_eye_fraction': {name: margin for _, name, _, margin in REGIONS},
              'eye_span_render_pixels': span, 'source_full_observation': full_observation,
              'source_observation': observation,
              'camera': {'kind': 'orthographic albedo; Y-up; yaw=0 views from +Z', 'yaw_degrees': view['yaw_degrees'],
                         'head_bounds_xy': view['bounds'], 'full_bounds_xy': full_view['bounds'], 'resolution': render_resolution},
              'extras': extras}
    _write_outputs([(outputs[0], output),
                    (outputs[1], _region_preview(before['rgb'], codes, view, labels, seen)),
                    (outputs[2], (json.dumps(report, indent=2, allow_nan=False)+'\n').encode())])
    return report
