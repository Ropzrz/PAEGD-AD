"""Prove OBJ/UE-export material correspondence from polygons, not slot numbers.

Binary encoding reference (Blender Foundation, public domain):
https://code.blender.org/2013/08/fbx-binary-file-format-specification/
This deliberately small reader supports the observed untransformed FBX meshes;
it is not a general FBX scene importer. Unsupported structures fail closed.
"""
import argparse
from collections import Counter, defaultdict
import hashlib
import itertools
import json
from pathlib import Path
import struct
import zlib

import numpy as np


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_fbx(path):
    data = Path(path).read_bytes()
    if not data.startswith(b'Kaydara FBX Binary  \x00\x1a\x00'):
        raise ValueError('Expected binary FBX')
    version = struct.unpack_from('<I', data, 23)[0]
    header = '<QQQB' if version >= 7500 else '<IIIB'
    hsize = struct.calcsize(header)

    def prop(pos):
        kind = chr(data[pos]); pos += 1
        scalars = {'Y': 'h', 'C': '?', 'I': 'i', 'F': 'f', 'D': 'd', 'L': 'q'}
        if kind in scalars:
            fmt = '<' + scalars[kind]
            return struct.unpack_from(fmt, data, pos)[0], pos + struct.calcsize(fmt)
        if kind in ('S', 'R'):
            size = struct.unpack_from('<I', data, pos)[0]; pos += 4
            value = data[pos:pos + size]
            return (value.decode('utf8') if kind == 'S' else value), pos + size
        dtypes = {'f': '<f4', 'd': '<f8', 'l': '<i8', 'i': '<i4', 'b': 'u1', 'c': 'u1'}
        if kind not in dtypes:
            raise ValueError(f'Unsupported FBX property {kind}')
        count, encoding, size = struct.unpack_from('<III', data, pos); pos += 12
        if encoding not in (0, 1):
            raise ValueError('Unsupported FBX compression')
        raw = data[pos:pos + size]
        if encoding:
            raw = zlib.decompress(raw)
        array = np.frombuffer(raw, dtype=dtypes[kind])
        if array.size != count:
            raise ValueError('Invalid FBX array length')
        return array, pos + size

    def node(pos):
        end, count, plen, nlen = struct.unpack_from(header, data, pos)
        if not end:
            return None, pos + hsize
        name = data[pos + hsize:pos + hsize + nlen].decode('utf8')
        start = pos + hsize + nlen
        pos = start
        props = []
        for _ in range(count):
            value, pos = prop(pos); props.append(value)
        if pos != start + plen or end > len(data):
            raise ValueError('Invalid FBX record bounds')
        children = []
        while pos < end - hsize:
            child, pos = node(pos)
            if child is not None:
                children.append(child)
        return {'name': name, 'props': props, 'children': children}, end

    nodes = []
    pos = 27
    while pos < len(data) - hsize:
        item, pos = node(pos)
        if item is None:
            break
        nodes.append(item)
    return nodes


def child(node, name):
    found = [n for n in node['children'] if n['name'] == name]
    if len(found) != 1:
        raise ValueError(f'Expected one {name}, got {len(found)}')
    return found[0]


def fbx_mesh(path):
    root = {'children': read_fbx(path)}
    objects = child(root, 'Objects')['children']
    geometries = [n for n in objects if n['name'] == 'Geometry' and n['props'][2] == 'Mesh']
    if len(geometries) != 1:
        raise ValueError('Expected exactly one FBX mesh')
    geo = geometries[0]
    links = child(root, 'Connections')['children']
    model_ids = [n['props'][2] for n in links if n['props'][:2] == ['OO', geo['props'][0]]]
    if len(model_ids) != 1:
        raise ValueError('Expected one geometry owner')
    materials = {n['props'][0]: n['props'][1].split('\x00', 1)[0]
                 for n in objects if n['name'] == 'Material'}
    slot_names = [materials[n['props'][1]] for n in links
                  if n['props'][0] == 'OO' and n['props'][2] == model_ids[0]
                  and n['props'][1] in materials]
    vertices = child(geo, 'Vertices')['props'][0].reshape(-1, 3)
    encoded = child(geo, 'PolygonVertexIndex')['props'][0]
    polygons, polygon = [], []
    for index in encoded:
        polygon.append(int(-index - 1 if index < 0 else index))
        if index < 0:
            polygons.append(polygon); polygon = []
    if polygon:
        raise ValueError('Unterminated FBX polygon')
    layer = child(geo, 'LayerElementMaterial')
    if child(layer, 'MappingInformationType')['props'] != ['ByPolygon']:
        raise ValueError('Only ByPolygon material mapping is supported')
    if child(layer, 'ReferenceInformationType')['props'] != ['IndexToDirect']:
        raise ValueError('Only IndexToDirect materials are supported')
    slots = child(layer, 'Materials')['props'][0]
    if len(slots) != len(polygons) or min(slots) < 0 or max(slots) >= len(slot_names):
        raise ValueError('Invalid polygon material slots')
    return vertices, polygons, slots, slot_names


def read_obj(path):
    vertices, polygons, names = [], [], []
    current = None
    for line in Path(path).read_text(encoding='utf8').splitlines():
        fields = line.split()
        if not fields:
            continue
        if fields[0] == 'v':
            vertices.append([float(v) for v in fields[1:4]])
        elif fields[0] == 'usemtl':
            current = ' '.join(fields[1:])
        elif fields[0] == 'f':
            ids = [int(v.split('/')[0]) for v in fields[1:]]
            polygons.append([i - 1 if i > 0 else len(vertices) + i for i in ids])
            names.append(current)
    return np.asarray(vertices), polygons, names


def polygon_key(points, decimals=4):
    # Multiset of coordinates retains polygon size and ignores winding/order.
    return tuple(sorted(map(tuple, np.round(points, decimals))))


def prove_mapping(obj, exported_fbx, inventory):
    from scipy.spatial import cKDTree
    ov, op, on = read_obj(obj)
    fv, fp, slots, slot_names = fbx_mesh(exported_fbx)
    inv = json.loads(Path(inventory).read_text(encoding='utf8'))
    mesh = inv['controllers'][0]['mesh_components'][0]
    expected = [s['material'].rsplit('.', 1)[-1] if s['material'] else None for s in mesh['slots']]
    for i, name in enumerate(slot_names):
        if i >= len(expected) or (expected[i] is not None and name != expected[i]):
            raise ValueError('Exported FBX material order differs from inspected UE slots')
    # Only accept a complete polygon-by-polygon correspondence. Try signed axis
    # permutations and unit conversions; the winning transform is recorded.
    unique_obj, obj_vertex_ids = np.unique(ov, axis=0, return_inverse=True)
    tree = cKDTree(unique_obj)
    obj_keys = [tuple(sorted(obj_vertex_ids[p])) for p in op]
    obj_counts = Counter(obj_keys)
    candidates = []
    for scale in (1., .01, 100.):
        if not np.allclose(np.sort(np.ptp(fv, axis=0) * scale),
                           np.sort(np.ptp(ov, axis=0)), atol=2e-4, rtol=0):
            continue
        for axes in itertools.permutations(range(3)):
            for signs in itertools.product((-1, 1), repeat=3):
                transformed = fv[:, axes] * np.asarray(signs) * scale
                if not np.allclose(transformed.min(0), ov.min(0), atol=2e-4, rtol=0):
                    continue
                distances, nearest = tree.query(transformed, k=2)
                if distances[:, 0].max() > 2e-6:
                    continue
                if np.any(distances[:, 1] - distances[:, 0] < 1e-10):
                    raise ValueError('Ambiguous nearest OBJ vertex coordinates')
                keys = [tuple(sorted(nearest[p, 0])) for p in fp]
                if Counter(keys) == obj_counts:
                    candidates.append((scale, axes, signs, keys, float(distances[:, 0].max())))
    if len(candidates) != 1:
        raise ValueError(f'Need one complete geometric correspondence; got {len(candidates)}')
    scale, axes, signs, keys, max_distance = candidates[0]
    lookup = defaultdict(set)
    for key, slot in zip(keys, slots):
        lookup[key].add(int(slot))
    mapping = defaultdict(set)
    for key, name in zip(obj_keys, on):
        if len(lookup[key]) != 1:
            raise ValueError('Coincident polygons have ambiguous material assignments')
        mapping[name].update(lookup[key])
    if any(len(v) != 1 for v in mapping.values()):
        raise ValueError('One OBJ material maps to multiple UE slots')
    editable_slots = [s['index'] for s in mesh['slots'] if 'AddedColor' in s.get('texture_parameter_names', [])]
    rows = [{'obj_material': name, 'polygon_count': on.count(name), 'ue_slot': next(iter(values)),
             'ue_material': slot_names[next(iter(values))], 'editable': next(iter(values)) in editable_slots}
            for name, values in sorted(mapping.items())]
    return {'status': 'verified', 'schema_version': 1,
            'obj_sha256': digest(obj), 'ue_export_fbx_sha256': digest(exported_fbx),
            'inventory_sha256': digest(inventory), 'mesh_asset': mesh['mesh_asset'],
            'polygon_count': len(op), 'matched_polygon_count': len(keys),
            'max_vertex_distance_obj_units': max_distance, 'vertex_match_tolerance_obj_units': 2e-6,
            'fbx_to_obj': {'scale': scale, 'axes': axes, 'signs': signs},
            'editable_ue_slots': editable_slots, 'materials': rows,
            'verification': 'All polygon coordinate multisets and multiplicities match after nearest-vertex matching within tolerance; per-polygon UE slot assignments unambiguous; FBX material names agree with UE inventory.',
            'scope': 'Exported reference mesh; not an independent live-UE pixel-level material-mask check.'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--obj', default='Truck/Truck.obj')
    parser.add_argument('--ue-fbx', default='E:/Render/Saved/SK_Truck_Box.FBX')
    parser.add_argument('--inventory', default='ue_transfer/ue_inventory.json')
    parser.add_argument('--output', default='material_alignment/verified_mapping.json')
    args = parser.parse_args()
    result = prove_mapping(args.obj, args.ue_fbx, args.inventory)
    output = Path(args.output); output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding='utf8')
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
