"""Read-only UE map survey for physically separated truck positions."""
import json
import os
from pathlib import Path

import unreal as ue


root = Path(os.environ['TACO_MULTIPOSITION_ROOT'])
output = Path(os.environ['TACO_MULTIPOSITION_SURVEY'])
info = json.loads((root / 'ue_transfer/ue_inventory.json').read_bytes())['controllers'][0]
world = ue.EditorLoadingAndSavingUtils.load_map('/Game/CityStreets/Maps/CityStreets')
actors = ue.GameplayStatics.get_all_actors_of_class(world, ue.Actor)
truck, = (actor for actor in actors if actor.get_path_name() == info['truck']['path'])
center = truck.get_actor_location()
bounds_center, extent = truck.get_actor_bounds(False)
trace_type = ue.TraceTypeQuery.TRACE_TYPE_QUERY1
ignore = [truck]


def xyz(v):
    return [v.x, v.y, v.z]


def ground(x, y):
    hit = ue.SystemLibrary.line_trace_single(
        world, ue.Vector(x, y, center.z + 180), ue.Vector(x, y, center.z - 220),
        trace_type, False, ignore, ue.DrawDebugTrace.NONE, True)
    if hit is None:
        return None
    blocking, _, _, _, _, point, _, normal, *_ = hit.to_tuple()
    return {'xyz': xyz(point), 'normal': xyz(normal)} if blocking else None


def survey(dx, dy):
    x, y = center.x + dx, center.y + dy
    hx, hy = extent.x * 0.8, extent.y * 0.8
    support = [ground(x + ix * hx, y + iy * hy)
               for ix, iy in ((0, 0), (-1, -1), (-1, 1), (1, -1), (1, 1))]
    heights = [hit['xyz'][2] for hit in support if hit is not None]
    return {'offset_cm': [dx, dy], 'xy_cm': [x, y], 'support': support,
            'level_support': len(heights) == 5 and max(heights) - min(heights) <= 12
            and all(hit['normal'][2] >= 0.95 for hit in support)}


result = {
    'truck_location_cm': xyz(center),
    'truck_bounds_center_cm': xyz(bounds_center),
    'truck_extent_cm': xyz(extent),
    'scope': 'Static support survey only. Clearance, visibility and native correspondence pending.',
    'rows': [survey(dx, dy) for dx in range(-2400, 2401, 300) for dy in range(-2400, 2401, 300)],
}
with output.open('x', encoding='utf-8') as stream:
    json.dump(result, stream, indent=2)
