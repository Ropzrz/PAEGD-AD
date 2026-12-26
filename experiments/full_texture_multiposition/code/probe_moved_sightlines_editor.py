"""Read-only collision sightline diagnostics for the frozen moved-view pool."""
import json
import os
from pathlib import Path

import unreal as ue


root = Path(os.environ['TACO_MULTIPOSITION_ROOT'])
stage = root / 'experiments/full_texture_multiposition'
out = Path(os.environ['TACO_MULTIPOSITION_SIGHTLINES'])
world = ue.EditorLoadingAndSavingUtils.load_map('/Game/CityStreets/Maps/CityStreets')
info = json.loads((root / 'ue_transfer/ue_inventory.json').read_bytes())['controllers'][0]
truck, = (actor for actor in ue.GameplayStatics.get_all_actors_of_class(world, ue.Actor)
          if actor.get_path_name() == info['truck']['path'])
bounds_center, extent = truck.get_actor_bounds(False)
location = truck.get_actor_location()
offset = bounds_center - location
trace = ue.TraceTypeQuery.TRACE_TYPE_QUERY1
rows = []
for row in json.loads((stage / 'moved_view_plan.json').read_bytes())['rows']:
    camera = ue.Vector(*row['camera_location_cm'])
    center = ue.Vector(*row['truck_location_cm']) + offset
    blockers = []
    rays = 0
    for x in (-.7, 0, .7):
        for y in (-.7, 0, .7):
            for z in (-.55, 0, .65):
                target = center + ue.Vector(extent.x * x, extent.y * y, extent.z * z)
                hit = ue.SystemLibrary.line_trace_single(world, camera, target, trace, False, [truck],
                                                         ue.DrawDebugTrace.NONE, True)
                rays += 1
                if hit is not None:
                    blocking, _, _, distance, _, point, *_ = hit.to_tuple()
                    if blocking:
                        blockers.append({'distance_cm': distance, 'point_cm': [point.x, point.y, point.z]})
    rows.append({'view_id': row['view_id'], 'role': row['role'], 'rays': rays, 'blocked': len(blockers),
                 'blockers': blockers})
with out.open('x', encoding='utf-8') as file:
    json.dump({'scope': 'Collision diagnostics only. Native imagery is required for technical decisions.',
               'rows': rows}, file, indent=2)
