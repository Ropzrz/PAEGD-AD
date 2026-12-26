"""Post-final-freeze only: original mask/depth context for all16 test inputs."""
from stage_common import *
import numpy as np
from PIL import Image
from coverage_qa import panels
from dataset import TACODataset


def build(folder):
    test_access_ready(False)
    folder = Path(folder)
    folder.mkdir(exist_ok=False)
    pairs = {}
    reader = TACODataset.__new__(TACODataset)
    for sid in FINAL:
        source = R / 'MovieRenders' / sid
        depthfile = reader._resolve_pass_file(source, 'Depth', sid)
        # The original depth export is already a PNG, identical to dataset input.
        with Image.open(depthfile) as image:
            array = np.array(image)
            if array.ndim == 3:
                array = array[..., 0]
            values = array.astype(np.float64)
        valid = np.isfinite(values)
        assert valid.any()
        low, high = np.percentile(values[valid], [1, 99])
        scaled = np.nan_to_num(((values - low) / max(high - low, 1e-12)).clip(0, 1))
        depth = folder / (sid + '_depth_context.png')
        Image.fromarray((scaled * 255).round().astype(np.uint8)).convert('RGB').save(depth)
        pairs[sid] = [('original target mask', SPLIT['rows'][sid]['mask']), ('depth contrast context', depth)]
    return panels(folder / 'panels', FINAL, pairs)
