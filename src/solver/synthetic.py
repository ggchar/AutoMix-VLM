
## Synthetic LUT generation is seeded for reproducibility, but the random numbers are not cryptographically secure.
## The synthetic LUT is intended for testing the solver's behavior and performance, not for actual deployment or evaluation of model accuracy.
import copy

import numpy as np

COMPONENT_SCALE = {"vision": 3.0, "connector": 5.0, "text": 1.0, "lm_head": 4.0} ## The scale factor for each component is based on the typical error observed in real measurements. 
GROUP_GAIN = {0: 1.0, 128: 0.7, 64: 0.55, 32: 0.45}   ## finer groups -> lower error
BASE_ERROR = {8: 1e-5, 4: 1.2e-3} ## The base error for each bit width is based on the typical error observed in real measurements.
def synthesize(template_lut: dict, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    lut = copy.deepcopy(template_lut)
    
    ## For each layer, we generate a scale factor based on the component type and a lognormal distribution. 
    ## Then, for each candidate in the layer, we calculate the error based on the bit width, group size, and the generated scale factor. 
    ## The error is set to 0 for 16-bit candidates, while for other candidates with a size greater than 0, we compute the error using the base error, group gain, and scale factor.
    for layer in lut["layers"].values():
        scale = COMPONENT_SCALE[layer["component"]] * rng.lognormal(0.0, 0.8)
        for c in layer["candidates"]:
            if c["bits"] == 16:
                c["error"] = 0.0
            elif c["size_bytes"] > 0:
                c["error"] = round(float(BASE_ERROR[c["bits"]] * GROUP_GAIN[c["group_size"]]
                                         * scale * rng.lognormal(0.0, 0.15)), 8)
    lut["metric"] = "nmse (SYNTHETIC - not real measurements)"
    lut["synthetic"] = True
    return lut
