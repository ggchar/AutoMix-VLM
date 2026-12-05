"""Build the component-sensitivity configs used on the "Which Component Is Sensitive?" slide.

    python -m src.evaluation.make_component_configs

Writes quantization_configs/vision_int4.json (vision encoder INT4, rest FP16) and
quantization_configs/text_int4.json (language decoder INT4, rest FP16). The connector and
lm_head stay FP16 in both.
"""
import json

SRC = "quantization_configs/smolvlm2_uniform_int4.json"


def main():
    base = json.load(open(SRC))
    names = list(base["modules"])
    for tag, key in [("vision_int4", "vision_model"), ("text_int4", "text_model")]:
        cfg = dict(base, precision_tag=f"SmolVLM2-{tag}")
        cfg["modules"] = {n: ({"bits": 4, "group_size": 0} if key in n else {"bits": 16, "group_size": 0})
                          for n in names}
        out = f"quantization_configs/{tag}.json"
        json.dump(cfg, open(out, "w"), indent=2)
        print(f"wrote {out}: {sum(key in n for n in names)} INT4 layers, {len(names)} total")


if __name__ == "__main__":
    main()
