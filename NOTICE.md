# Third-party notices

This tool builds on the work below. A licence text that is checked into this repository sits in the path named in the last column. Code and weights that the Dockerfile downloads when the image is built are not stored here, and pip dependencies keep their own licence files.

The files Tamarind wrote in this repository are under the same licence as the project this tool ports, a verbatim copy of `third_party/ProtRL-LICENSE-MIT.txt` in the root `LICENSE`. Rows marked OPEN are licence questions nobody has answered.

| Component | Licence | Source | Notes |
|---|---|---|---|
| ProtRL (AI4PDLab/ProtRL) | MIT | https://github.com/AI4PDLab/ProtRL | licence text in `third_party/ProtRL-LICENSE-MIT.txt` |
| ProtGPT3 weights (AI4PD/ProtGPT3-112M, AI4PD/ProtGPT3-1.3B) | MIT, assumed. Assumed the same as the tool's code (Kyle's rule, 2026-12-03: where no weights licence is stated, use the code's). Checked 2026-12-03: neither model card has a licence field or any licence text, and neither ProtRL's README nor the AI4PD org states one for ProtGPT3 (the same org's ProtGPT2, ZymCTRL and REXzyme cards say apache-2.0, which is a pointer, not a statement for ProtGPT3) | https://huggingface.co/AI4PD | weights; not stored in this repository. Confirm with the authors if this goes public. |
