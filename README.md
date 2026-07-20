# DR lesion synthesis

This repository contains an MA-first research pipeline for transplanting real,
pixel-annotated microaneurysms from DDR pathological fundus images into grade-0
DDR images. It preserves the official splits, matches lesion-to-vessel context,
records complete provenance, and provides paired ablations and blinded review
material.

Generated images are **research-grade synthetic augmentation data**. They are
not clinically validated or suitable for patient care without the expert and
downstream-utility gates described below.

## Install

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install -e ".[test]"
```

## Commands

```powershell
# Verify chunks, assemble, CRC-check, extract, and index.
dr-synthesis prepare --workspace . --full-crc

# Build native-resolution lesion instances and cached retinal/vessel analysis.
dr-synthesis analyze --workspace .

# Required five-image gate, followed by the deterministic 100-image pilot.
dr-synthesis synthesize --workspace . --count 5 --seed 20260720 --run smoke
dr-synthesis synthesize --workspace . --count 100 --seed 20260720 --run pilot

# Generate paired ablations from a fixed donor-target schedule.
dr-synthesis ablate --workspace . --count 100 --seed 20260720

# Summarize automated gates and prepare anonymized real/synthetic review sheets.
dr-synthesis evaluate --workspace . --run pilot --make-review
```

All long-running stages are resumable. Raw files remain under `data/raw`,
derived masks/statistics under `data/derived`, and generated experiments under
`outputs`. `synthesis.jsonl` provides donor, target, seed, coordinate,
configuration, and quality metrics for every accepted output.

DDR uses independent grading and lesion-task splits. The index records both;
donor eligibility follows the lesion split, while normal targets follow the
grading split and exclude every image present in any lesion split.

`dr_lesion.py` is retained only as historical reference. Production code does
not import or execute it.

The default technical-pilot blend is feathered alpha because the paired real
smoke ablation showed that both OpenCV Poisson modes attenuated the smallest
MAs below the visibility gate. `NORMAL_CLONE` and `MIXED_CLONE` remain mandatory
ablation variants and can become production defaults only if they pass the
predeclared gates on a larger reviewed run.

## Acceptance boundary

Automated gates establish technical and distributional plausibility. A formal
clinical-usefulness claim additionally requires two qualified retinal readers
and a three-seed downstream MA detection/segmentation comparison evaluated only
on untouched real validation/test images.

## Real-data verification in this workspace

- The 10-part, 15,142,640,333-byte archive passed full ZIP CRC validation and
  SHA-256 (`a50cf62cf68031e7ebde6312e17a3c65ce5f7aa2294f7f4c3484bf1ac54e9178`).
- Exact indexing found 13,673 grading images, 757 lesion images, 3,028 masks,
  and 757 XML files.
- A bounded analysis indexed 94 accepted training MAs and 23 eligible grade-0
  targets, sufficient for the required five-image smoke gate.
- The final smoke run accepted five lossless composites, rejected one unsafe
  donor-vessel context, and reproduced image/mask bytes exactly on a second run.
- The five-case set passes hard gates but intentionally does not pass the
  population-distribution gate; run full analysis and the 100-case pilot before
  interpreting distribution results.
