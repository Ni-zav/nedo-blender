# Third-Party Notices and Provenance

This project (**NeDO Neural Physics for Blender**) is an **independent, unofficial Blender integration** licensed under the **GNU General Public License v3.0 or later (GPL-3.0-or-later)** for compatibility with Blender's GPL Python API (`bpy`) and the Blender Extensions platform.

It adapts algorithms and bundles converted pretrained weights from the following Apache-2.0 licensed upstream projects. Apache-2.0 is one-way compatible with GPL-3.0-or-later (per FSF licensing guidance). All original upstream copyright notices, disclaimers, and license terms are preserved below.

---

## 1. Neural Deformable Optimizer (NeDO)

- **Upstream Repository**: https://github.com/zhojyu/nedo
- **Research Website**: https://zhoujingyu.com/nedo/
- **Paper**: https://zhoujingyu.com/nedo.pdf
- **Original Authors**: Jingyu Zhou, Chenyang Zhou, Junjie Cao, Miles Macklin, Anka He Chen (Dalian University of Technology & NVIDIA)
- **Upstream License**: Apache License 2.0

### Pretrained Weights Provenance
- **Source File**: `checkpoints/2026-12-05.pt` from https://github.com/zhojyu/nedo
  - Source SHA-256: `2be06733c735120e89ad008b1a79e216290a3026db9b83d5cb6389e06b3c498f`
- **Bundled Converted File**: `nedo_sim/weights/nedo_2026_12_05.npz`
  - Bundled SHA-256: `6665e3b9d8669491e8de8759cb71a579cd96b47b0b83cbb63806e889453727c1`
  - Converted via `scripts/convert_weights.py` (non-executable NumPy float32 archive, 24 tensors, 113,574 parameters).
- The [December 8 checkpoint](https://github.com/zhojyu/nedo/blob/50b39c715a5ccbe2599a58eaea6a425e58de780c/checkpoints/2026-12-08.pt) has SHA-256 `5df65e05d5b5f9247aa3b35abc78bd22505d395375afcaa14f8263476f85762a`.
  The same converter produced `nedo_sim/weights/nedo_2026_12_08.npz` with SHA-256 `f1252f1a0d71e7ddb4aa5246e161ed524d97d20b9a3e6fac110b3d69e4d1d666`.
- The [December 28 checkpoint](https://github.com/zhojyu/nedo/blob/871eeb85da8ef64cb1a7c0185fdc4284a12ef8bf/checkpoints/2026-12-28.pt) has SHA-256 `28de72490a5ffe23f207f47d04ff5f2efb6c38c0ae7f6285b26b2703a34981cf`.
  The same converter produced `nedo_sim/weights/nedo_2026_12_28.npz` with SHA-256 `31b9256f4461829b37678e5199d7372faa5de454179954a39d0541a5c2e8e6f4`.
- **Licensing Note on Weights**: The upstream repository distributes `checkpoints/2026-12-05.pt` inside the repository under the repository-level Apache License 2.0 without a separate weight-specific restriction file as of 2026-12-07. If upstream later publishes separate weight licensing terms, those terms govern the upstream checkpoint.

---

## 2. Newton Physics (Divide and Truncate — DAT)

- **Upstream Repository**: https://github.com/newton-physics/newton
- **Adapted Components**: Divide-and-Truncate (DAT) separating-plane contact truncation and triangle closest-point geometry routines (adapted via `zhojyu/nedo/nedo/collision/`).
- **Copyright**: `Copyright (c) 2025-2026 The Newton Developers`
- **Upstream License**: Apache License 2.0

---

## Apache License, Version 2.0 (Upstream Components Notice)

Licensed under the Apache License, Version 2.0 (the "License"); you may not use the upstream components except in compliance with the License. You may obtain a copy of the License at:

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software distributed under the License is distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the License for the specific language governing permissions and limitations under the License.
