# Security Policy

## Supported Versions

| Version | Supported | Security Notes |
|---|---|---|
| `1.3.x` | Yes | Runtime `.pt` unpickling disabled; `.npz` (`allow_pickle=False`) + SHA-256 verified; C99 bounds-checked |
| `1.0.0` – `1.2.0` | **No (Upgrade Recommended)** | Contained an unrestricted `builtins` allowlist in custom `.pt` checkpoint loading (CVE-class unsafe deserialization if loading untrusted `.pt` files) and unchecked C99 vertex indices |

## Reporting a Vulnerability

Please report security issues privately via GitHub Security Advisories on https://github.com/Ni-zav/nedo-blender/security/advisories (or open an issue without exploit payloads requesting a private contact).

## Security Architecture

1. **Non-Executable Checkpoint Loading**:
   - Inside Blender (`nedo_sim/core/weights.py`), only `.npz` files loaded with `allow_pickle=False` are accepted.
   - Direct PyTorch `.pt` loading is disabled in Blender. Offline conversion (`scripts/convert_weights.py`) uses a strict fail-closed pickle allowlist (`collections.OrderedDict`, `torch._utils._rebuild_tensor_v2`, and float storage classes only — zero `builtins`), strict zip/tensor size caps, and explicit bounds checking (no unchecked `as_strided`).
   - Both bundled checkpoints are verified on load against the SHA-256 values in [Third-party notices](THIRD_PARTY_NOTICES.md). CUDA inference imports optional PyTorch and uses the same validated NumPy weights.
2. **Expected Filesystem & Network Behavior**:
   - **Network**: None. The add-on never makes network requests.
   - **Filesystem**: Loads bundled or user-selected `.npz` weights, imports the optional wheel installed by Blender, and writes point caches when selected for a bake.
   - **Subprocesses**: The extension does not launch subprocesses. CI builds the native module before distribution.
3. **Native Binary Provenance & Release Integrity**:
   - Each release provides `SHA256SUMS.txt` and `MANIFEST_INVENTORY.txt` alongside the ZIPs.
   - Users can verify the ZIP before installing:
     ```bash
     shasum -a 256 -c SHA256SUMS.txt
     ```
   - Select **Pure NumPy** in the advanced solver settings to use the NumPy backend.
